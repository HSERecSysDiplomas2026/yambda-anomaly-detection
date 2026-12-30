"""
Аномалии на уровне СЕССИЙ. Блок из 20 прослушиваний внутри 100-часовой сессии выглядит обычным, поэтому длинные
сессии, круглосуточное воспроизведение и «странные по форме» сессии видны только целиком. Здесь объект — сессия
(серия прослушиваний без пауз дольше 30 минут), признаки описывают сессию как целое и сравнивают её с обычными
сессиями этого же пользователя.

Группы признаков:
  tech   — физическая возможность (события в час, play_speed, события в один момент);
  repeat — повторы (доля разных треков, самая длинная серия одного трека);
  size   — длина сессии (часы, события) и их отношение к обычной сессии пользователя;
  play   — пропуски, проигрывание, органика и их отклонение от обычного для пользователя;
  time   — необычность часа начала, час суток, пауза перед сессией;
  conf   — сколько сессий у пользователя.

Запуск:
    python src/local_sessions.py [--max-users 1000] [--trees 300] [--top 20]
Результат: data/local_session_table_v3.parquet (признаки + флаги правил), data/local_session_scores.parquet (+ оценки).
"""

import argparse
import time
from pathlib import Path

import numpy as np
import polars as pl

from common import DATA, SKIP_PCT, eligible_users, item_clusters, load_listens, pl_config, section
from local_anomalies import unusual_time
from local_features import MIN_EVENTS_MODEL, TECH_MIN_EVENTS, TECH_SPEED
from local_iforest import KINDS, eval_labels, explain, fit_score, flag_blocks, prepare_matrix, rule_episodes

pl_config()

SESSION_FEATURES: dict[str, list[str]] = {
    "tech": ["events_per_hour", "play_speed", "max_same_ts", "distinct_ts_share"],
    "repeat": ["distinct_share", "max_run"],
    "size": ["hours", "n", "hours_rel", "n_rel"],
    "play": ["skip_share", "played_mean", "full_share", "organic_share", "skip_delta", "played_delta", "organic_delta"],
    "time": ["surprise_bits", "hour_sin", "hour_cos", "gap_before_h"],
    "conf": ["sess_idx", "n_sessions_user", "time_known"],
}
SESSION_LOG = {"events_per_hour", "play_speed", "max_same_ts", "max_run", "hours", "n", "gap_before_h",
               "sess_idx", "n_sessions_user"}
SESSION_MODEL_FEATURES: dict[str, list[str]] = {
    g: [c for c in cols if not c.endswith("_known")] for g, cols in SESSION_FEATURES.items() if g != "conf"}


def session_features(listens: pl.DataFrame, min_events: int = 3) -> pl.DataFrame:
    """Признаки сессий (listens — результат load_listens)."""
    skip = pl.col("played_ratio_pct") < SKIP_PCT
    s = (listens.group_by(["uid", "session"])
         .agg(pl.len().alias("n"),
              pl.col("timestamp").min().alias("start_ts"), pl.col("timestamp").max().alias("end_ts"),
              pl.col("day").min().alias("day"),
              pl.col("hour").first().cast(pl.Int64).alias("start_hour"),
              skip.mean().alias("skip_share"),
              pl.col("played_ratio_pct").cast(pl.Float32).mean().alias("played_mean"),
              (pl.col("played_ratio_pct") >= 100).mean().alias("full_share"),
              pl.col("is_organic").cast(pl.Float32).mean().alias("organic_share"),
              (pl.col("item_id").n_unique() / pl.len()).alias("distinct_share"),
              (pl.col("timestamp").n_unique() / pl.len()).alias("distinct_ts_share"),
              pl.col("played_sec").sum().alias("played_sec_sum"),
              pl.col("played_sec").last().alias("last_sec"),
              pl.col("gap").first().alias("gap_before_s"))
         .filter(pl.col("n") >= min_events))
    same_ts = (listens.group_by(["uid", "session", "timestamp"]).len().group_by(["uid", "session"])
               .agg(pl.col("len").max().alias("max_same_ts")))
    run = (listens.group_by(["uid", "session", "run"]).len().group_by(["uid", "session"])
           .agg(pl.col("len").max().alias("max_run")))
    s = s.join(same_ts, on=["uid", "session"]).join(run, on=["uid", "session"])
    tm = unusual_time(listens, sigma=1.0, min_sessions=30, p_min=0.001, min_events=3, long_hours=12.0)
    s = s.join(tm.select("uid", "session", "p_hour", "n_sessions"), on=["uid", "session"], how="left")
    dur = pl.max_horizontal(pl.col("end_ts") - pl.col("start_ts") + pl.col("last_sec"), pl.lit(5.0))
    s = s.sort(["uid", "session"]).with_columns(
        (dur / 3600).alias("hours"),
        (pl.col("n") / (dur / 3600)).alias("events_per_hour"),
        (pl.col("played_sec_sum") / dur).alias("play_speed"),
        (pl.col("gap_before_s").fill_null(0) / 3600).alias("gap_before_h"),
        pl.int_range(pl.len()).over("uid").alias("sess_idx"),
        pl.len().over("uid").alias("n_sessions_user"),
        (pl.col("skip_share") - pl.col("skip_share").median().over("uid")).alias("skip_delta"),
        (pl.col("played_mean") - pl.col("played_mean").median().over("uid")).alias("played_delta"),
        (pl.col("organic_share") - pl.col("organic_share").median().over("uid")).alias("organic_delta"),
        (pl.col("start_hour") * (2 * np.pi / 24)).sin().alias("hour_sin"),
        (pl.col("start_hour") * (2 * np.pi / 24)).cos().alias("hour_cos"),
        pl.when(pl.col("n_sessions") >= 30).then(-pl.col("p_hour").log(2)).otherwise(None).alias("surprise_bits"),
    ).with_columns(
        ((pl.col("hours") + 0.05) / (pl.col("hours").median().over("uid") + 0.05)).log().alias("hours_rel"),
        (pl.col("n") / pl.col("n").median().over("uid")).log().alias("n_rel"),
        pl.col("surprise_bits").is_not_null().cast(pl.Float64).alias("time_known"),
        ((pl.col("play_speed") > TECH_SPEED) & (pl.col("n") >= TECH_MIN_EVENTS)).alias("tech_flag"),
    )
    return s.drop("played_sec_sum", "last_sec", "gap_before_s", "p_hour", "n_sessions")


def build_session_table(min_listens: int = 200, chunk_users: int = 500, k: int = 32, max_users: int | None = None,
                        cache: Path | None = None, verbose: bool = True) -> pl.DataFrame:
    """Таблица сессий всех активных пользователей (пачками) + флаги детекторов на правилах (rule_*)."""
    cache = Path(cache) if cache else DATA / ("local_session_table_v3.parquet" if not max_users
                                              else f"local_session_table_v3_{max_users}.parquet")
    if cache.exists():
        if verbose:
            print(f"читаю готовую таблицу {cache}")
        return pl.read_parquet(cache)
    uids = eligible_users(min_listens)
    if max_users and len(uids) > max_users:
        uids = np.sort(np.random.default_rng(0).choice(uids, max_users, replace=False))
    clusters, centroids = item_clusters(None, k=k)
    parts, t0 = [], time.time()
    n_chunks = (len(uids) + chunk_users - 1) // chunk_users
    for i in range(n_chunks):
        chunk = uids[i * chunk_users:(i + 1) * chunk_users]
        listens = load_listens(uids=chunk).join(clusters, on="item_id", how="left")
        f = session_features(listens)
        ep = rule_episodes(listens, centroids)
        f = f.join(flag_blocks(f, ep, key="session"), on=["uid", "session"], how="left")
        f = f.with_columns(pl.any_horizontal([f"rule_{kk}" for kk in KINDS]).alias("rule_any"))
        parts.append(f.with_columns(pl.col(pl.Float64).cast(pl.Float32)))
        if verbose:
            print(f"пачка {i + 1}/{n_chunks}: пользователей {len(chunk)}, сессий {f.height:,}, "
                  f"прошло {time.time() - t0:.0f} с", flush=True)
    out = pl.concat(parts)
    out.write_parquet(cache)
    if verbose:
        print(f"сохранено: {cache} ({out.height:,} сессий)")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-listens", type=int, default=200)
    ap.add_argument("--max-users", type=int, default=None)
    ap.add_argument("--chunk-users", type=int, default=500)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--trees", type=int, default=300)
    ap.add_argument("--max-samples", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--single-stage", action="store_true", help="не исключать технические сессии (по умолчанию исключаются)")
    ap.add_argument("--min-events", type=int, default=MIN_EVENTS_MODEL, help="сессии короче в модель не берутся")
    a = ap.parse_args()

    section("1. Таблица сессий")
    tab = build_session_table(a.min_listens, a.chunk_users, a.k, a.max_users)
    print(f"сессий: {tab.height:,}; пользователей: {tab['uid'].n_unique():,}; "
          f"технических (tech_flag): {int(tab['tech_flag'].sum()):,}")
    f = tab.filter(pl.col("n") >= a.min_events)
    groups = list(SESSION_MODEL_FEATURES)
    if not a.single_stage:
        f = f.filter(~pl.col("tech_flag"))
        groups = [g for g in groups if g != "tech"]
    x, cols = prepare_matrix(f, groups, SESSION_MODEL_FEATURES, SESSION_LOG)

    section("2. Isolation Forest на сессиях")
    score = fit_score(x, a.trees, a.max_samples, seed=a.seed)
    pct = (np.argsort(np.argsort(-score)) + 1) / len(score)
    f = f.with_columns(pl.Series("if_score", score), pl.Series("if_pct", pct))
    rows = []
    for kk in KINDS + ["any"]:
        fl = f[f"rule_{kk}"]
        row = {"правило": kk, "сессий": int(fl.sum()), "доля": round(float(fl.mean()), 4)}
        for p in (0.01, 0.05):
            row[f"доля в топ-{p:.0%}"] = round(float(f.filter(pl.col("if_pct") <= p)[f"rule_{kk}"].mean()), 3)
            row[f"охват топ-{p:.0%}"] = round(float(f.filter(fl)["if_pct"].le(p).mean()), 3) if fl.sum() else None
        rows.append(row)
    print(pl.DataFrame(rows))

    section(f"3. Топ-{a.top} сессий")
    top = np.argsort(-score)[: a.top]
    print(f[top.tolist()].select("uid", "day", "hours", "n", "if_score", *[f"rule_{kk}" for kk in KINDS])
          .with_columns(pl.Series("главные признаки", explain(x, cols, top))))

    lab_path = DATA / "manual_cases_labeled.csv"
    if lab_path.exists():
        section("4. Ручная разметка")
        lab = pl.read_csv(lab_path).select("uid", "вид", "день", "тип", "уверенность")
        ev = eval_labels(f, lab)
        print(ev.group_by("вид").agg(pl.len().alias("случаев"), (pl.col("best_pct") <= 0.01).sum().alias("в топ-1%"),
                                     (pl.col("best_pct") <= 0.05).sum().alias("в топ-5%")).sort("вид"))
    f.write_parquet(DATA / "local_session_scores.parquet")


if __name__ == "__main__":
    main()
