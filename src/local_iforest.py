"""
Isolation Forest на локальных признаках блоков (src/local_features.py): ищет блоки прослушиваний,
которые выбиваются на фоне остальных, и сравнивает результат с детекторами на правилах (src/local_anomalies.py).

Запуск (по умолчанию: два этапа, признаки MODEL_FEATURES, блоки от 5 событий):
    python src/local_iforest.py [--max-users 1000] [--trees 300] [--top 20]
    python src/local_iforest.py --drop-groups time           # без групп признаков
    python src/local_iforest.py --single-stage               # без исключения технических блоков

Результат: data/local_block_scores.parquet (признаки блока + оценка if_score, ранг if_pct, флаги правил).
Если есть data/manual_cases_labeled.csv (ручная разметка), считает, какие размеченные случаи модель выделяет.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import polars as pl

from common import DATA, eligible_users, item_clusters, load_listens, pl_config, robust_z, section
from local_anomalies import repeat_loops, same_ts_batches, skip_bursts, taste_switch, unusual_time
from local_features import FEATURES, LOG_FEATURES, MIN_EVENTS_MODEL, MODEL_FEATURES, build

pl_config()
KINDS = ["taste", "time", "skips", "loops", "batches", "long"]


def prepare_matrix(f: pl.DataFrame, groups: list[str], features: dict | None = None,
                   log_features: set | None = None) -> tuple[np.ndarray, list[str]]:
    """Матрица признаков: log1p для тяжёлых хвостов, пропуски заменяются медианой (о пропуске сообщают признаки *_known)."""
    features = features or FEATURES
    log_features = LOG_FEATURES if log_features is None else log_features
    cols = [c for g in groups for c in features[g]]
    x = f.select(cols).to_numpy().astype(float)
    for j, c in enumerate(cols):
        col = x[:, j]
        if c in log_features:
            col[:] = np.log1p(np.clip(col, 0, None))
        bad = ~np.isfinite(col)
        if bad.any():
            col[bad] = np.nanmedian(col[~bad]) if (~bad).any() else 0.0
    return x, cols


def fit_score(x: np.ndarray, trees: int = 300, max_samples: int = 4096, fit_rows: int = 300_000,
              seed: int = 0, n_jobs: int = -1) -> np.ndarray:
    """Обучает Isolation Forest (на случайной подвыборке строк) и возвращает оценки: больше = аномальнее."""
    from sklearn.ensemble import IsolationForest
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(x), size=min(len(x), fit_rows), replace=False)
    iso = IsolationForest(n_estimators=trees, max_samples=min(max_samples, len(idx)), random_state=seed,
                          n_jobs=n_jobs).fit(x[idx])
    return -iso.score_samples(x)


def explain(x: np.ndarray, cols: list[str], rows: np.ndarray, k: int = 3) -> list[str]:
    """Признаки, по которым блок сильнее всего выбивается из всех блоков (робастный z по столбцу)."""
    z = np.column_stack([np.clip(robust_z(x[:, j]), -50, 50) for j in range(x.shape[1])])
    out = []
    for i in rows:
        top = np.argsort(-np.abs(z[i]))[:k]
        out.append(", ".join(f"{cols[j]}({z[i, j]:+.0f})" for j in top))
    return out


def rule_episodes(listens: pl.DataFrame, centroids: np.ndarray, block: int = 20) -> pl.DataFrame:
    """Отмеченные эпизоды всех детекторов на правилах (параметры как в ноутбуке 04): uid, kind, start_ts, end_ts."""
    def pick(df, kind, cols=("uid", "start_ts", "end_ts")):
        return df.select([pl.col(c).cast(pl.Int64) for c in cols]).with_columns(pl.lit(kind).alias("kind"))
    parts = []
    t = taste_switch(listens, centroids, block, 10, 3, 10.0, 5.0)
    if t.height:
        parts.append(pick(t.filter(pl.col("flag")), "taste"))
    tm = unusual_time(listens, 1.0, 30, 0.001, 3, 12.0)
    parts.append(pick(tm.filter(pl.col("flag")), "time"))
    parts.append(pick(tm.filter(pl.col("flag_long")), "long"))
    parts.append(pick(skip_bursts(listens, block, 5.0).filter(pl.col("flag")), "skips"))
    parts.append(pick(repeat_loops(listens, 10), "loops"))
    bt = same_ts_batches(listens, 20).with_columns(pl.col("timestamp").alias("start_ts"),
                                                     pl.col("timestamp").alias("end_ts"))
    parts.append(pick(bt, "batches"))
    return pl.concat(parts)


def flag_blocks(f: pl.DataFrame, ep: pl.DataFrame, key: str = "block") -> pl.DataFrame:
    """Для каждого блока (или сессии, key="session") и каждого вида детектора: пересекается ли он по времени
    с отмеченным эпизодом."""
    out = f.select("uid", key, "start_ts", "end_ts")
    for kind in KINDS:
        e = ep.filter(pl.col("kind") == kind).select("uid", pl.col("start_ts").alias("e0"), pl.col("end_ts").alias("e1"))
        hit = (out.select("uid", key, "start_ts", "end_ts").join(e, on="uid")
               .filter((pl.col("start_ts") <= pl.col("e1")) & (pl.col("end_ts") >= pl.col("e0")))
               .select("uid", key).unique().with_columns(pl.lit(True).alias(f"rule_{kind}")))
        out = out.join(hit, on=["uid", key], how="left").with_columns(pl.col(f"rule_{kind}").fill_null(False))
    return out.drop("start_ts", "end_ts")


def build_table(min_listens: int = 200, chunk_users: int = 500, k: int = 32, block: int = 20,
                max_users: int | None = None, cache: Path | None = None, verbose: bool = True) -> pl.DataFrame:
    """
    Таблица блоков для ВСЕХ активных пользователей (или случайной подвыборки max_users с зерном 0):
    признаки (local_features) + флаги детекторов на правилах (rule_*). Данные грузятся пачками по chunk_users
    пользователей, поэтому память ограничена; результат кэшируется в data/local_block_table_v3*.parquet (v3: блоки по сессиям, технический флаг play_speed > 5 при n >= 5).
    Глобальное распределение жанров для сглаживания считается внутри каждой пачки (при 500 пользователях разница незаметна).
    """
    cache = Path(cache) if cache else DATA / ("local_block_table_v3.parquet" if not max_users
                                              else f"local_block_table_v3_{max_users}.parquet")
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
        f = build(listens, centroids, block=block)
        ep = rule_episodes(listens, centroids, block)
        f = f.join(flag_blocks(f, ep), on=["uid", "block"], how="left")
        f = f.with_columns(pl.any_horizontal([f"rule_{kk}" for kk in KINDS]).alias("rule_any"))
        parts.append(f.with_columns(pl.col(pl.Float64).cast(pl.Float32)))
        if verbose:
            print(f"пачка {i + 1}/{n_chunks}: пользователей {len(chunk)}, блоков {f.height:,}, "
                  f"прошло {time.time() - t0:.0f} с", flush=True)
    out = pl.concat(parts)
    DATA.mkdir(parents=True, exist_ok=True)
    out.write_parquet(cache)
    if verbose:
        print(f"сохранено: {cache} ({out.height:,} блоков)")
    return out


def eval_labels(scores: pl.DataFrame, labels: pl.DataFrame, tops=(0.01, 0.05)) -> pl.DataFrame:
    """По ручной разметке: для каждого размеченного случая смотрим лучший (наименьший) перцентиль среди блоков
    этого пользователя в день случая; доля случаев, попавших в верхние `tops` по оценке модели."""
    s = scores.with_columns((pl.col("end_ts") // 86400).alias("end_day"))
    rows = []
    for r in labels.iter_rows(named=True):
        m = s.filter((pl.col("uid") == r["uid"]) & (pl.col("day") <= r["день"]) & (pl.col("end_day") >= r["день"]))
        rows.append({**r, "best_pct": float(m["if_pct"].min()) if m.height else None})
    ev = pl.DataFrame(rows)
    return ev


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-listens", type=int, default=200)
    ap.add_argument("--max-users", type=int, default=None, help="случайная подвыборка (по умолчанию все пользователи)")
    ap.add_argument("--chunk-users", type=int, default=500, help="сколько пользователей обрабатывать за раз")
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--block", type=int, default=20)
    ap.add_argument("--trees", type=int, default=300)
    ap.add_argument("--max-samples", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--min-history", type=int, default=3,
                    help="блоки, перед которыми меньше стольких блоков истории, в модель не берутся (мало данных для оценки)")
    ap.add_argument("--build-only", action="store_true", help="только построить таблицу блоков и выйти")
    ap.add_argument("--single-stage", action="store_true",
                    help="не исключать технические блоки (по умолчанию: сначала исключаются технически невозможные блоки "
                         "(tech_flag), потом модель обучается без группы tech)")
    ap.add_argument("--min-events", type=int, default=MIN_EVENTS_MODEL, help="блоки меньше в модель не берутся")
    ap.add_argument("--drop-groups", nargs="*", default=[], help=f"группы признаков, которые исключить: {list(FEATURES)}")
    a = ap.parse_args()

    section("1. Таблица блоков (признаки и флаги правил)")
    tab = build_table(a.min_listens, a.chunk_users, a.k, a.block, a.max_users)
    print(f"блоков: {tab.height:,}; пользователей: {tab['uid'].n_unique():,}")
    if a.build_only:
        return
    n_all = tab.height
    f = tab.filter((pl.col("hist_blocks") >= a.min_history) & (pl.col("n") >= a.min_events))
    groups = [g for g in MODEL_FEATURES if g not in a.drop_groups]
    if not a.single_stage:
        n_tech = int(f["tech_flag"].sum())
        f = f.filter(~pl.col("tech_flag"))
        groups = [g for g in groups if g != "tech"]
        print(f"этап 1: технических блоков (проиграно в 5+ раз больше аудио, чем прошло времени): {n_tech:,}; исключены из модели")
    x, cols = prepare_matrix(f, groups, MODEL_FEATURES)
    print(f"с историей не менее {a.min_history} блоков: {f.height:,} из {n_all:,}; признаков: {len(cols)} в группах {groups}")

    section("2. Isolation Forest")
    score = fit_score(x, a.trees, a.max_samples, seed=a.seed)
    pct = (np.argsort(np.argsort(-score)) + 1) / len(score)          # 0..1, малое = самые аномальные
    f = f.with_columns(pl.Series("if_score", score), pl.Series("if_pct", pct))
    print(pl.DataFrame({"квантиль": [0.5, 0.9, 0.99, 0.999], "оценка": np.quantile(score, [0.5, 0.9, 0.99, 0.999])}))

    section("3. Сравнение с детекторами на правилах")
    rule_cols = [f"rule_{k}" for k in KINDS]
    rows = []
    for k in KINDS + ["any"]:
        flagged = f[f"rule_{k}"]
        row = {"правило": k, "блоков": int(flagged.sum()), "доля блоков": round(float(flagged.mean()), 4)}
        for p in (0.01, 0.05):
            in_top = f.filter(pl.col("if_pct") <= p)[f"rule_{k}"]
            row[f"доля в топ-{p:.0%} IF"] = round(float(in_top.mean()), 3)
            row[f"охват: флаг в топ-{p:.0%}"] = round(float(f.filter(flagged)["if_pct"].le(p).mean()), 3) if flagged.sum() else None
        rows.append(row)
    print(pl.DataFrame(rows))
    print("\nПояснение: «доля в топ» — какая доля самых аномальных по IF блоков отмечена правилом (сравните с «доля блоков»);"
          "\n«охват» — какая доля отмеченных правилом блоков попала в топ IF.")

    section(f"4. Топ-{a.top} блоков по Isolation Forest")
    top = np.argsort(-score)[: a.top]
    show = f[top.tolist()].select("uid", "day", "if_score", *rule_cols).with_columns(
        pl.Series("главные признаки", explain(x, cols, top)))
    print(show)
    print("\nБлоки, которые модель считает аномальными, а правила нет (топ-1%, без флагов):")
    free = f.filter((pl.col("if_pct") <= 0.01) & ~pl.col("rule_any")).sort("if_score", descending=True).head(10)
    fu, fb = f["uid"].to_numpy(), f["block"].to_numpy()
    idx = np.array([int(np.flatnonzero((fu == r["uid"]) & (fb == r["block"]))[0]) for r in free.iter_rows(named=True)])
    print(free.select("uid", "day", "if_score").with_columns(pl.Series("главные признаки", explain(x, cols, idx))))

    lab_path = DATA / "manual_cases_labeled.csv"
    if lab_path.exists():
        section("5. Ручная разметка: какие размеченные случаи выделяет модель")
        lab = pl.read_csv(lab_path).select("uid", "вид", "день", "тип", "уверенность")
        ev = eval_labels(f, lab)
        print(ev.group_by("тип").agg(pl.len().alias("случаев"),
                                     (pl.col("best_pct") <= 0.01).sum().alias("в топ-1%"),
                                     (pl.col("best_pct") <= 0.05).sum().alias("в топ-5%"),
                                     pl.col("best_pct").is_null().sum().alias("нет блока")).sort("тип"))

    f.write_parquet(DATA / "local_block_scores.parquet")
    print(f"\nсохранено: {DATA / 'local_block_scores.parquet'}")


if __name__ == "__main__":
    main()
