"""
Таблица признаков для локальных аномалий: одна строка = один блок подряд идущих прослушиваний
ОДНОЙ СЕССИИ одного пользователя (до `block` событий). Блок никогда не пересекает паузу дольше 30 минут,
поэтому он не склеивает разные периоды активности. Конец сессии даёт короткий блок (минимум `min_events` событий).

Группы признаков:
  tech   — физическая возможность: события в час, сколько секунд аудио проиграно на секунду реального времени,
           события в один момент, доля разных моментов времени;
  repeat — повторы: доля разных треков, самая длинная серия одного трека;
  span   — временной охват: длительность блока, пауза перед блоком, длина сессии, сколько часов и событий
           сессии уже прошло до блока (так «глубоко в длинной сессии» виден на уровне блока);
  play   — пропуски, проигрывание, органика и их отклонение от обычного для пользователя, локальный z пропусков;
  taste  — жанровая «неожиданность» блока относительно недавней истории пользователя (кластеры эмбеддингов);
  time   — необычность часа начала сессии и час суток;
  conf   — уверенность: размер блока и сколько истории было до него.

Колонка tech_flag отмечает блоки (от TECH_MIN_EVENTS событий), где проиграно более чем в TECH_SPEED раз больше аудио,
чем прошло реального времени: так не бывает при настоящем прослушивании, это техническая запись.
MODEL_FEATURES — состав признаков модели по результатам экспериментов.

Запуск:  python src/local_features.py [--max-users 1000] [--block 20]
Результат: data/local_block_features.parquet
"""

import argparse

import numpy as np
import polars as pl

from common import COUNTED_PCT, DATA, SKIP_PCT, item_clusters, load_listens, pl_config
from local_anomalies import SCALE_FLOOR, unusual_time

pl_config()

FEATURES: dict[str, list[str]] = {
    "tech": ["events_per_hour", "play_speed", "max_same_ts", "distinct_ts_share"],
    "repeat": ["distinct_share", "max_run"],
    "span": ["duration_h", "gap_before_h", "sess_hours", "since_sess_start_h", "sess_events_before"],
    "play": ["skip_share", "played_mean", "full_share", "organic_share", "skip_delta", "played_delta",
             "organic_delta", "skip_z", "skip_p_loc"],
    "taste": ["surprise", "z_surprise", "emb_shift", "overlap", "ent_cur", "ent_delta", "top_changed", "nq"],
    "time": ["surprise_bits", "hour_sin", "hour_cos"],
    "conf": ["n", "hist_blocks", "base_events", "taste_known", "time_known", "skip_known"],
}
# new_cluster_share в таблице есть, но в модель не входит: у большинства блоков он равен 0, и редкие ненулевые
# значения слишком сильно влияли на рейтинг (overlap и emb_shift несут ту же информацию мягче)
LOG_FEATURES = {"events_per_hour", "play_speed", "max_same_ts", "max_run", "duration_h", "gap_before_h",
                "sess_hours", "since_sess_start_h", "sess_events_before", "hist_blocks", "base_events", "nq", "n"}
TECH_SPEED = 5.0          # проиграно больше чем в 5 раз больше аудио, чем прошло времени
TECH_MIN_EVENTS = 5       # у блоков из 3–4 событий время сильно искажено округлением до 5 секунд: флаг не ставим
MIN_EVENTS_MODEL = 5      # блоки и сессии меньше этого размера в модель не берутся (шумные доли)
# Состав признаков модели по результатам экспериментов (07_iforest_experiments): без индикаторов *_known
# (редкие индикаторы перетягивали топ на себя) и без группы conf
MODEL_FEATURES: dict[str, list[str]] = {
    g: [c for c in cols if not c.endswith("_known")] for g, cols in FEATURES.items() if g != "conf"}


def _entropy(p: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.nansum(np.where(p > 0, p * np.log(p), 0), axis=1)


def assign_blocks(listens: pl.DataFrame, block: int) -> pl.DataFrame:
    """Добавляет колонки pos (номер события в сессии) и block (номер блока пользователя; блок не пересекает сессии)."""
    return (listens
            .with_columns((pl.col("ord") - pl.col("ord").min().over(["uid", "session"])).alias("pos"))
            .with_columns((((pl.col("pos") % block) == 0).cast(pl.Int64).cum_sum().over("uid") - 1).alias("block")))


def taste_features(t: pl.DataFrame, centroids: np.ndarray, base_blocks: int, alpha: float,
                   min_q: int, min_base_events: int) -> pl.DataFrame:
    """
    Жанровые признаки блока. t — прослушивания с колонкой block (assign_blocks). Жанры считаются по засчитанным
    (>= 50%) прослушиваниям блока; baseline — засчитанные прослушивания предыдущих base_blocks блоков пользователя.
    """
    K = centroids.shape[0]
    q = t.filter((pl.col("played_ratio_pct") >= COUNTED_PCT) & pl.col("cluster").is_not_null())
    cnt = q.group_by(["uid", "block", "cluster"]).len().sort(["uid", "block"])
    glob = np.bincount(q["cluster"].to_numpy(), minlength=K).astype(float)
    glob = (glob + 1) / (glob.sum() + K)
    uid, blk, clu, n = (cnt[c].to_numpy() for c in ("uid", "block", "cluster", "len"))
    bounds = np.r_[0, np.flatnonzero(np.diff(uid)) + 1, len(uid)]
    out = []
    for s, e in zip(bounds[:-1], bounds[1:]):
        b = blk[s:e]
        nb = int(b.max()) + 1
        M = np.zeros((nb, K))
        M[b, clu[s:e]] = n[s:e]
        C = np.vstack([np.zeros((1, K)), np.cumsum(M, axis=0)])
        tt = np.arange(nb)
        base = C[tt] - C[np.maximum(0, tt - base_blocks)]
        nq, nbase = M.sum(1), base.sum(1)
        ok = np.flatnonzero((nq >= min_q) & (nbase >= min_base_events))
        if len(ok) == 0:
            continue
        cur, bs = M[ok], base[ok]
        p = (bs + alpha * glob) / (nbase[ok][:, None] + alpha)
        surprise = -(cur * np.log(p)).sum(1) / nq[ok]
        bv, cv = bs @ centroids, cur @ centroids
        cos = (bv * cv).sum(1) / np.maximum(np.linalg.norm(bv, axis=1) * np.linalg.norm(cv, axis=1), 1e-12)
        pc, pb = cur / nq[ok][:, None], bs / nbase[ok][:, None]
        if len(ok) >= 10:
            med = np.median(surprise)
            z = (surprise - med) / max(1.4826 * np.median(np.abs(surprise - med)), SCALE_FLOOR)
        else:
            z = np.full(len(ok), np.nan)
        out.append(pl.DataFrame({
            "uid": np.full(len(ok), uid[s], dtype=np.uint32), "block": ok.astype(np.int64),
            "surprise": surprise, "z_surprise": z, "emb_shift": 1 - cos,
            "new_cluster_share": (cur * (bs == 0)).sum(1) / nq[ok],
            "overlap": np.minimum(pc, pb).sum(1),
            "ent_cur": _entropy(pc), "ent_delta": _entropy(pc) - _entropy(pb),
            "top_changed": (cur.argmax(1) != bs.argmax(1)).astype(float),
            "nq": nq[ok], "base_events": nbase[ok],
        }))
    return pl.concat(out) if out else pl.DataFrame()


def build(listens: pl.DataFrame, centroids: np.ndarray, block: int = 20, base_blocks: int = 10,
          alpha: float = 10.0, min_q: int = 5, min_base_events: int = 30, min_events: int = 3,
          skip_prior: float = 20.0) -> pl.DataFrame:
    """Строит таблицу признаков по блокам. listens — результат load_listens + колонка cluster."""
    t = assign_blocks(listens, block)
    skip = pl.col("played_ratio_pct") < SKIP_PCT
    b = (t.group_by(["uid", "block"])
         .agg(pl.len().alias("n"),
              pl.col("timestamp").min().alias("start_ts"), pl.col("timestamp").max().alias("end_ts"),
              pl.col("day").min().alias("day"),
              pl.col("hour").first().cast(pl.Int64).alias("start_hour"),
              pl.col("session").first().alias("session"),
              pl.col("pos").first().alias("sess_events_before"),
              skip.sum().alias("skip_n"),
              skip.mean().alias("skip_share"),
              pl.col("played_ratio_pct").cast(pl.Float32).mean().alias("played_mean"),
              (pl.col("played_ratio_pct") >= 100).mean().alias("full_share"),
              pl.col("is_organic").cast(pl.Float32).mean().alias("organic_share"),
              (pl.col("item_id").n_unique() / pl.len()).alias("distinct_share"),
              (pl.col("timestamp").n_unique() / pl.len()).alias("distinct_ts_share"),
              pl.col("played_sec").sum().alias("played_sec_sum"),
              pl.col("gap").first().alias("gap_before_s"))
         .filter(pl.col("n") >= min_events))
    same_ts = (t.group_by(["uid", "block", "timestamp"]).len().group_by(["uid", "block"])
               .agg(pl.col("len").max().alias("max_same_ts")))
    run = (t.group_by(["uid", "block", "run"]).len().group_by(["uid", "block"])
           .agg(pl.col("len").max().alias("max_run")))
    b = b.join(same_ts, on=["uid", "block"]).join(run, on=["uid", "block"])
    dur = pl.max_horizontal(pl.col("end_ts") - pl.col("start_ts"), pl.lit(5))

    # время: необычность часа начала сессии, длина сессии, начало сессии
    tm = unusual_time(listens, sigma=1.0, min_sessions=30, p_min=0.001, min_events=3, long_hours=12.0)
    b = b.join(tm.select("uid", "session", pl.col("hours").alias("sess_hours"), pl.col("start_ts").alias("sess_start"),
                         "p_hour", "n_sessions")
               .with_columns(pl.when(pl.col("n_sessions") >= 30).then(-pl.col("p_hour").log(2)).otherwise(None)
                             .alias("surprise_bits")),
               on=["uid", "session"], how="left")

    b = b.sort(["uid", "block"]).with_columns(
        (dur / 3600).alias("duration_h"),
        (pl.col("n") / (dur / 3600)).alias("events_per_hour"),
        (pl.col("played_sec_sum") / dur).alias("play_speed"),
        (pl.col("gap_before_s").fill_null(0) / 3600).alias("gap_before_h"),
        ((pl.col("start_ts") - pl.col("sess_start")) / 3600).alias("since_sess_start_h"),
        (pl.col("skip_share") - pl.col("skip_share").median().over("uid")).alias("skip_delta"),
        (pl.col("played_mean") - pl.col("played_mean").median().over("uid")).alias("played_delta"),
        (pl.col("organic_share") - pl.col("organic_share").median().over("uid")).alias("organic_delta"),
        pl.int_range(pl.len()).over("uid").alias("hist_blocks"),
        (pl.col("start_hour") * (2 * np.pi / 24)).sin().alias("hour_sin"),
        (pl.col("start_hour") * (2 * np.pi / 24)).cos().alias("hour_cos"),
        pl.col("skip_n").cum_sum().over("uid").alias("_cx"),
        pl.col("n").cum_sum().over("uid").alias("_cn"),
        (pl.col("skip_n").sum().over("uid") / pl.col("n").sum().over("uid")).alias("_p_user"),
    )
    # пропуски: локальная норма (предыдущие base_blocks блоков), затем нормировка на привычный разброс пользователя
    b = b.with_columns(
        (pl.col("_cx").shift(1).over("uid").fill_null(0) - pl.col("_cx").shift(base_blocks + 1).over("uid").fill_null(0)).alias("_bx"),
        (pl.col("_cn").shift(1).over("uid").fill_null(0) - pl.col("_cn").shift(base_blocks + 1).over("uid").fill_null(0)).alias("_bn"),
    ).with_columns(
        ((pl.col("_bx") + skip_prior * pl.col("_p_user")) / (pl.col("_bn") + skip_prior)).clip(0.02, 0.98).alias("skip_p_loc"))
    b = b.with_columns(
        ((pl.col("skip_n") - pl.col("n") * pl.col("skip_p_loc"))
         / (pl.col("n") * pl.col("skip_p_loc") * (1 - pl.col("skip_p_loc"))).sqrt()).alias("_zl"))
    b = b.with_columns(pl.col("_zl").median().over("uid").alias("_zmed"), pl.len().over("uid").alias("_nb"))
    b = b.with_columns((((pl.col("_zl") - pl.col("_zmed")).abs().median().over("uid")) * 1.4826).alias("_zmad"))
    b = b.with_columns(
        pl.when((pl.col("_nb") >= 10) & (pl.col("hist_blocks") >= 3))
        .then((pl.col("_zl") - pl.col("_zmed")) / pl.max_horizontal(pl.col("_zmad"), pl.lit(1.0))).otherwise(None)
        .alias("skip_z"))

    # жанры
    tf = taste_features(t, centroids, base_blocks, alpha, min_q, min_base_events)
    if tf.height:
        b = b.join(tf, on=["uid", "block"], how="left")
    else:
        for c in ["surprise", "z_surprise", "emb_shift", "new_cluster_share", "overlap", "ent_cur", "ent_delta",
                  "top_changed", "nq", "base_events"]:
            b = b.with_columns(pl.lit(None, dtype=pl.Float64).alias(c))
    b = b.with_columns(pl.col("base_events").fill_null(0),
                       pl.col("surprise").is_not_null().cast(pl.Float64).alias("taste_known"),
                       pl.col("surprise_bits").is_not_null().cast(pl.Float64).alias("time_known"),
                       pl.col("skip_z").is_not_null().cast(pl.Float64).alias("skip_known"),
                       ((pl.col("play_speed") > TECH_SPEED) & (pl.col("n") >= TECH_MIN_EVENTS)).alias("tech_flag"))
    return (b.drop([c for c in b.columns if c.startswith("_")] +
                   ["gap_before_s", "played_sec_sum", "n_sessions", "p_hour", "skip_n", "sess_start"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-listens", type=int, default=200)
    ap.add_argument("--max-users", type=int, default=None)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--block", type=int, default=20)
    a = ap.parse_args()
    listens = load_listens(a.min_listens, a.max_users)
    clusters, centroids = item_clusters(listens["item_id"].unique(), k=a.k)
    listens = listens.join(clusters, on="item_id", how="left")
    print(f"пользователей {listens['uid'].n_unique():,}, прослушиваний {listens.height:,}")
    f = build(listens, centroids, block=a.block)
    f.write_parquet(DATA / "local_block_features.parquet")
    print(f"блоков: {f.height:,}, признаков: {sum(len(v) for v in FEATURES.values())}, "
          f"технических блоков (play_speed > {TECH_SPEED:g}, n >= {TECH_MIN_EVENTS}): {int(f['tech_flag'].sum()):,}")
    print(f"сохранено: {DATA / 'local_block_features.parquet'}")


if __name__ == "__main__":
    main()
