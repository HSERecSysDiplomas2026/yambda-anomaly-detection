"""
Локальные аномалии воспроизведения: события и эпизоды, которые выбиваются
на фоне ОБЫЧНОГО поведения ЭТОГО ЖЕ пользователя (профильные аномалии здесь не ищем).

Детекторы:
  taste  — смена вкуса: блок из N прослушиваний сильно отличается от недавней истории
           пользователя по «псевдо-жанрам» (кластерам эмбеддингов треков);
  time   — нехарактерное время: сессия началась в час суток, в который этот пользователь
           почти никогда не слушает (часовой пояс не важен — сравниваем пользователя с собой);
  skips  — всплеск (или полное исчезновение) быстрых пропусков относительно обычной доли пропусков пользователя;
  loops  — один и тот же трек подряд много раз;
  batches— много событий с одним и тем же timestamp (пакетная запись / дублирование);
  long   — очень длинная сессия без пауз. Это НЕ значит «бот»: колонка в заведении,
           забытая музыка в наушниках — тоже сюда. Тип только описывает эпизод.

Запуск из корня проекта:
    python src/local_anomalies.py > reports/local_anomalies.txt
    python src/local_anomalies.py --max-users 500      # быстрый прогон на подвыборке
    python src/local_anomalies.py --k 48 --block 30 --z 6

Результаты: data/local_anomalies_<detector>.parquet и сводный data/local_anomalies_all.parquet
(uid, kind, start_ts, end_ts, score, details) — только отмеченные эпизоды.
"""

import argparse

import numpy as np
import polars as pl

from common import (COUNTED_PCT, DATA, SKIP_PCT, item_clusters, load_listens, pl_config, section,
                    user_matrix)

pl_config()
SCALE_FLOOR = 0.15   # минимальный масштаб (в нат/событие) при нормировке surprise на пользователя


# ---------------------------------------------------------------------------
# 1. Смена вкуса
# ---------------------------------------------------------------------------
def taste_switch(listens: pl.DataFrame, centroids: np.ndarray, block: int, base_blocks: int,
                 min_base: int, alpha: float, z_flag: float, *,
                 cluster_counts: np.ndarray | None = None) -> pl.DataFrame:
    """
    Историю пользователя режем на блоки по `block` засчитанных прослушиваний. Для каждого блока:
      baseline = распределение по кластерам в предыдущих `base_blocks` блоках, сглаженное
                 глобальным распределением (alpha «виртуальных» прослушиваний);
      surprise = средний (по событиям блока) -log p(кластер | baseline) — «удивление»;
      z = отклонение surprise от медианы surprise ЭТОГО пользователя в единицах MAD.
    Пользователь, который всегда слушает разное, имеет высокий фон surprise, и z это учитывает.
    Дополнительно: emb_shift — косинусное расстояние между средним эмбеддингом блока и baseline
    (через центроиды кластеров), new_cluster_share — доля событий блока в кластерах,
    которых не было в baseline.
    """
    K = centroids.shape[0]
    q = (listens.filter((pl.col("played_ratio_pct") >= COUNTED_PCT) & pl.col("cluster").is_not_null())
         .with_columns((pl.int_range(pl.len()).over("uid") // block).alias("block")))
    meta = (q.group_by(["uid", "block"])
            .agg(pl.len().alias("n"), pl.col("timestamp").min().alias("start_ts"),
                 pl.col("timestamp").max().alias("end_ts"), pl.col("day").min().alias("day"))
            .filter(pl.col("n") == block).drop("n"))               # только полные блоки
    cnt = (q.group_by(["uid", "block", "cluster"]).len()
           .join(meta.select("uid", "block"), on=["uid", "block"], how="semi")
           .sort(["uid", "block"]))
    # При обработке порциями сглаживаем по частотам всей изучаемой выборки.
    glob = (np.bincount(q["cluster"].to_numpy(), minlength=K) if cluster_counts is None
            else np.asarray(cluster_counts, dtype=float))
    glob = (glob + 1) / (glob.sum() + K)

    uid, blk, clu, n = (cnt[c].to_numpy() for c in ("uid", "block", "cluster", "len"))
    bounds = np.r_[0, np.flatnonzero(np.diff(uid)) + 1, len(uid)]
    out = []
    for s, e in zip(bounds[:-1], bounds[1:]):
        b = blk[s:e]
        nb = int(b.max()) + 1
        if nb <= min_base:
            continue
        M = np.zeros((nb, K))
        M[b, clu[s:e]] = n[s:e]
        C = np.vstack([np.zeros((1, K)), np.cumsum(M, axis=0)])
        t = np.arange(min_base, nb)
        base = C[t] - C[np.maximum(0, t - base_blocks)]
        cur = M[t]
        p = (base + alpha * glob) / (base.sum(1, keepdims=True) + alpha)
        surprise = -(cur * np.log(p)).sum(1) / block
        bv, cv = base @ centroids, cur @ centroids
        cos = (bv * cv).sum(1) / np.maximum(np.linalg.norm(bv, axis=1) * np.linalg.norm(cv, axis=1), 1e-12)
        if len(t) >= 10:
            med = np.median(surprise)
            scale = max(1.4826 * np.median(np.abs(surprise - med)), SCALE_FLOOR)
            z = (surprise - med) / scale
        else:
            z = np.full(len(t), np.nan)
        out.append(pl.DataFrame({
            "uid": np.full(len(t), uid[s], dtype=np.uint32),
            "block": t,
            "surprise": surprise,
            "z_surprise": z,
            "emb_shift": 1 - cos,
            "new_cluster_share": (cur * (base == 0)).sum(1) / block,
            "top_cluster": cur.argmax(1).astype(np.int16),
            "base_top_cluster": base.argmax(1).astype(np.int16),
        }))
    if not out:
        return pl.DataFrame()
    return (pl.concat(out).join(meta, on=["uid", "block"], how="left")
            # NaN (у пользователя меньше 10 оценённых блоков) в Polars считается БОЛЬШЕ любого числа,
            # поэтому превращаем в null, иначе такие блоки ошибочно получают флаг
            .with_columns(pl.col("z_surprise").fill_nan(None))
            .with_columns((pl.col("z_surprise") >= z_flag).fill_null(False).alias("flag")))


# ---------------------------------------------------------------------------
# 2. Нехарактерное время суток
# ---------------------------------------------------------------------------
def unusual_time(listens: pl.DataFrame, sigma: float, min_sessions: int, p_min: float,
                 min_events: int, long_hours: float) -> pl.DataFrame:
    """
    Для каждого пользователя оцениваем распределение часа НАЧАЛА сессии (по кругу 24 ч, гауссово
    сглаживание sigma часов, поправка на единственное наблюдение — leave-one-out). Если
    вероятность часа начала данной сессии < p_min, сессия «нехарактерная по времени».
    Условия: у пользователя >= min_sessions сессий, в самой сессии >= min_events прослушиваний
    (одиночные случайные включения не считаем).
    Условные часы смещены относительно реальных на неизвестный сдвиг — для сравнения
    пользователя с самим собой это не важно.
    """
    sess = (listens.group_by(["uid", "session"])
            .agg(pl.col("timestamp").min().alias("start_ts"), pl.col("timestamp").max().alias("end_ts"),
                 pl.len().alias("n_events"), pl.col("day").first().alias("day"),
                 pl.col("played_sec").last().alias("last_sec"))
            .with_columns(((pl.col("start_ts") % 86400) // 3600).cast(pl.Int64).alias("start_hour"),
                          ((pl.col("end_ts") - pl.col("start_ts") + pl.col("last_sec")) / 3600)
                          .alias("hours"))
            .sort(["uid", "session"]))
    uids = np.sort(sess["uid"].unique().to_numpy())
    counts = user_matrix(sess, "start_hour", 24, uids)  # U × 24
    h = np.arange(24)
    d = np.abs(h[:, None] - h[None, :])
    d = np.minimum(d, 24 - d)
    W = np.exp(-0.5 * (d / sigma) ** 2)
    W /= W.sum(0, keepdims=True) # каждое наблюдение раздаёт массу 1
    kde = counts @ W  # U × 24
    ui = np.searchsorted(uids, sess["uid"].to_numpy())
    hh = sess["start_hour"].to_numpy()
    n_sess = counts.sum(1)[ui]
    a = 1.0 # равномерная «подушка» в 1 наблюдение
    p = (kde[ui, hh] - W[hh, hh] + a / 24) / (n_sess - 1 + a)
    return (sess.with_columns(pl.Series("p_hour", p), pl.Series("n_sessions", n_sess))
            .with_columns((-pl.col("p_hour").log(2)).alias("surprise_bits"),
                          ((pl.col("n_sessions") >= min_sessions) & (pl.col("p_hour") < p_min)
                           & (pl.col("n_events") >= min_events)).alias("flag"),
                          (pl.col("hours") >= long_hours).alias("flag_long")))


# ---------------------------------------------------------------------------
# 3. Дешёвые локальные детекторы
# ---------------------------------------------------------------------------
def skip_bursts(listens: pl.DataFrame, block: int, z_flag: float, base_blocks: int = 10,
                prior: float = 20.0, min_blocks: int = 10) -> pl.DataFrame:
    """
    Блок из `block` подряд идущих прослушиваний: число быстрых пропусков против ЛОКАЛЬНОЙ нормы —
    доли пропусков в предыдущих `base_blocks` блоках (сглаженной общей долей пользователя, prior
    «виртуальных» прослушиваний). Пользователи переключаются между режимами «ищу, что послушать»
    (почти всё пропускаю) и «слушаю» (не пропускаю), поэтому единая доля пользователя даёт слишком
    много срабатываний. Биномиальный z относительно локальной нормы затем нормируется на привычный
    разброс самого пользователя (медиана и MAD его z): отмечаем только то, что необычно ДЛЯ НЕГО.
    z > 0 — всплеск пропусков, z < 0 — пропусков нет.
    """
    t = listens.with_columns((pl.col("played_ratio_pct") < SKIP_PCT).alias("skip"),
                             (pl.col("ord") // block).alias("block"))
    user_p = t.group_by("uid").agg(pl.col("skip").mean().alias("p"))
    b = (t.group_by(["uid", "block"])
         .agg(pl.len().alias("n"), pl.col("skip").sum().alias("x"),
              pl.col("timestamp").min().alias("start_ts"), pl.col("timestamp").max().alias("end_ts"),
              pl.col("day").min().alias("day"))
         .filter(pl.col("n") == block).join(user_p, on="uid").sort(["uid", "block"])
         .with_columns(pl.int_range(pl.len()).over("uid").alias("i"),
                       pl.col("x").cum_sum().over("uid").alias("cx"))
         .with_columns((pl.col("cx").shift(1).over("uid").fill_null(0)
                        - pl.col("cx").shift(base_blocks + 1).over("uid").fill_null(0)).alias("bx"),
                       (pl.min_horizontal(pl.col("i"), pl.lit(base_blocks)) * block).alias("bn"))
         .with_columns(((pl.col("bx") + prior * pl.col("p")) / (pl.col("bn") + prior))
                       .clip(0.02, 0.98).alias("p_loc"))
         .with_columns(((pl.col("x") - pl.col("n") * pl.col("p_loc"))
                        / (pl.col("n") * pl.col("p_loc") * (1 - pl.col("p_loc"))).sqrt()).alias("z_loc"))
         .filter(pl.col("i") >= 3)
         .with_columns(pl.col("z_loc").median().over("uid").alias("z_med"),
                       pl.len().over("uid").alias("n_blocks"))
         .with_columns((((pl.col("z_loc") - pl.col("z_med")).abs().median().over("uid")) * 1.4826)
                       .alias("z_mad"))
         .with_columns(((pl.col("z_loc") - pl.col("z_med"))
                        / pl.max_horizontal(pl.col("z_mad"), pl.lit(1.0))).alias("z")))
    return (b.with_columns(pl.when(pl.col("n_blocks") >= min_blocks).then(pl.col("z")).otherwise(None).alias("z"))
            .with_columns((pl.col("z").abs() >= z_flag).fill_null(False).alias("flag"),
                          pl.when(pl.col("z") > 0).then(pl.lit("всплеск пропусков"))
                          .otherwise(pl.lit("пропусков нет")).alias("direction")))


def repeat_loops(listens: pl.DataFrame, min_run: int) -> pl.DataFrame:
    return (listens.group_by(["uid", "run"])
            .agg(pl.len().alias("run_len"), pl.col("item_id").first(), pl.col("timestamp").min().alias("start_ts"),
                 pl.col("timestamp").max().alias("end_ts"), pl.col("day").first(),
                 pl.col("played_ratio_pct").cast(pl.Float32).mean().alias("mean_played_pct"))
            .with_columns((pl.col("end_ts") - pl.col("start_ts")).alias("duration_s"))
            .filter(pl.col("run_len") >= min_run))


def same_ts_batches(listens: pl.DataFrame, min_n: int) -> pl.DataFrame:
    return (listens.group_by(["uid", "timestamp"])
            .agg(pl.len().alias("n_events"), pl.col("item_id").n_unique().alias("n_items"),
                 pl.col("day").first())
            .filter(pl.col("n_events") >= min_n))


# ---------------------------------------------------------------------------
# Сводка
# ---------------------------------------------------------------------------
def unify(kind: str, df: pl.DataFrame, score: str, details: pl.Expr) -> pl.DataFrame:
    if df.is_empty():
        return pl.DataFrame(schema={"uid": pl.UInt32, "kind": pl.String, "start_ts": pl.Int64,
                                    "end_ts": pl.Int64, "score": pl.Float64, "details": pl.String})
    return df.select(pl.col("uid").cast(pl.UInt32), pl.lit(kind).alias("kind"),
                     pl.col("start_ts").cast(pl.Int64),
                     (pl.col("end_ts") if "end_ts" in df.columns else pl.col("start_ts")).cast(pl.Int64).alias("end_ts"),
                     pl.col(score).cast(pl.Float64).alias("score"), details.alias("details"))


def report(name: str, total: int, flagged: pl.DataFrame, sort_col: str, show_cols: list[str]) -> None:
    section(f"{name}: отмечено {flagged.height:,} из {total:,} "
            f"({flagged.height / max(total, 1):.2%}), пользователей {flagged['uid'].n_unique() if flagged.height else 0}")
    if flagged.is_empty():
        return
    print("\nпользователи с наибольшим числом эпизодов:")
    print(flagged.group_by("uid").len().sort("len", descending=True).head(10))
    print("\nсамые сильные эпизоды:")
    print(flagged.sort(sort_col, descending=True).select(show_cols).head(10))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-listens", type=int, default=200)
    ap.add_argument("--max-users", type=int, default=None, help="случайная подвыборка пользователей")
    ap.add_argument("--k", type=int, default=32, help="число псевдо-жанров")
    ap.add_argument("--block", type=int, default=20, help="размер блока прослушиваний")
    ap.add_argument("--base-blocks", type=int, default=10, help="сколько прошлых блоков образуют baseline")
    ap.add_argument("--min-base", type=int, default=3, help="минимум прошлых блоков для оценки")
    ap.add_argument("--alpha", type=float, default=10.0, help="сила сглаживания глобальным распределением")
    ap.add_argument("--z", type=float, default=5.0, help="порог робастного z")
    ap.add_argument("--p-hour", type=float, default=0.001, help="порог вероятности часа начала сессии")
    ap.add_argument("--sigma", type=float, default=1.0, help="сглаживание по часам")
    ap.add_argument("--min-sessions", type=int, default=30)
    ap.add_argument("--min-session-events", type=int, default=3)
    ap.add_argument("--long-hours", type=float, default=12.0)
    ap.add_argument("--min-run", type=int, default=10, help="минимум повторов подряд для loops")
    ap.add_argument("--min-batch", type=int, default=20, help="минимум событий в один момент для batches")
    a = ap.parse_args()

    listens = load_listens(a.min_listens, a.max_users)
    print(f"Пользователей: {listens['uid'].n_unique():,}, прослушиваний: {listens.height:,}")
    clusters, centroids = item_clusters(listens["item_id"].unique(), k=a.k)
    listens = listens.join(clusters, on="item_id", how="left")
    print(f"Прослушиваний с известным псевдо-жанром: {listens['cluster'].is_not_null().mean():.1%}")

    results = []

    taste = taste_switch(listens, centroids, a.block, a.base_blocks, a.min_base, a.alpha, a.z)
    taste.write_parquet(DATA / "local_anomalies_taste.parquet")
    f = taste.filter(pl.col("flag"))
    report("1. Смена вкуса (блоки по жанрам)", taste.height, f, "z_surprise",
           ["uid", "day", "z_surprise", "surprise", "emb_shift", "new_cluster_share", "base_top_cluster", "top_cluster"])
    results.append(unify("taste", f, "z_surprise", pl.format(
        "z={}; новых жанров {}; жанр {} -> {}", pl.col("z_surprise").round(1),
        (pl.col("new_cluster_share") * 100).round(0).cast(pl.Int32).cast(pl.String) + "%",
        pl.col("base_top_cluster"), pl.col("top_cluster"))))

    tm = unusual_time(listens, a.sigma, a.min_sessions, a.p_hour, a.min_session_events, a.long_hours)
    tm.write_parquet(DATA / "local_anomalies_time.parquet")
    f = tm.filter(pl.col("flag"))
    report("2. Нехарактерное время начала сессии", tm.height, f, "surprise_bits",
           ["uid", "day", "start_hour", "n_events", "hours", "p_hour", "surprise_bits"])
    results.append(unify("time", f, "surprise_bits", pl.format(
        "старт в {} ч, p={}; {} прослушиваний", pl.col("start_hour"), pl.col("p_hour").round(4), pl.col("n_events"))))
    fl = tm.filter(pl.col("flag_long"))
    report(f"2b. Длинные сессии без пауз (>= {a.long_hours:g} ч); не обязательно бот", tm.height, fl, "hours",
           ["uid", "day", "start_hour", "n_events", "hours"])
    results.append(unify("long", fl, "hours", pl.format("сессия {} ч, {} прослушиваний",
                                                          pl.col("hours").round(1), pl.col("n_events"))))

    sk = skip_bursts(listens, a.block, a.z)
    sk.write_parquet(DATA / "local_anomalies_skips.parquet")
    f = sk.filter(pl.col("flag"))
    report("3. Всплеск / исчезновение быстрых пропусков", sk.height, f, "z",
           ["uid", "day", "direction", "x", "n", "p", "z"])
    print("\nпо направлению:", f.group_by("direction").len().rows() if f.height else "-")
    results.append(unify("skips", f.with_columns(pl.col("z").abs().alias("az")), "az", pl.format(
        "{}: {} из {} (обычно {}%)", pl.col("direction"), pl.col("x"), pl.col("n"),
        (pl.col("p") * 100).round(0).cast(pl.Int32))))

    lp = repeat_loops(listens, a.min_run)
    lp.write_parquet(DATA / "local_anomalies_loops.parquet")
    report(f"4. Один трек подряд >= {a.min_run} раз", lp.height, lp, "run_len",
           ["uid", "day", "item_id", "run_len", "mean_played_pct"])
    results.append(unify("loops", lp, "run_len", pl.format("трек {} x{} подряд", pl.col("item_id"), pl.col("run_len"))))

    bt = same_ts_batches(listens, a.min_batch)
    bt.write_parquet(DATA / "local_anomalies_batches.parquet")
    report(f"5. >= {a.min_batch} событий в один момент времени", bt.height, bt, "n_events",
           ["uid", "day", "timestamp", "n_events", "n_items"])
    results.append(unify("batches", bt.with_columns(pl.col("timestamp").alias("start_ts")), "n_events",
                         pl.format("{} событий, {} разных треков", pl.col("n_events"), pl.col("n_items"))))

    allr = pl.concat(results)
    allr.write_parquet(DATA / "local_anomalies_all.parquet")
    section("Сводка")
    print(allr.group_by("kind").agg(pl.len().alias("episodes"), pl.col("uid").n_unique().alias("users")).sort("kind"))
    multi = allr.group_by("uid").agg(pl.col("kind").n_unique().alias("n_kinds"), pl.len().alias("episodes"),
                                     pl.col("kind").unique().sort().str.join(", ").alias("kinds"))
    print("\nпользователи, у которых встретились 3+ разных вида локальных аномалий:")
    print(multi.filter(pl.col("n_kinds") >= 3).sort(["n_kinds", "episodes"], descending=True).head(20))
    print(f"\nСохранено: {DATA / 'local_anomalies_all.parquet'}")


if __name__ == "__main__":
    main()
