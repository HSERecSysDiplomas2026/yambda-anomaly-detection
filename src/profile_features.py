"""
Формализация признаков профиля пользователя и табличные детекторы
аномалий профиля: Isolation Forest, LOF и робастный z-score.

Запуск из корня проекта:
    python src/profile_features.py > reports/profile_features.txt
    python src/profile_features.py --max-users 500 --no-taste

Результаты:
    data/user_features.parquet — таблица признаков (сырые значения)
    data/user_scores.parquet   — оценки трёх детекторов, рейтинг и главные «виновные» признаки

Группы признаков (названия групп можно исключать через --drop-groups):
    volume   — объём и разнообразие
    playback — доли пропусков/дослушиваний (по источнику: органика и рекомендации отдельно)
    time     — суточный режим, сессии, паузы
    repeat   — повторы
    taste    — разнообразие и дрейф вкуса по псевдо-жанрам (кластерам эмбеддингов)
    popular  — насколько нишевые треки слушает пользователь
    feedback — лайки/дизлайки/снятия
"""

import argparse

import numpy as np
import polars as pl

from common import (COUNTED_PCT, DATA, SESSION_GAP, SKIP_PCT, find, item_clusters, load_listens,
                    pl_config, robust_z, scan, section, user_matrix)

pl_config()


def entropy(m: np.ndarray) -> np.ndarray:
    p = m / np.maximum(m.sum(1, keepdims=True), 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.nansum(np.where(p > 0, p * np.log(p), 0), axis=1)


# ---------------------------------------------------------------------------
# Признаки
# ---------------------------------------------------------------------------
def build_features(listens: pl.DataFrame, k: int, use_taste: bool) -> tuple[pl.DataFrame, dict[str, str]]:
    groups: dict[str, str] = {}

    def reg(group: str, cols: list[str]) -> None:
        groups.update({c: group for c in cols})

    uids = np.sort(listens["uid"].unique().to_numpy())
    skip = pl.col("played_ratio_pct") < SKIP_PCT
    org = pl.col("is_organic") == 1

    # объём + воспроизведение
    f = listens.group_by("uid").agg(
        pl.len().alias("n_listens"),
        pl.col("day").n_unique().alias("n_active_days"),
        pl.col("item_id").n_unique().alias("n_unique_items"),
        skip.mean().alias("skip_share"),
        (pl.col("played_ratio_pct") == 0).mean().alias("zero_share"),
        (pl.col("played_ratio_pct") >= 100).mean().alias("full_share"),
        (pl.col("played_ratio_pct") > 100).mean().alias("over100_share"),
        pl.col("played_ratio_pct").cast(pl.Float32).mean().alias("mean_played_pct"),
        org.mean().alias("organic_share"),
        skip.filter(org).mean().alias("skip_share_organic"),
        skip.filter(~org).mean().alias("skip_share_reco"),
        pl.col("track_length_seconds").cast(pl.Float32).mean().alias("mean_track_len"),
        (pl.col("gap") == 0).mean().alias("same_ts_share"),
        (pl.col("timestamp").max() - pl.col("timestamp").min()).alias("span_sec"),
    ).with_columns(
        (pl.col("n_listens") / pl.col("n_active_days")).alias("listens_per_active_day"),
        (1 - pl.col("n_unique_items") / pl.col("n_listens")).alias("repeat_share"),
        (pl.col("span_sec") / 86400).alias("span_days"),
        pl.col("skip_share_organic").fill_null(pl.col("skip_share")),
        pl.col("skip_share_reco").fill_null(pl.col("skip_share")),
    ).drop("span_sec")
    reg("volume", ["n_listens", "n_active_days", "n_unique_items", "listens_per_active_day", "span_days"])
    reg("playback", ["skip_share", "zero_share", "full_share", "over100_share", "mean_played_pct",
                     "organic_share", "skip_share_organic", "skip_share_reco", "mean_track_len", "same_ts_share"])
    reg("repeat", ["repeat_share"])

    # время: суточный режим
    hc = user_matrix(listens, "hour", 24, uids)
    sh = hc / hc.sum(1, keepdims=True)
    quiet = sum(np.roll(sh, -i, axis=1) for i in range(3)).min(axis=1)
    f = f.join(pl.DataFrame({"uid": uids, "quiet_3h_share": quiet, "hour_entropy": entropy(hc)}),
               on="uid", how="left")
    wc = user_matrix(listens.with_columns((pl.col("day") % 7).alias("dow")), "dow", 7, uids)
    f = f.join(pl.DataFrame({"uid": uids, "weekday_entropy": entropy(wc)}), on="uid", how="left")

    # время: сессии, паузы, дни
    sess = listens.group_by(["uid", "session"]).agg(
        ((pl.col("timestamp").max() - pl.col("timestamp").min() + pl.col("played_sec").last()) / 3600)
        .alias("hours"), pl.len().alias("n"))
    f = f.join(sess.group_by("uid").agg(
        pl.col("hours").max().alias("max_session_h"), pl.col("hours").mean().alias("mean_session_h"),
        (pl.col("hours") > 12).sum().alias("sessions_over_12h"), pl.len().alias("n_sessions")),
        on="uid", how="left")
    daily = listens.group_by(["uid", "day"]).agg((pl.col("played_sec").sum() / 3600).alias("h"))
    f = f.join(daily.group_by("uid").agg(
        pl.col("h").max().alias("max_hours_per_day"), pl.col("h").quantile(0.95).alias("p95_hours_per_day"),
        (pl.col("h") > 16).sum().alias("days_over_16h")), on="uid", how="left")
    breaks = listens.group_by("uid").agg((pl.col("gap") >= 5 * 3600).sum().alias("n_breaks_5h"))
    f = (f.join(breaks, on="uid", how="left")
         .with_columns((pl.col("n_breaks_5h") / pl.col("n_active_days")).alias("breaks_5h_per_day"),
                       (pl.col("n_sessions") / pl.col("n_active_days")).alias("sessions_per_day")))
    gaps = listens.filter(pl.col("gap").is_between(1, SESSION_GAP))
    mode = (gaps.group_by(["uid", "gap"]).len().sort("len", descending=True).group_by("uid")
            .agg(pl.col("len").first().alias("mc"), pl.col("len").sum().alias("ng"))
            .with_columns((pl.col("mc") / pl.col("ng")).alias("mode_gap_share")).select("uid", "mode_gap_share"))
    gstat = gaps.group_by("uid").agg((pl.col("gap").std() / pl.col("gap").mean()).alias("gap_cv"),
                                     pl.col("gap").median().alias("median_gap_sec"))
    f = f.join(mode, on="uid", how="left").join(gstat, on="uid", how="left")
    reg("time", ["quiet_3h_share", "hour_entropy", "weekday_entropy", "max_session_h", "mean_session_h",
                 "sessions_over_12h", "n_sessions", "sessions_per_day", "max_hours_per_day", "p95_hours_per_day",
                 "days_over_16h", "breaks_5h_per_day", "mode_gap_share", "gap_cv", "median_gap_sec"])

    # повторы
    rep = listens.group_by(["uid", "run"]).len().group_by("uid").agg(pl.col("len").max().alias("max_same_in_a_row"))
    top = (listens.group_by(["uid", "item_id"]).len().group_by("uid").agg(pl.col("len").max().alias("top_item_plays")))
    f = (f.join(rep, on="uid", how="left").join(top, on="uid", how="left")
         .with_columns((pl.col("top_item_plays") / pl.col("n_listens")).alias("top_item_share")).drop("top_item_plays"))
    reg("repeat", ["max_same_in_a_row", "top_item_share"])

    # популярность треков
    pop = listens.group_by("item_id").agg(pl.col("uid").n_unique().alias("pop"))
    pp = listens.select("uid", "item_id").join(pop, on="item_id").group_by("uid").agg(
        pl.col("pop").log10().mean().alias("mean_log_pop"), (pl.col("pop") <= 5).mean().alias("niche_share"))
    f = f.join(pp, on="uid", how="left")
    reg("popular", ["mean_log_pop", "niche_share"])

    # вкус по псевдо-жанрам
    if use_taste:
        cl, cent = item_clusters(listens["item_id"].unique(), k=k)
        q = listens.join(cl, on="item_id").filter(pl.col("played_ratio_pct") >= COUNTED_PCT)
        q = q.with_columns((pl.col("ord") <= pl.col("ord").median().over("uid")).alias("first_half"))
        cc = user_matrix(q, "cluster", k, uids)
        p = cc / np.maximum(cc.sum(1, keepdims=True), 1)
        v = p @ cent                                                    # средний эмбеддинг (по центроидам)
        h1 = user_matrix(q.filter(pl.col("first_half")), "cluster", k, uids)
        h2 = user_matrix(q.filter(~pl.col("first_half")), "cluster", k, uids)
        v1, v2 = (h1 / np.maximum(h1.sum(1, keepdims=True), 1)) @ cent, (h2 / np.maximum(h2.sum(1, keepdims=True), 1)) @ cent
        drift = 1 - (v1 * v2).sum(1) / np.maximum(np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1), 1e-12)
        f = f.join(pl.DataFrame({
            "uid": uids, "genre_entropy": entropy(cc), "top_genre_share": p.max(1),
            "taste_concentration": np.linalg.norm(v, axis=1), "taste_drift": drift}), on="uid", how="left")
        reg("taste", ["genre_entropy", "top_genre_share", "taste_concentration", "taste_drift"])

    # обратная связь
    fb = pl.DataFrame({"uid": uids})
    pairs = listens.select("uid", "item_id").unique()
    for name in ("likes", "dislikes", "unlikes"):
        if find(name) is None:
            continue
        t = scan(name, download=False).collect().filter(pl.col("uid").is_in(uids))
        agg = t.group_by("uid").agg(pl.len().alias(f"n_{name}"))
        if name == "likes":
            hr = t.with_columns((pl.col("timestamp") // 3600).alias("h")).group_by(["uid", "h"]).len() \
                .group_by("uid").agg(pl.col("len").max().alias("max_likes_per_hour"))
            unheard = (t.join(pairs, on=["uid", "item_id"], how="anti").group_by("uid").len()
                       .rename({"len": "likes_unheard"}))
            agg = agg.join(hr, on="uid", how="left").join(unheard, on="uid", how="left")
        fb = fb.join(agg, on="uid", how="left")
    fb = fb.with_columns(pl.all().exclude("uid").fill_null(0))
    f = f.join(fb, on="uid", how="left")
    cols = []
    if "n_likes" in fb.columns:
        f = f.with_columns((pl.col("n_likes") / pl.col("n_listens")).alias("likes_per_listen"),
                           (pl.col("likes_unheard") / pl.col("n_likes").clip(lower_bound=1)).alias("likes_unheard_share"))
        cols += ["likes_per_listen", "likes_unheard_share", "max_likes_per_hour"]
    if "n_dislikes" in fb.columns:
        f = f.with_columns((pl.col("n_dislikes") / pl.col("n_listens")).alias("dislikes_per_listen"))
        cols += ["dislikes_per_listen"]
    if "n_unlikes" in fb.columns and "n_likes" in fb.columns:
        f = f.with_columns((pl.col("n_unlikes") / pl.col("n_likes").clip(lower_bound=1)).alias("unlike_ratio"))
        cols += ["unlike_ratio"]
    reg("feedback", cols)
    return f, groups


# ---------------------------------------------------------------------------
# Преобразования и детекторы
# ---------------------------------------------------------------------------
LOG_FEATURES = {"n_listens", "n_active_days", "n_unique_items", "listens_per_active_day", "span_days",
                "max_session_h", "mean_session_h", "sessions_over_12h", "n_sessions", "max_hours_per_day",
                "p95_hours_per_day", "days_over_16h", "max_same_in_a_row", "median_gap_sec",
                "max_likes_per_hour", "mean_track_len", "sessions_per_day", "breaks_5h_per_day"}


def transform(f: pl.DataFrame, cols: list[str]) -> np.ndarray:
    """log1p для тяжёлых хвостов, пропуски -> медиана."""
    x = f.select(cols).to_numpy().astype(float)
    for j, c in enumerate(cols):
        if c in LOG_FEATURES:
            x[:, j] = np.log1p(np.clip(x[:, j], 0, None))
        col = x[:, j]
        col[~np.isfinite(col)] = np.nanmedian(col[np.isfinite(col)]) if np.isfinite(col).any() else 0.0
    return x


def ranks(x: np.ndarray) -> np.ndarray:
    """Ранг 0..1 (1 = самый аномальный)."""
    return np.argsort(np.argsort(x)) / max(len(x) - 1, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-listens", type=int, default=200)
    ap.add_argument("--max-users", type=int, default=None)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--no-taste", action="store_true", help="не использовать эмбеддинги")
    ap.add_argument("--drop-groups", nargs="*", default=[], help="группы признаков, которые исключить")
    ap.add_argument("--trees", type=int, default=500)
    ap.add_argument("--neighbors", type=int, default=35)
    ap.add_argument("--top", type=int, default=30)
    a = ap.parse_args()

    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import LocalOutlierFactor

    listens = load_listens(a.min_listens, a.max_users)
    print(f"Пользователей: {listens['uid'].n_unique():,}")
    f, groups = build_features(listens, a.k, not a.no_taste)
    f.write_parquet(DATA / "user_features.parquet")

    cols = [c for c, g in groups.items() if g not in a.drop_groups and c in f.columns]
    section(f"1. Признаки ({len(cols)}) по группам")
    for g in sorted(set(groups.values())):
        print(f"{g:9s}", [c for c in cols if groups[c] == g])
    print("\nСводка по признакам:")
    q = pl.DataFrame({
        "feature": cols,
        "group": [groups[c] for c in cols],
        "median": [float(f[c].median()) for c in cols],
        "p01": [float(f[c].quantile(0.01)) for c in cols],
        "p99": [float(f[c].quantile(0.99)) for c in cols],
        "max": [float(f[c].max()) for c in cols],
    })
    print(q)

    x = transform(f, cols)
    xs = np.column_stack([np.clip(robust_z(x[:, j]), -10, 10) for j in range(x.shape[1])])

    # 1) робастный z: максимум |z| по признакам
    absz = np.abs(xs)
    s_z = absz.max(1)
    # 2) Isolation Forest на преобразованных признаках
    iso = IsolationForest(n_estimators=a.trees, random_state=0, n_jobs=-1).fit(x)
    s_if = -iso.score_samples(x)
    # 3) LOF на робастно масштабированных признаках
    lof = LocalOutlierFactor(n_neighbors=min(a.neighbors, len(x) - 1)).fit(xs)
    s_lof = -lof.negative_outlier_factor_

    r = np.column_stack([ranks(s_z), ranks(s_if), ranks(s_lof)])
    ens = r.mean(1)
    top_feat = np.argsort(-absz, axis=1)[:, :3]
    why = [", ".join(f"{cols[j]}({xs[i, j]:+.1f})" for j in top_feat[i]) for i in range(len(x))]
    scores = pl.DataFrame({
        "uid": f["uid"], "n_listens": f["n_listens"], "score_robust_z": s_z, "score_iforest": s_if,
        "score_lof": s_lof, "rank_ensemble": ens, "top_features": why}).sort("rank_ensemble", descending=True)
    scores.write_parquet(DATA / "user_scores.parquet")

    section("2. Согласие детекторов")
    names = ["robust_z", "iforest", "lof"]
    print("корреляция рангов (Спирмен):")
    print(pl.DataFrame(np.corrcoef(r.T).round(2), schema=names).with_columns(pl.Series("detector", names)))
    n_top = max(1, len(x) // 100)
    tops = [set(np.argsort(-s)[:n_top]) for s in (s_z, s_if, s_lof)]
    print(f"\nпересечение топ-1% ({n_top} пользователей):")
    for i in range(3):
        print("  ", names[i], [len(tops[i] & tops[j]) for j in range(3)])

    section(f"3. Топ-{a.top} по ансамблю (средний ранг трёх детекторов)")
    print(scores.head(a.top))
    print("\nПризнаки, которые чаще всего оказываются главными у топ-100:")
    cnt: dict[str, int] = {}
    for s in scores["top_features"].head(100):
        for tok in s.split(", "):
            cnt[tok.split("(")[0]] = cnt.get(tok.split("(")[0], 0) + 1
    print(sorted(cnt.items(), key=lambda kv: -kv[1])[:10])
    print(f"\nСохранено: {DATA / 'user_features.parquet'}, {DATA / 'user_scores.parquet'}")


if __name__ == "__main__":
    main()
