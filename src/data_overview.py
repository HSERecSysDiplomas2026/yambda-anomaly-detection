"""
Обзор всех данных Yambda-50M до поиска аномалий: все таблицы событий, multi_event,
эмбеддинги треков, маппинги альбомов и артистов, согласованность таблиц между собой.

Запуск из корня проекта:
    python src/data_overview.py > reports/data_overview.txt
    python src/data_overview.py --no-download # не скачивать недостающие файлы
    python src/data_overview.py --k 32 # число псевдо-жанров (кластеров эмбеддингов)

В конце — список предупреждений: на что обратить внимание перед построением детекторов.
"""

import argparse

import numpy as np
import polars as pl

from common import (DATA, HF_FILES, SMALL_EMB, find, ensure, item_clusters, load_embeddings,
                    pl_config, scan, section)

pl_config()
WARNINGS: list[str] = []


def warn(msg: str) -> None:
    WARNINGS.append(msg)
    print(f"  [!] {msg}")


def gini(x: np.ndarray) -> float:
    x = np.sort(x.astype(float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


# ---------------------------------------------------------------------------
# 1. Файлы и схемы
# ---------------------------------------------------------------------------
def files_and_schemas(download: bool) -> dict[str, pl.LazyFrame]:
    section("1. Файлы, размеры и схемы")
    frames = {}
    for name in HF_FILES:
        p = find(name)
        if p is None and name == "embeddings" and SMALL_EMB.exists():
            print(f"\nembeddings: исходный файл удалён, используем компактный {SMALL_EMB.name}")
            continue
        if p is None and download:
            try:
                p = ensure(name)
            except Exception as e:  # нет сети / файла в репозитории
                warn(f"{name}: не удалось скачать ({type(e).__name__}: {e})")
                continue
        if p is None:
            warn(f"{name}: файла нет в {DATA}")
            continue
        lf = scan(name, download=False)
        n = lf.select(pl.len()).collect().item()
        print(f"\n{name}: {n:,} строк, {p.stat().st_size / 1e6:.1f} МБ  ({p})")
        for col, dt in lf.collect_schema().items():
            print(f"   {col:28s} {dt}")
        frames[name] = lf
    return frames


# ---------------------------------------------------------------------------
# 2. Таблицы событий
# ---------------------------------------------------------------------------
def event_tables(fr: dict[str, pl.LazyFrame]) -> None:
    section("2. Таблицы событий: пользователи, треки, время, пропуски")
    rows = []
    for name in ["listens", "likes", "dislikes", "unlikes", "undislikes"]:
        if name not in fr:
            continue
        lf = fr[name]
        r = lf.select(
            pl.len().alias("rows"),
            pl.col("uid").n_unique().alias("users"),
            pl.col("item_id").n_unique().alias("items"),
            pl.col("timestamp").min().alias("ts_min"),
            pl.col("timestamp").max().alias("ts_max"),
            (pl.col("timestamp") % 5 != 0).sum().alias("ts_not_mult5"),
        ).collect().with_columns(pl.lit(name).alias("table"))
        rows.append(r)
        nulls = lf.null_count().collect()
        if sum(nulls.row(0)) > 0:
            warn(f"{name}: есть пропуски {dict(zip(nulls.columns, nulls.row(0)))}")
        if r["ts_not_mult5"][0] > 0:
            warn(f"{name}: {r['ts_not_mult5'][0]} timestamp не кратны 5 с")
    print(pl.concat(rows).select("table", "rows", "users", "items", "ts_min", "ts_max", "ts_not_mult5"))

    print("\nЧисловые колонки listens:")
    print(fr["listens"].select("is_organic", "played_ratio_pct", "track_length_seconds").collect().describe())

    for name in ["likes", "dislikes", "unlikes", "undislikes"]:
        if name in fr and "is_organic" in fr[name].collect_schema().names():
            print(f"\n{name}: доля is_organic =",
                  round(fr[name].select(pl.col("is_organic").mean()).collect().item(), 3))

    print("\nСобытия на пользователя (по каждой таблице):")
    for name in ["listens", "likes", "dislikes", "unlikes", "undislikes"]:
        if name in fr:
            c = fr[name].group_by("uid").len().collect()["len"]
            print(f"  {name:11s} медиана {c.median():>8.0f}  p90 {c.quantile(0.9):>8.0f}  "
                  f"p99 {c.quantile(0.99):>8.0f}  max {c.max():>8}")


# ---------------------------------------------------------------------------
# 3. multi_event и согласованность таблиц
# ---------------------------------------------------------------------------
def consistency(fr: dict[str, pl.LazyFrame]) -> None:
    section("3. Согласованность таблиц между собой")

    if "multi_event" in fr:
        me = fr["multi_event"]
        et = me.group_by("event_type").len().sort("len", descending=True).collect()
        print("multi_event по типам событий:")
        print(et)
        ref = {n: fr[n].select(pl.len()).collect().item() for n in
               ["listens", "likes", "dislikes", "unlikes", "undislikes"] if n in fr}
        for r in et.iter_rows():
            t = {"listen": "listens", "like": "likes", "dislike": "dislikes", "unlike": "unlikes",
                 "undislike": "undislikes"}.get(str(r[0]), str(r[0]))
            if t in ref and ref[t] != r[1]:
                warn(f"multi_event[{t}] = {r[1]:,}, а в отдельной таблице {ref[t]:,}")
        print("\nПропуски в multi_event по типам (ожидаемо: played_ratio/track_length только у listen):")
        print(me.group_by("event_type").agg(
            pl.col("played_ratio_pct").null_count().alias("null_played_ratio"),
            pl.col("track_length_seconds").null_count().alias("null_track_len"),
            pl.len(),
        ).collect())

    # пересечения множеств пользователей
    sets = {n: fr[n].select("uid").unique().collect()["uid"]
            for n in ["listens", "likes", "dislikes", "unlikes", "undislikes"] if n in fr}
    allu = pl.concat(list(sets.values())).unique()
    print(f"\nВсего пользователей во всех таблицах: {allu.len():,}")
    for n, s in sets.items():
        print(f"  {n:11s}: {s.len():>6,}  из них без прослушиваний: "
              f"{s.filter(~s.is_in(sets['listens'].implode())).len() if n != 'listens' else '-'}")

    # лайки vs прослушивания: слушал ли пользователь трек до лайка
    if "likes" in fr:
        first = fr["listens"].group_by(["uid", "item_id"]).agg(pl.col("timestamp").min().alias("first_listen"))
        lk = fr["likes"].join(first, on=["uid", "item_id"], how="left").collect()
        total = lk.height
        never = lk["first_listen"].is_null().sum()
        before = (lk["first_listen"] <= lk["timestamp"]).sum()
        after = (lk["first_listen"] > lk["timestamp"]).sum()
        print(f"\nЛайки ({total:,}) относительно прослушиваний того же трека тем же пользователем:")
        print(f"  слушал раньше / в тот же момент: {before / total:.1%}")
        print(f"  слушал только после лайка:       {after / total:.1%}")
        print(f"  не слушал вообще:                {never / total:.1%}")
        d = lk.filter(pl.col("first_listen") <= pl.col("timestamp")).select(
            ((pl.col("timestamp") - pl.col("first_listen")) / 3600).alias("h"))["h"]
        print("  часов от первого прослушивания до лайка:", d.describe().filter(
            pl.col("statistic").is_in(["50%", "75%", "max"])).rows())

    # unlike без предшествующего like
    if "likes" in fr and "unlikes" in fr:
        lk_first = fr["likes"].group_by(["uid", "item_id"]).agg(pl.col("timestamp").min().alias("t_like"))
        ul = fr["unlikes"].join(lk_first, on=["uid", "item_id"], how="left").collect()
        orphan = (ul["t_like"].is_null() | (ul["t_like"] > ul["timestamp"])).sum()
        print(f"\nСнятий лайка без предшествующего лайка: {orphan:,} из {ul.height:,}")
        if orphan:
            warn(f"{orphan:,} unlike без предшествующего like (возможны лайки до начала периода)")

    # длина трека должна быть постоянной у трека
    multi_len = (fr["listens"].group_by("item_id")
                 .agg(pl.col("track_length_seconds").n_unique().alias("n")).filter(pl.col("n") > 1)
                 .select(pl.len()).collect().item())
    print(f"\nТреков с несколькими разными track_length_seconds: {multi_len}")
    if multi_len:
        warn(f"{multi_len} треков имеют несколько значений длины")


# ---------------------------------------------------------------------------
# 4. Треки: популярность
# ---------------------------------------------------------------------------
def items(fr: dict[str, pl.LazyFrame]) -> pl.DataFrame:
    section("4. Треки: распределение популярности")
    pop = (fr["listens"].group_by("item_id")
           .agg(pl.len().alias("n_listens"), pl.col("uid").n_unique().alias("n_users")).collect())
    n = pop["n_listens"].to_numpy()
    top1 = np.sort(n)[::-1][: max(1, len(n) // 100)].sum() / n.sum()
    print(f"треков с прослушиваниями: {pop.height:,}")
    print(pop.select("n_listens", "n_users").describe())
    print(f"Gini по прослушиваниям: {gini(n):.3f};  доля топ-1% треков: {top1:.1%}")
    print(f"треков, которые слушал один пользователь: {(pop['n_users'] == 1).sum():,} "
          f"({(pop['n_users'] == 1).mean():.1%})")
    return pop


# ---------------------------------------------------------------------------
# 5. Эмбеддинги
# ---------------------------------------------------------------------------
def embeddings(fr: dict[str, pl.LazyFrame], pop: pl.DataFrame, k: int) -> None:
    section("5. Эмбеддинги треков")
    big = "embeddings" in fr
    if not big and not SMALL_EMB.exists():
        warn("эмбеддинги недоступны — псевдо-жанры построить нельзя")
        return
    if big:
        lf = fr["embeddings"]
        names = lf.collect_schema().names()
        print("колонки:", names)
        n_all = lf.select(pl.len()).collect().item()
        n_uniq = lf.select(pl.col("item_id").n_unique()).collect().item()
        print(f"строк: {n_all:,}, уникальных item_id: {n_uniq:,}")
        if n_all != n_uniq:
            warn("в embeddings есть дубликаты item_id")

    ids, x = load_embeddings(pop["item_id"])
    print(f"эмбеддинги для треков из listens: {len(ids):,}, размерность {x.shape[1]}")

    # покрытие
    cov = pop.join(ids.to_frame("item_id").with_columns(pl.lit(True).alias("has")), on="item_id", how="left") \
        .with_columns(pl.col("has").fill_null(False))
    share_items = cov["has"].mean()
    share_listens = cov.filter(pl.col("has"))["n_listens"].sum() / cov["n_listens"].sum()
    print(f"покрытие: треков {share_items:.1%}, прослушиваний {share_listens:.1%}")
    cov = cov.with_columns((pl.col("n_listens").rank("ordinal") * 10 // (pl.len() + 1)).alias("pop_decile"))
    print("покрытие по децилям популярности (0 = самые редкие):")
    print(cov.group_by("pop_decile").agg(pl.col("has").mean().round(3).alias("coverage"),
                                         pl.len()).sort("pop_decile"))
    if share_listens < 0.95:
        warn(f"эмбеддинги есть только для {share_listens:.1%} прослушиваний")

    # здоровье векторов: одна порция из исходного файла (память не растёт); если файл удалён — пропуск
    if big:
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(ensure("embeddings", download=False))
        raw_col = "embed" if "embed" in names else names[-1]
        first = next(pf.iter_batches(batch_size=50_000, columns=[raw_col]))
        r = first.column(0).flatten().to_numpy(zero_copy_only=False).astype(np.float32)
        r = r.reshape(first.num_rows, -1)
        norms = np.linalg.norm(r, axis=1)
        print(f"\nпервые {len(r):,} векторов исходного файла ({raw_col}): NaN {int(np.isnan(r).sum())}, "
              f"inf {int(np.isinf(r).sum())}, нулевых {int((norms == 0).sum())}")
        print("норма:", dict(zip(["min", "p25", "median", "p75", "max"],
                                 np.percentile(norms, [0, 25, 50, 75, 100]).round(3).tolist())))
        if np.isnan(r).any() or (norms == 0).any():
            warn("в эмбеддингах есть NaN или нулевые векторы")

    rng = np.random.default_rng(0)
    # эффективная размерность
    s = x[rng.choice(len(x), min(len(x), 50_000), replace=False)]
    sv = np.linalg.svd(s - s.mean(0), compute_uv=False) ** 2
    ev = sv / sv.sum()
    print(f"эффективная размерность (participation ratio): {1 / (ev ** 2).sum():.1f} из {x.shape[1]}; "
          f"компонент до 90% дисперсии: {int(np.searchsorted(np.cumsum(ev), 0.9) + 1)}")

    # случайные пары
    a, b = rng.integers(0, len(x), 200_000), rng.integers(0, len(x), 200_000)
    rand_cos = (x[a] * x[b]).sum(1)
    print(f"косинус случайных пар: среднее {rand_cos.mean():.3f}, std {rand_cos.std():.3f}")

    # соседние прослушивания одного пользователя ближе, чем случайные?
    # (проверка, что по эмбеддингам вообще можно судить о «смене вкуса»)
    idx = np.full(int(pop["item_id"].max()) + 1, -1, dtype=np.int32)
    idx[ids.to_numpy()] = np.arange(len(ids))
    lis = (fr["listens"].filter(pl.col("played_ratio_pct") >= 50)
           .sort(["uid", "timestamp"], maintain_order=True)
           .select("uid", "item_id").head(5_000_000).collect())
    it = lis["item_id"].to_numpy(); u = lis["uid"].to_numpy()
    same = u[1:] == u[:-1]
    i1, i2 = idx[it[:-1][same]], idx[it[1:][same]]
    ok = (i1 >= 0) & (i2 >= 0) & (i1 != i2)
    sel = rng.choice(np.flatnonzero(ok), min(200_000, int(ok.sum())), replace=False)
    nb_cos = (x[i1[sel]] * x[i2[sel]]).sum(1)
    print(f"косинус соседних (засчитанных) прослушиваний: среднее {nb_cos.mean():.3f}  "
          f"(случайные пары: {rand_cos.mean():.3f})")
    if nb_cos.mean() - rand_cos.mean() < 0.02:
        warn("соседние прослушивания почти не ближе случайных пар: эмбеддинги слабо отражают вкус")

    # псевдо-жанры
    cl, cent = item_clusters(pop["item_id"], k=k)
    print(f"\nпсевдо-жанры: k-means, k={k}")
    sizes = cl.group_by("cluster").len().join(
        cl.join(pop, on="item_id").group_by("cluster").agg(pl.col("n_listens").sum()), on="cluster"
    ).with_columns((pl.col("n_listens") / pl.col("n_listens").sum()).round(3).alias("share_listens")) \
        .sort("share_listens", descending=True)
    print(sizes.head(10))
    print(f"доля прослушиваний в топ-3 кластерах: {sizes['share_listens'].head(3).sum():.1%}; "
          f"в самом маленьком: {sizes['share_listens'].min():.2%}")
    sim = x @ cent.T
    own = sim[np.arange(len(x)), cl.join(ids.to_frame("item_id"), on="item_id", how="right")["cluster"].to_numpy()]
    print(f"средний косинус трека до центроида своего кластера: {own.mean():.3f}")


# ---------------------------------------------------------------------------
# 6. Маппинги артистов и альбомов
# ---------------------------------------------------------------------------
def mappings(fr: dict[str, pl.LazyFrame], pop: pl.DataFrame, k: int) -> None:
    section("6. Артисты и альбомы")
    for name, key in (("artist_item_mapping", "artist_id"), ("album_item_mapping", "album_id")):
        if name not in fr:
            warn(f"{name} недоступен")
            continue
        m = fr[name].collect()
        print(f"\n{name}: {m.height:,} строк, колонки {m.columns}")
        if key not in m.columns:
            warn(f"{name}: нет колонки {key}")
            continue
        per_item = m.group_by("item_id").agg(pl.col(key).n_unique().alias("n"))
        print(f"  уникальных {key}: {m[key].n_unique():,};  "
              f"треков с несколькими {key}: {(per_item['n'] > 1).sum():,}")
        per = m.group_by(key).len()["len"]
        print(f"  треков на {key}: медиана {per.median():.0f}, p99 {per.quantile(0.99):.0f}, max {per.max()}")
        cov = pop.join(m.select("item_id").unique(), on="item_id", how="left", coalesce=False)
        has = cov["item_id_right"].is_not_null()
        print(f"  покрытие: треков {has.mean():.1%}, прослушиваний "
              f"{cov.filter(has)['n_listens'].sum() / cov['n_listens'].sum():.1%}")

    # насколько кластеры эмбеддингов согласуются с артистами (проверка «жанровости» кластеров)
    if "artist_item_mapping" in fr and "embeddings" in fr:
        cl, _ = item_clusters(pop["item_id"], k=k)
        am = fr["artist_item_mapping"].collect().with_columns(pl.col("item_id").cast(pl.UInt32)) \
            .join(cl, on="item_id")
        g = am.group_by("artist_id").agg(pl.len().alias("n"),
                                         pl.col("cluster").mode().first().alias("m"),
                                         pl.col("cluster").value_counts().struct.field("count").max().alias("top"))
        g = g.filter(pl.col("n") >= 5)
        if g.height:
            print(f"\nЧистота кластеров по артистам (артисты с 5+ треков, {g.height:,} шт.): "
                  f"доля треков артиста в его главном кластере — среднее {(g['top'] / g['n']).mean():.2f}, "
                  f"при случайных кластерах было бы около {1 / k:.2f}")


# ---------------------------------------------------------------------------
# 7. Время
# ---------------------------------------------------------------------------
def timeline(fr: dict[str, pl.LazyFrame]) -> None:
    section("7. Временная шкала: активность по дням в каждой таблице")
    rows = []
    for name in ["listens", "likes", "dislikes", "unlikes", "undislikes"]:
        if name in fr:
            d = (fr[name].select((pl.col("timestamp") // 86400).alias("day")).group_by("day").len()
                 .collect().with_columns(pl.lit(name).alias("table")))
            rows.append(d)
    t = pl.concat(rows)
    print(t.group_by("table").agg(pl.col("day").min().alias("first_day"), pl.col("day").max().alias("last_day"),
                                  pl.col("day").n_unique().alias("days_with_events"),
                                  pl.col("len").median().alias("median_per_day")).sort("table"))
    spans = t.group_by("table").agg(pl.col("day").min().alias("a"), pl.col("day").max().alias("b"))
    if spans["a"].max() - spans["a"].min() > 7 or spans["b"].max() - spans["b"].min() > 7:
        warn("таблицы покрывают разные периоды времени")

    dup = (fr["listens"].group_by(["uid", "timestamp"]).len().filter(pl.col("len") > 1)
           .select(pl.col("len").sum().alias("events"), pl.len().alias("moments")).collect())
    print(f"\nlistens: моментов времени с 2+ событиями у одного пользователя: {dup['moments'][0]:,} "
          f"({dup['events'][0]:,} событий)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--k", type=int, default=32)
    a = ap.parse_args()

    fr = files_and_schemas(not a.no_download)
    if "listens" not in fr:
        raise SystemExit("Нет listens.parquet — запустите без --no-download или python src/download_data.py")
    event_tables(fr)
    consistency(fr)
    pop = items(fr)
    embeddings(fr, pop, a.k)
    mappings(fr, pop, a.k)
    timeline(fr)

    section("Предупреждения")
    print("\n".join(f"- {w}" for w in WARNINGS) if WARNINGS else "нет")


if __name__ == "__main__":
    main()
