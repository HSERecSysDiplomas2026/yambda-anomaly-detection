"""
Общие функции для скриптов проекта: поиск/скачивание файлов Yambda,
загрузка прослушиваний с производными колонками, псевдо-жанры по эмбеддингам.

Данные ищутся в data/<имя>.parquet и data/flat/50m/<имя>.parquet
(так, как их скачивают download_data.py и ноутбуки). Путь можно переопределить
переменной окружения YAMBDA_DATA.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("YAMBDA_DATA", ROOT / "data"))
REPORTS = ROOT / "reports"

HF_REPO = "yandex/yambda"
HF_FILES = {
    "listens": "flat/50m/listens.parquet",
    "likes": "flat/50m/likes.parquet",
    "dislikes": "flat/50m/dislikes.parquet",
    "unlikes": "flat/50m/unlikes.parquet",
    "undislikes": "flat/50m/undislikes.parquet",
    "multi_event": "flat/50m/multi_event.parquet",
    "embeddings": "embeddings.parquet",
    "album_item_mapping": "album_item_mapping.parquet",
    "artist_item_mapping": "artist_item_mapping.parquet",
}

SESSION_GAP = 30 * 60   # пауза больше 30 минут = новая сессия
COUNTED_PCT = 50        # прослушивание засчитано, если проиграно >= 50% трека
SKIP_PCT = 10           # «быстрый пропуск»: проиграно меньше 10% трека


def pl_config() -> None:
    pl.Config.set_tbl_rows(40)
    pl.Config.set_tbl_cols(20)
    pl.Config.set_tbl_width_chars(200)
    pl.Config.set_fmt_str_lengths(60)


def section(title: str) -> None:
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)


def find(name: str) -> Path | None:
    for p in (DATA / f"{name}.parquet", DATA / HF_FILES[name]):
        if p.exists():
            return p
    return None


def ensure(name: str, download: bool = True) -> Path:
    """Путь к файлу; если его нет — скачивает с Hugging Face (если разрешено)."""
    p = find(name)
    if p is not None:
        return p
    if not download:
        raise FileNotFoundError(f"Нет файла {name}.parquet в {DATA}")
    from huggingface_hub import hf_hub_download
    DATA.mkdir(parents=True, exist_ok=True)
    print(f"Скачиваю {HF_FILES[name]} ...")
    return Path(hf_hub_download(repo_id=HF_REPO, repo_type="dataset",
                                filename=HF_FILES[name], local_dir=DATA))


def scan(name: str, download: bool = True) -> pl.LazyFrame:
    """Ленивое чтение таблицы с приведением ключей к единым типам."""
    lf = pl.scan_parquet(ensure(name, download))
    names = lf.collect_schema().names()
    casts = []
    for c, t in (("uid", pl.UInt32), ("item_id", pl.UInt32), ("timestamp", pl.Int64)):
        if c in names:
            casts.append(pl.col(c).cast(t))
    return lf.with_columns(casts) if casts else lf


# ---------------------------------------------------------------------------
# Прослушивания
# ---------------------------------------------------------------------------
def eligible_users(min_listens: int = 200) -> np.ndarray:
    """Отсортированные uid пользователей, у которых не меньше min_listens прослушиваний."""
    k = scan("listens").group_by("uid").len().filter(pl.col("len") >= min_listens).select("uid").collect()
    return np.sort(k["uid"].to_numpy())


def load_listens(min_listens: int = 200, max_users: int | None = None, seed: int = 0,
                 uids: np.ndarray | list | None = None) -> pl.DataFrame:
    """
    Прослушивания активных пользователей, отсортированные по (uid, timestamp), + колонки:
      played_sec — проиграно секунд (считаем во float: в исходных типах UInt16 произведение переполняется)
      hour, day  — условный час суток и номер дня
      gap        — пауза до предыдущего события пользователя, с
      ord        — порядковый номер события у пользователя (с 0)
      session    — номер сессии (новая после паузы > SESSION_GAP)
      run        — номер серии подряд идущих прослушиваний одного трека (без пауз дольше SESSION_GAP)

    uids — явный список пользователей (тогда min_listens и max_users не используются): так грузят пачками.
    """
    lf = scan("listens")
    if uids is not None:
        keep = pl.DataFrame({"uid": np.asarray(uids)}).with_columns(pl.col("uid").cast(pl.UInt32))
    else:
        keep = (lf.group_by("uid").len().filter(pl.col("len") >= min_listens).select("uid").collect())
        if max_users and keep.height > max_users:
            # Выборка запоминается в файле: один раз выбранные пользователи больше не меняются между запусками
            # (сортировка перед sample нужна, потому что порядок group_by не определён)
            cache = DATA / f"sample_users_{max_users}_seed{seed}_min{min_listens}.parquet"
            if cache.exists():
                keep = pl.read_parquet(cache).with_columns(pl.col("uid").cast(pl.UInt32))
            else:
                keep = keep.sort("uid").sample(max_users, seed=seed)
                DATA.mkdir(parents=True, exist_ok=True)
                keep.write_parquet(cache)
    lf = lf.join(keep.lazy(), on="uid", how="semi", maintain_order="left")
    return (
        lf.sort(["uid", "timestamp"], maintain_order=True)
        .with_columns(
            (pl.col("track_length_seconds").cast(pl.Float32)
             * pl.col("played_ratio_pct").cast(pl.Float32) / 100).alias("played_sec"),
            ((pl.col("timestamp") % 86400) // 3600).cast(pl.UInt8).alias("hour"),
            (pl.col("timestamp") // 86400).cast(pl.UInt16).alias("day"),
            pl.col("timestamp").diff().over("uid").alias("gap"),
            pl.int_range(pl.len()).over("uid").alias("ord"),
        )
        .with_columns(
            (pl.col("gap").is_null() | (pl.col("gap") > SESSION_GAP))
            .cast(pl.Int32).cum_sum().over("uid").alias("session"),
            # новая серия: сменился трек ИЛИ была пауза дольше SESSION_GAP (повтор через несколько дней — не «зацикливание»)
            ((pl.col("item_id") != pl.col("item_id").shift(1).over("uid")) | (pl.col("gap") > SESSION_GAP))
            .fill_null(True).cast(pl.Int32).cum_sum().over("uid").alias("run"),
        )
        .collect()
    )


def user_matrix(df: pl.DataFrame, bin_col: str, n_bins: int, uids: np.ndarray) -> np.ndarray:
    """Матрица «пользователь × корзина» с числом событий; uids — отсортированные uid."""
    agg = df.group_by(["uid", bin_col]).len()
    idx = np.searchsorted(uids, agg["uid"].to_numpy())
    m = np.zeros((len(uids), n_bins))
    m[idx, agg[bin_col].to_numpy().astype(int)] = agg["len"].to_numpy()
    return m


def robust_z(x: np.ndarray) -> np.ndarray:
    """Отклонение от медианы в единицах MAD; если MAD = 0 — берём IQR/1.349, затем std."""
    x = np.asarray(x, dtype=float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med)) * 1.4826
    if not mad > 0:
        q1, q3 = np.nanpercentile(x, [25, 75])
        mad = (q3 - q1) / 1.349
    if not mad > 0:
        mad = np.nanstd(x)
    if not mad > 0:
        return np.zeros_like(x)
    return (x - med) / mad


# ---------------------------------------------------------------------------
# Эмбеддинги и псевдо-жанры
# ---------------------------------------------------------------------------
def embed_matrix(s: pl.Series) -> np.ndarray:
    """Колонка списков/массивов -> матрица float32 (n × dim) без промежуточных python-списков."""
    return s.explode().to_numpy().astype(np.float32, copy=False).reshape(len(s), -1)


SMALL_EMB = DATA / "embeddings_small.parquet"


def build_small_embeddings(batch_size: int = 50_000) -> Path:
    """
    Один раз превращает огромный embeddings.parquet (все 7,7 млн треков, Float64, два варианта
    вектора, ~14 ГБ) в компактный файл: только треки из listens, только L2-нормированный вектор,
    float32 (~0,5 ГБ). Читает исходный файл небольшими порциями, память почти не растёт.
    """
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    if SMALL_EMB.exists():
        return SMALL_EMB
    keys = (scan("listens").select("item_id").unique().collect()["item_id"].to_numpy())
    keep = pa.array(keys, type=pa.uint32())
    pf = pq.ParquetFile(ensure("embeddings"))
    names = pf.schema_arrow.names
    col = "normalized_embed" if "normalized_embed" in names else "embed"
    print(f"Готовлю {SMALL_EMB.name}: читаю {col} порциями по {batch_size} строк ...")
    tmp = SMALL_EMB.with_suffix(".tmp")
    writer, done, kept = None, 0, 0
    for batch in pf.iter_batches(batch_size=batch_size, columns=["item_id", col]):
        done += batch.num_rows
        b = batch.filter(pc.is_in(batch.column(0).cast(pa.uint32()), value_set=keep))
        if b.num_rows:
            x = b.column(1).flatten().to_numpy(zero_copy_only=False).astype(np.float32)
            x = x.reshape(b.num_rows, -1)
            x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
            tbl = pa.table({
                "item_id": b.column(0).cast(pa.uint32()),
                "e": pa.FixedSizeListArray.from_arrays(pa.array(x.ravel()), x.shape[1]),
            })
            writer = writer or pq.ParquetWriter(tmp, tbl.schema)
            writer.write_table(tbl)
            kept += b.num_rows
        if (done // batch_size) % 20 == 0:
            print(f"  прочитано {done:,}, оставлено {kept:,}", flush=True)
    if writer is None:
        raise SystemExit("Ни одного трека из listens не найдено в эмбеддингах")
    writer.close()
    tmp.rename(SMALL_EMB)
    print(f"Готово: {SMALL_EMB} ({SMALL_EMB.stat().st_size / 1e6:.0f} МБ), треков {kept:,}")
    return SMALL_EMB


def load_embeddings(item_ids: pl.Series | None = None) -> tuple[pl.Series, np.ndarray]:
    """item_id и L2-нормированные эмбеддинги из компактного файла (при необходимости строит его)."""
    lf = pl.scan_parquet(build_small_embeddings())
    if item_ids is not None:
        keys = item_ids.cast(pl.UInt32).unique().to_frame("item_id").lazy()
        lf = lf.join(keys, on="item_id", how="semi")
    df = lf.collect()
    return df["item_id"], embed_matrix(df["e"])


def item_clusters(item_ids: pl.Series | None = None, k: int = 32, seed: int = 0,
                  fit_sample: int = 200_000) -> tuple[pl.DataFrame, np.ndarray]:
    """
    «Псевдо-жанры»: k-means по нормированным эмбеддингам треков. Жанровой разметки в Yambda нет,
    а кластеры эмбеддингов — разумная замена. Результат кэшируется в data/.
    Возвращает (таблица item_id -> cluster, матрица центроидов k × dim, L2-нормированная).
    """
    cache, ccache = DATA / f"item_clusters_k{k}.parquet", DATA / f"cluster_centroids_k{k}.npy"
    if cache.exists() and ccache.exists():
        return pl.read_parquet(cache), np.load(ccache)
    from sklearn.cluster import MiniBatchKMeans
    ids, x = load_embeddings(item_ids)
    rng = np.random.default_rng(seed)
    sample = rng.choice(len(x), size=min(len(x), fit_sample), replace=False)
    km = MiniBatchKMeans(n_clusters=k, random_state=seed, batch_size=4096, n_init=3).fit(x[sample])
    labels = np.concatenate([km.predict(x[i:i + 200_000]) for i in range(0, len(x), 200_000)])
    cent = km.cluster_centers_.astype(np.float32)
    cent /= np.maximum(np.linalg.norm(cent, axis=1, keepdims=True), 1e-12)
    out = pl.DataFrame({"item_id": ids, "cluster": labels.astype(np.int16)})
    DATA.mkdir(parents=True, exist_ok=True)
    out.write_parquet(cache)
    np.save(ccache, cent)
    return out, cent
