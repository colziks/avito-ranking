"""Общие функции: журнал, нормировка внутри поиска, скалярные произведения по строкам."""
import time

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix

BATCH_ROWS = 400_000


def make_logger():
    start = time.time()

    def log(*message):
        print(f"[{time.time() - start:5.0f}s]", *message, flush=True)

    return log


def count_train_rows():
    return pl.scan_parquet("train.parquet").select(pl.len()).collect().item()


def dense_index(column):
    return (pl.col(column).rank("dense") - 1).cast(pl.Int64)


def zscore(values, groups):
    counts = np.maximum(np.bincount(groups), 1)
    centered = values - (np.bincount(groups, values) / counts)[groups]
    variance = np.bincount(groups, centered**2) / counts
    return centered / (np.sqrt(variance)[groups] + 1e-6)


def rowdot(left, right, left_rows, right_rows):
    result = np.empty(len(left_rows), np.float32)
    for start in range(0, len(left_rows), BATCH_ROWS):
        part = slice(start, start + BATCH_ROWS)
        product = left[left_rows[part]].multiply(right[right_rows[part]])
        result[part] = np.asarray(product.sum(1)).ravel()
    return result


def row_norms(matrix):
    return np.sqrt(np.asarray(matrix.multiply(matrix).sum(1)).ravel()) + 1e-9


def sum_titles(search, title, title_words):
    """Сумма tf-idf векторов заголовков в каждой выдаче."""
    n_rows = len(search)
    members = csr_matrix(
        (np.ones(n_rows, np.float32), (search, np.arange(n_rows))),
        shape=(search.max() + 1, n_rows),
    )
    return (members @ title_words[title]).tocsr()


def history_columns():
    """Сравнение объявлений выдачи по истории просмотров покупателя."""
    logcat_views = pl.col("user_logcat_views_7d")
    return [
        (pl.col("user_item_views_7d") > 0).sum().over("s").alias("uiv_gs"),
        logcat_views.rank("dense", descending=True).over("s").alias("ulc_rk"),
        (logcat_views / logcat_views.max().over("s")).alias("ulc_rel"),
        pl.col("price_vs_user_logcat_median_7d").abs().alias("pu_abs"),
        pl.col("user_item_hours_since_view").rank("ordinal").over("s").alias("uih_rk"),
    ]
