"""Уточнение сессий: поиски одного покупателя объединяются, даже если он сменил место поиска."""
import pickle

import numpy as np
import polars as pl
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

MAX_VIEW_GAP_SECONDS = 40
MAX_SEARCH_GAP_MINUTES = 15
MAX_NEIGHBOURS = 40
MAX_TIME_UNCERTAINTY = 0.05


def describe_searches(rows):
    return (
        rows.group_by("s")
        .agg(
            pl.col("uid", "t", "unc", "day", "location_id", "qi").first(),
            pl.col("user_known").first().fill_null(0),
            pl.col("user_history_present").first().fill_null(0),
        )
        .sort("s")
    )


def link_drafts(searches):
    first_search = searches.group_by("uid").agg(pl.col("s").first().alias("first"))
    linked = searches.select("s", "uid").join(first_search, on="uid").sort("s")
    return linked.select("s", "first").to_numpy()


def link_by_last_view(rows):
    """Момент последнего просмотра почти уникален и выдаёт одного и того же покупателя."""
    buyer = [
        "day",
        "user_views_7d",
        "user_logcat_views_7d",
        "user_logcat_median_view_price_7d",
    ]
    last_view = pl.col("t") - pl.col("user_logcat_hours_since_view") / 24
    gap = (pl.col("last_view") - pl.col("last_view").shift(1)).over(buyer) * 86400
    return (
        rows.with_columns(last_view.alias("last_view"))
        .filter(
            pl.col("last_view").is_not_null()
            & (pl.col("user_logcat_views_7d") > 0)
            & (pl.col("unc") < MAX_TIME_UNCERTAINTY)
        )
        .unique(["s", "user_logcat_views_7d", "user_logcat_median_view_price_7d"])
        .sort(*buyer, "last_view")
        .with_columns(pl.col("s").shift(1).over(buyer).alias("previous"), gap.alias("gap"))
        .filter(pl.col("gap") < MAX_VIEW_GAP_SECONDS)
        .select("s", "previous")
        .to_numpy()
    )


def is_same_buyer(items, other_items, words, other_words):
    common_items = len(items & other_items) / max(1, min(len(items), len(other_items)))
    common_words = len(words & other_words)
    return common_items >= 0.2 or common_words >= max(1, 0.5 * min(len(words), len(other_words)))


def link_without_history(rows, searches, query_stems):
    """Без истории остаются близкое время, то же место и похожие запросы или объявления."""
    no_history = pl.col("user_history_present").fill_null(0) == 0
    shown = rows.filter(no_history).group_by("s").agg("i")
    items = dict(zip(shown["s"].to_list(), map(frozenset, shown["i"].to_list())))

    place = ["day", "location_id", "user_known"]
    candidates = searches.filter(no_history & (pl.col("unc") < MAX_TIME_UNCERTAINTY)).sort(
        *place, "t"
    )
    search = candidates["s"].to_numpy()
    time = candidates["t"].to_numpy()
    place_key = candidates.select(pl.struct(place).rank("dense")).to_series().to_numpy()
    words = [{word for word in query_stems[query] if len(word) > 2} for query in candidates["qi"]]

    links = []
    for left in range(len(search)):
        for right in range(left + 1, min(left + MAX_NEIGHBOURS, len(search))):
            gap_minutes = (time[right] - time[left]) * 1440
            if place_key[right] != place_key[left] or gap_minutes > MAX_SEARCH_GAP_MINUTES:
                break
            left_items = items[search[left]]
            right_items = items[search[right]]
            if is_same_buyer(left_items, right_items, words[left], words[right]):
                links.append((search[left], search[right]))
    return np.array(links, np.int64).reshape(-1, 2)


def main():
    rows = pl.read_parquet("static.parquet")
    with open("tfidf.pkl", "rb") as source:
        query_stems = pickle.load(source)["query_stems"]
    searches = describe_searches(rows)
    links = np.concatenate(
        [
            link_drafts(searches),
            link_by_last_view(rows),
            link_without_history(rows, searches, query_stems),
        ]
    )
    graph = coo_matrix(
        (np.ones(len(links)), (links[:, 0], links[:, 1])),
        shape=(len(searches), len(searches)),
    )
    n_sessions, session = connected_components(graph, directed=False)
    print("сессий до и после объединения:", searches["uid"].n_unique(), n_sessions)
    session_of_row = session.astype(np.int64)[rows["s"].to_numpy()]
    rows.with_columns(pl.Series("uid", session_of_row)).write_parquet("static2.parquet")


if __name__ == "__main__":
    main()
