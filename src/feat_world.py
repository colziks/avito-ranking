"""Признаки сессий, повторных показов и счётчики."""
import pickle
import sys

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix

from utils import count_train_rows, history_columns, make_logger, row_norms, rowdot, sum_titles

N_TRAIN_WORLDS = 3
TEST_WORLD = 3
MAX_NEIGHBOURS = 8
SESSION_COLUMNS = ["dt_next", "dt_prev", "u_pos", "u_n", "u_nq", "same_before", "same_after"]
SESSION_COLUMNS += ["dt_next_any", "dt_prev_any", "next_same"]
RELATIVE_COLUMNS = ["lpctr", "lp", "la", "cos_w", "cos_c", "ov_idf", "ov_rare", "fz_set", "fz_sort"]
RELATIVE_COLUMNS += ["jw", "t_len", "t_centr", "s_nextq_w", "s_prevq_w", "s_nextq_c", "s_prof_w"]
RELATIVE_COLUMNS += ["s_fut_add", "s_past_add", "s_nexts_tit", "i_n", "i_nu", "t_ni"]
GAP_TO_BEST_COLUMNS = ["lpctr", "cos_w", "cos_c", "fz_set", "ov_idf", "s_nextq_w", "dnc"]
GAP_TO_BEST_COLUMNS += ["s_fut_add"]
MEAN_COLUMNS = ["lpctr", "lp", "la", "cos_w", "ov_idf"]
SPREAD_COLUMNS = ["lpctr", "lp", "cos_w"]


def split_into_worlds(search, seed):
    # Поисков в train втрое больше, чем в тесте, поэтому счётчики в нём были бы завышены.
    # Случайное деление train на три части («миры») выравнивает плотность с тестом.
    world = np.random.default_rng(seed).integers(0, N_TRAIN_WORLDS, search.max() + 1)
    world[search[count_train_rows() :]] = TEST_WORLD
    return world


class SessionScan:
    """Для каждого поиска собирает положение в сессии и соседние запросы того же покупателя."""

    def __init__(self, session, time, query, text):
        n_searches = len(session)
        self.time = time
        self.query = query
        self.query_key = text["query_key"]
        self.query_stems = text["query_stems"]
        self.columns = {
            name: np.full(n_searches, np.nan, np.float32) for name in SESSION_COLUMNS
        }
        self.next_search = np.full(n_searches, -1)
        self.previous_search = np.full(n_searches, -1)
        self.next_query = np.full(n_searches, -1)
        self.previous_query = np.full(n_searches, -1)
        self.future_words = [set()] * n_searches
        self.past_words = [set()] * n_searches

        order = np.lexsort((np.arange(n_searches), time, session))
        borders = np.r_[0, np.flatnonzero(np.diff(session[order])) + 1, n_searches]
        for begin, end in zip(borders[:-1], borders[1:]):
            self.scan(order[begin:end])

    def scan(self, members):
        columns = self.columns
        time = self.time[members]
        query = self.query[members]
        key = self.query_key[query]
        words = [frozenset(self.query_stems[index]) for index in query]
        columns["u_n"][members] = len(members)
        columns["u_nq"][members] = len(set(key))

        for position, search in enumerate(members):
            same = key == key[position]
            columns["u_pos"][search] = position
            columns["same_before"][search] = same[:position].sum()
            columns["same_after"][search] = same[position + 1 :].sum()
            if position + 1 < len(members):
                self.next_search[search] = members[position + 1]
                columns["dt_next_any"][search] = time[position + 1] - time[position]
                columns["next_same"][search] = same[position + 1]
            if position > 0:
                self.previous_search[search] = members[position - 1]
                columns["dt_prev_any"][search] = time[position] - time[position - 1]

            other = np.flatnonzero(~same)
            later = other[other > position][:MAX_NEIGHBOURS]
            earlier = other[other < position][-MAX_NEIGHBOURS:]
            if len(later):
                self.next_query[search] = query[later[0]]
                columns["dt_next"][search] = time[later[0]] - time[position]
                self.future_words[search] = self.new_words(words, later, position)
            if len(earlier):
                self.previous_query[search] = query[earlier[-1]]
                columns["dt_prev"][search] = time[position] - time[earlier[-1]]
                self.past_words[search] = self.new_words(words, earlier, position)

    @staticmethod
    def new_words(words, neighbours, position):
        return set().union(*(words[index] for index in neighbours)) - words[position]


def match_new_words(search, title, new_words, text):
    """Есть ли в заголовке слова, которые покупатель добавил в соседних запросах."""
    weight = np.full(len(search), np.nan, np.float32)
    share = np.full(len(search), np.nan, np.float32)
    has_words = np.array([len(words) > 0 for words in new_words])
    for row in np.flatnonzero(has_words[search]):
        wanted = new_words[search[row]]
        # Сортировка фиксирует порядок сложения, поэтому сумма одинакова при каждом запуске.
        found = [word for word in sorted(set(text["title_stems"][title[row]])) if word in wanted]
        weight[row] = sum(text["idf"].get(word, text["max_idf"]) for word in found)
        share[row] = len(found) / len(wanted)
    return weight, share


def similarity_where_known(left, right, left_rows, right_rows):
    result = np.full(len(left_rows), np.nan, np.float32)
    known = left_rows >= 0
    result[known] = rowdot(left, right, left_rows[known], right_rows[known])
    return result


def buyer_profile_similarity(session, query, search, title, text):
    """Сходство заголовка с суммой всех запросов сессии."""
    pairs = np.unique(np.c_[session, query], axis=0)
    asked = csr_matrix(
        (np.ones(len(pairs), np.float32), (pairs[:, 0], pairs[:, 1])),
        shape=(session.max() + 1, text["query_words"].shape[0]),
    )
    profile = (asked @ text["query_words"]).tocsr()
    session_of_row = session[search]
    similarity = rowdot(profile, text["title_words"], session_of_row, title)
    return similarity / row_norms(profile)[session_of_row]


def neighbour_list_similarity(search, title, neighbours, title_words):
    """Насколько заголовок ближе к соседней выдаче сессии, чем к своей."""
    total = sum_titles(search, title, title_words)
    norms = row_norms(total)
    own = rowdot(total, title_words, search, title) / norms[search]
    features = {}
    for name, neighbour in neighbours.items():
        other = neighbour[search]
        known = other >= 0
        values = np.full(len(search), np.nan, np.float32)
        similarity = rowdot(total, title_words, other[known], title[known])
        values[known] = similarity / norms[other[known]] - own[known]
        features[name] = values
    return features


def session_features(rows, world, log):
    with open("tfidf.pkl", "rb") as source:
        text = pickle.load(source)
    search = rows["s"].to_numpy()
    title = rows["ti"].to_numpy()
    first_row = np.unique(search, return_index=True)[1]
    buyer = rows["uid"].to_numpy()[first_row]
    time = rows["t"].to_numpy()[first_row]
    query = rows["qi"].to_numpy()[first_row]
    session = np.unique(buyer * (N_TRAIN_WORLDS + 1) + world, return_inverse=True)[1]

    scan = SessionScan(session, time, query, text)
    features = {f"s_{name}": values[search] for name, values in scan.columns.items()}
    log("сессии")
    for name, new_words in (("fut", scan.future_words), ("past", scan.past_words)):
        weight, share = match_new_words(search, title, new_words, text)
        features[f"s_{name}_add"] = weight
        features[f"s_{name}_share"] = share
    log("новые слова соседних запросов")

    for name, neighbour in (("nextq", scan.next_query), ("prevq", scan.previous_query)):
        for suffix, kind in (("w", "words"), ("c", "chars")):
            features[f"s_{name}_{suffix}"] = similarity_where_known(
                text[f"query_{kind}"], text[f"title_{kind}"], neighbour[search], title
            )
    features["s_prof_w"] = buyer_profile_similarity(session, query, search, title, text)
    neighbours = {"s_nexts_tit": scan.next_search, "s_prevs_tit": scan.previous_search}
    features |= neighbour_list_similarity(search, title, neighbours, text["title_words"])
    log("сходство с соседними запросами и выдачами")
    return features, session


def add_base_columns(rows, features, world, session):
    search = rows["s"].to_numpy()
    probability = pl.col("pctr").clip(1e-4, 0.999)
    return rows.with_columns(
        *pl.DataFrame(features).get_columns(),
        pl.Series("w", world[search]),
        pl.Series("u", session[search]),
        (probability / (1 - probability)).log().alias("lpctr"),
        pl.col("price").cast(pl.Float64).log1p().alias("lp"),
        pl.col("item_age_days").log1p().alias("la"),
    )


def since_previous(column):
    return pl.col(column) - pl.col(column).shift(1)


def until_next(column):
    return pl.col(column).shift(-1) - pl.col(column)


def add_repeat_shows(rows):
    """Повторные показы объявления тому же покупателю."""
    # pctr пересчитывается между показами, поэтому его сдвиг отражает действия покупателя.
    shown = ["u", "i"]
    rows = rows.sort("u", "i", "t", "s").with_columns(
        pl.int_range(pl.len()).over(shown).alias("ui_before"),
        pl.len().over(shown).alias("ui_n"),
        since_previous("t").over(shown).alias("ui_dt_prev"),
        until_next("t").over(shown).alias("ui_dt_next"),
        pl.col("qn").n_unique().over(shown).alias("ui_nq"),
        until_next("lpctr").over(shown).alias("dn"),
        since_previous("lpctr").over(shown).alias("dp"),
        (pl.col("lpctr").last() - pl.col("lpctr")).over(shown).alias("dlast"),
        (pl.col("lpctr") - pl.col("lpctr").first()).over(shown).alias("dfirst"),
        pl.col("s").shift(-1).over(shown).alias("next_s"),
        pl.col("s").shift(1).over(shown).alias("previous_s"),
        (pl.col("qn").shift(-1) == pl.col("qn")).over(shown).alias("dn_sameq"),
    )
    # Общий сдвиг пары выдач вычитается: важно, чей pctr изменился сильнее остальных.
    next_pair = ["s", "next_s"]
    previous_pair = ["s", "previous_s"]
    is_repeated = pl.col("ui_n") > 1
    next_drift = pl.col("dn")
    previous_drift = pl.col("dp")
    return rows.with_columns(
        pl.when(is_repeated).then(pl.col("dlast")).alias("dlast"),
        pl.when(is_repeated).then(pl.col("dfirst")).alias("dfirst"),
        (next_drift - next_drift.median().over(next_pair)).alias("dnc"),
        next_drift.count().over(next_pair).alias("dn_k"),
        (next_drift / (next_drift.std().over(next_pair) + 0.01)).alias("dnz"),
        next_drift.rank("average", descending=True).over(next_pair).alias("dn_r"),
        (previous_drift - previous_drift.median().over(previous_pair)).alias("dpc"),
    ).drop("next_s", "previous_s")


def add_item_shows(rows):
    """Показы объявления всем покупателям того же мира."""
    shown = ["i", "w"]
    return (
        rows.sort("i", "w", "t")
        .with_columns(
            since_previous("t").over(shown).alias("i_dt_prev"),
            until_next("t").over(shown).alias("i_dt_next"),
            until_next("lpctr").over(shown).alias("i_dn"),
            since_previous("lpctr").over(shown).alias("i_dp"),
        )
        .sort("r")
    )


def add_counts(rows):
    return rows.with_columns(
        (pl.col("ui_n") - 1 - pl.col("ui_before")).alias("ui_after"),
        pl.len().over("i", "w").alias("i_n"),
        pl.len().over("i", "w", "day").alias("i_nd"),
        pl.col("u").n_unique().over("i", "w").alias("i_nu"),
        pl.col("qn").n_unique().over("i", "w").alias("i_nq"),
        pl.len().over("tn", "w").alias("t_n"),
        pl.col("i").n_unique().over("tn", "w").alias("t_ni"),
        pl.len().over("tn", "s").alias("t_ns"),
        pl.col("s").n_unique().over("qn", "w").alias("q_ns"),
        pl.col("u").n_unique().over("qn", "w").alias("q_nu"),
        pl.len().over("i", "qn", "w").alias("iq_n"),
        ((pl.col("t") % 1) * 24).alias("hour"),
        pl.len().over("s").alias("n"),
        pl.col("price").le(1).cast(pl.Int8).alias("p_zero"),
        (pl.col("price") % 100 == 0).cast(pl.Int8).alias("p_round"),
    )


def add_group_deviations(rows):
    price = pl.col("lp")
    pctr = pl.col("lpctr")
    return rows.with_columns(
        (pl.col("iq_n") / pl.col("q_ns")).alias("iq_share"),
        *[
            (price - price.median().over(key, "w")).alias(f"lp_{key}")
            for key in ("qn", "category", "tn", "u")
        ],
        *[
            (pctr - pctr.mean().over(key, "w")).alias(f"lpctr_{key}")
            for key in ("qn", "category", "i", "tn", "u")
        ],
    )


def list_zscore(name):
    column = pl.col(name)
    spread = column.std().over("s") + 1e-6
    return ((column - column.mean().over("s")) / spread).alias(f"{name}_z")


def list_rank(name):
    rank = pl.col(name).rank("average", descending=True).over("s")
    return ((rank - 1) / pl.col("n")).alias(f"{name}_r")


def add_list_comparisons(rows):
    """Сравнение объявления с остальными в той же выдаче."""
    rows = rows.with_columns(pl.col(RELATIVE_COLUMNS).cast(pl.Float32))
    rows = rows.with_columns(
        *[list_zscore(name) for name in RELATIVE_COLUMNS],
        *[list_rank(name) for name in RELATIVE_COLUMNS],
        *[
            (pl.col(name).max().over("s") - pl.col(name)).alias(f"{name}_dmax")
            for name in GAP_TO_BEST_COLUMNS
        ],
        *[pl.col(name).mean().over("s").alias(f"{name}_gm") for name in MEAN_COLUMNS],
        *[pl.col(name).std().over("s").alias(f"{name}_gs") for name in SPREAD_COLUMNS],
    )
    return rows.with_columns(
        pl.col("lpctr").rank("ordinal", descending=True).over("s").alias("lpctr_rk"),
        *history_columns(),
        (pl.col("ui_after") > 0).mean().over("s").alias("ui_after_gm"),
    )


def shrink_floats(rows):
    # Время поиска остаётся в Float64: точности Float32 не хватает на секунды.
    wide = [name for name, kind in rows.schema.items() if kind == pl.Float64 and name != "t"]
    return rows.with_columns(pl.col(wide).cast(pl.Float32))


def main():
    seed, source, output = sys.argv[1:]
    log = make_logger()
    rows = pl.read_parquet(source)
    world = split_into_worlds(rows["s"].to_numpy(), int(seed))
    features, session = session_features(rows, world, log)
    rows = add_base_columns(rows, features, world, session)
    del features
    rows = add_repeat_shows(rows)
    rows = add_item_shows(rows)
    rows = add_counts(rows)
    log("повторные показы и счётчики")
    rows = add_group_deviations(rows)
    rows = add_list_comparisons(rows)
    rows = shrink_floats(rows.drop("qi", "ti", "uid"))
    rows.write_parquet(output)
    log("готово", rows.shape)


if __name__ == "__main__":
    main()
