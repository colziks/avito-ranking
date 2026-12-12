"""Базовые признаки: точное время поиска и сходство запроса с заголовком."""
import pickle
import re
from dataclasses import dataclass

import numpy as np
import polars as pl
import Stemmer
from rapidfuzz import distance, fuzz, process
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components
from sklearn.feature_extraction.text import TfidfVectorizer

from utils import dense_index, make_logger, row_norms, rowdot, sum_titles

TOKEN = re.compile(r"[a-z]+|[а-я]+|\d+")
RUSSIAN = Stemmer.Stemmer("russian")
ENGLISH = Stemmer.Stemmer("english")
FUZZY_SCORERS = {
    "fz_set": fuzz.token_set_ratio,
    "fz_part": fuzz.partial_ratio,
    "fz_sort": fuzz.token_sort_ratio,
    "jw": distance.JaroWinkler.normalized_similarity,
}


@dataclass
class Texts:
    raw: np.ndarray  # уникальные строки
    index: np.ndarray  # номер уникальной строки для каждой строки таблицы
    normalized: list
    stems: list


def load_rows():
    train = pl.read_parquet("train.parquet").drop("target", "row")
    test = pl.read_parquet("test.parquet").drop("row")
    return (
        pl.concat([train, test])
        .with_columns(
            pl.col("query").fill_null(""),
            pl.col("title").fill_null(""),
            dense_index("search_id").alias("s"),
            dense_index("item_id").alias("i"),
        )
        .with_row_index("r")
    )


def symmetric_matrix(values, rows, columns, size):
    matrix = csr_matrix((values, (rows, columns)), shape=(size, size))
    return matrix + matrix.T


def walk_graph(links, ages, component, n_searches):
    """Обход графа: время каждой вершины относительно первого поиска её компоненты."""
    n_nodes = links.shape[0]
    first_search = np.full(component.max() + 1, -1)
    backwards = np.arange(n_searches)[::-1]
    first_search[component[backwards]] = backwards

    # Общий корень соединён с каждой компонентой, поэтому хватает одного обхода.
    root = n_nodes
    root_links = symmetric_matrix(
        np.ones(len(first_search)),
        np.full(len(first_search), root),
        first_search,
        n_nodes + 1,
    )
    padded = csr_matrix(
        (links.data, links.indices, np.r_[links.indptr, links.indptr[-1]]),
        shape=root_links.shape,
    )
    order, parents = breadth_first_order(padded + root_links, root, directed=False)
    nodes = order[1:]
    parents = parents[nodes]
    from_root = parents == root
    steps = np.zeros(len(nodes))
    steps[~from_root] = np.asarray(ages[nodes[~from_root], parents[~from_root]]).ravel()

    time = np.zeros(n_nodes + 1)
    for node, parent, step, is_start in zip(nodes, parents, steps, from_root):
        if is_start:
            continue
        time[node] = time[parent] + (step if node < n_searches else -step)
    return time[:n_searches]


def refine_time(time, search, item, age, n_iterations=30):
    """Усреднение по всем объявлениям поиска: возраст округлён, и ошибка растёт вместе с ним."""
    weight = 1 / np.maximum(age, 10) ** 2
    item_weight = np.bincount(item, weight)
    search_weight = np.bincount(search, weight)
    for _ in range(n_iterations):
        published = np.bincount(item, weight * (time[search] - age)) / item_weight
        time = np.bincount(search, weight * (published[item] + age)) / search_weight
    return time


def recover_time(rows):
    """Точное время поиска в днях и неопределённость этого времени."""
    # Возраст объявления равен времени поиска минус время публикации. Одно объявление попадает
    # в разные поиски, поэтому разности возрастов дают разности времени между поисками.
    search = rows["s"].to_numpy()
    item = rows["i"].to_numpy()
    age = rows["item_age_days"].to_numpy()
    n_searches = search.max() + 1
    n_nodes = n_searches + item.max() + 1
    day = np.zeros(n_searches)
    day[search] = rows["day"].to_numpy()

    links = symmetric_matrix(np.ones(len(search)), search, item + n_searches, n_nodes)
    ages = symmetric_matrix(age, search, item + n_searches, n_nodes)
    component = connected_components(links, directed=False)[1]
    time = walk_graph(links, ages, component, n_searches)
    time = refine_time(time, search, item, age)

    # Известный день поиска задаёт границы, в которых можно сдвигать всю компоненту.
    component = component[:n_searches]
    offset = time - day
    lowest = np.full(component.max() + 1, np.inf)
    highest = np.full(component.max() + 1, -np.inf)
    np.minimum.at(lowest, component, offset)
    np.maximum.at(highest, component, offset)
    shift = 0.5 - (lowest + highest) / 2
    uncertainty = 1 - (highest - lowest)
    return time + shift[component], uncertainty[component]


def draft_sessions(rows):
    """Первое приближение сессии: день, место и число просмотров либо текст запроса."""
    searches = (
        rows.group_by("s")
        .agg(
            pl.col("day", "query", "location_id").first(),
            pl.col("user_known", "user_history_present", "user_views_7d").max().fill_null(0),
        )
        .sort("s")
    )
    with_history = pl.format("h{}_{}_{}", "day", "user_views_7d", "location_id")
    without_history = pl.format(
        "q{}_{}_{}_{}",
        "day",
        "user_known",
        "location_id",
        pl.col("query").str.to_lowercase(),
    )
    key = (
        pl.when(pl.col("user_history_present") == 1)
        .then(with_history)
        .otherwise(without_history)
        .alias("key")
    )
    return searches.select(key).select(dense_index("key"))["key"].to_numpy()


def normalize(text):
    return " ".join(TOKEN.findall(text.lower().replace("ё", "е")))


def stem_word(word):
    if word[0].isdigit():
        return word
    if "a" <= word[0] <= "z":
        return ENGLISH.stemWord(word)
    return RUSSIAN.stemWord(word)


def prepare_texts(column):
    raw, index = np.unique(column.to_numpy().astype(str), return_inverse=True)
    normalized = [normalize(text) for text in raw]
    stems = [[stem_word(word) for word in text.split()] for text in normalized]
    return Texts(raw, index, normalized, stems)


def word_tfidf(queries, titles):
    vectorizer = TfidfVectorizer(
        analyzer=lambda words: words, min_df=2, sublinear_tf=True, dtype=np.float32
    )
    title_matrix = vectorizer.fit_transform(titles.stems)
    query_matrix = vectorizer.transform(queries.stems)
    idf = dict(zip(vectorizer.get_feature_names_out(), vectorizer.idf_))
    return query_matrix, title_matrix, idf


def char_tfidf(queries, titles):
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 4),
        min_df=5,
        max_features=400_000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    title_matrix = vectorizer.fit_transform(titles.normalized)
    return vectorizer.transform(queries.normalized), title_matrix


def match_words(words, titles):
    """Какие слова запроса есть в каждом заголовке: точно и по первым четырём буквам."""
    exact = np.zeros((len(titles), len(words)), np.float32)
    prefix = np.zeros((len(titles), len(words)), np.float32)
    for row, title in enumerate(titles):
        title_words = set(title)
        for column, word in enumerate(words):
            if word in title_words:
                exact[row, column] = 1
                prefix[row, column] = 1
            elif len(word) >= 4 and any(other.startswith(word[:4]) for other in title_words):
                prefix[row, column] = 1
    return exact, prefix


def overlap_in_search(words, titles, idf, max_idf):
    exact, prefix = match_words(words, titles)
    weight = np.array([idf.get(word, max_idf) for word in words])
    is_number = np.array([word.isdigit() for word in words])
    is_latin = np.array([word[0].isascii() and not word[0].isdigit() for word in words])
    # Слово, которое есть почти во всех заголовках выдачи, не помогает их различать.
    rarity = -np.log((exact.sum(0, dtype=np.float64) + 0.5) / (len(titles) + 1))
    return {
        "ov": exact.mean(1),
        "ov_idf": exact @ weight / weight.sum(),
        "ov_pref": prefix.mean(1),
        "ov_rare": exact @ rarity,
        "miss_rare": (1 - exact) @ rarity,
        "ov_num": exact[:, is_number].mean(1) if is_number.any() else -1,
        "ov_lat": exact[:, is_latin].mean(1) if is_latin.any() else -1,
        "ov_first": exact[:, 0],
        "ov_last": exact[:, -1],
        "ov_all": exact.all(1),
    }


def overlap_features(search, queries, titles, idf, max_idf):
    names = ["ov", "ov_idf", "ov_pref", "ov_rare", "miss_rare"]
    names += ["ov_num", "ov_lat", "ov_first", "ov_last", "ov_all"]
    features = {name: np.zeros(len(search), np.float32) for name in names}
    borders = np.r_[0, np.flatnonzero(np.diff(search)) + 1, len(search)]
    for begin, end in zip(borders[:-1], borders[1:]):
        words = list(dict.fromkeys(queries.stems[queries.index[begin]]))
        if not words:
            continue
        search_titles = [titles.stems[title] for title in titles.index[begin:end]]
        for name, values in overlap_in_search(words, search_titles, idf, max_idf).items():
            features[name][begin:end] = values
    return features


def fuzzy_features(queries, titles):
    query_rows = [queries.normalized[index] for index in queries.index]
    title_rows = [titles.normalized[index] for index in titles.index]
    return {
        name: process.cpdist(query_rows, title_rows, scorer=scorer, workers=-1, dtype=np.float32)
        for name, scorer in FUZZY_SCORERS.items()
    }


def text_statistic(function, texts):
    return np.array([function(text) for text in texts], np.float32)


def share(flags, text):
    return sum(flags) / max(len(text), 1)


def title_latin_share(words):
    return share((word[0].isascii() and word[0].isalpha() for word in words), words)


def shape_features(queries, titles):
    title_words = text_statistic(len, titles.stems)[titles.index]
    query_words = text_statistic(len, queries.stems)[queries.index]
    digits = text_statistic(lambda words: sum(word.isdigit() for word in words), titles.stems)
    upper = text_statistic(lambda text: share((c.isupper() for c in text), text), titles.raw)
    latin = text_statistic(title_latin_share, titles.stems)
    punctuation = text_statistic(
        lambda text: sum(not c.isalnum() and c != " " for c in text), titles.raw
    )
    return {
        "t_len": text_statistic(len, titles.raw)[titles.index],
        "t_w": title_words,
        "t_num": digits[titles.index],
        "t_up": upper[titles.index],
        "t_lat": latin[titles.index],
        "t_pun": punctuation[titles.index],
        "q_len": text_statistic(len, queries.raw)[queries.index],
        "q_w": query_words,
        "t_extra": title_words - query_words,
    }


def title_centrality(search, title, title_words):
    """Насколько заголовок похож на остальные заголовки выдачи."""
    total = sum_titles(search, title, title_words)
    return rowdot(total, title_words, search, title) / row_norms(total)[search]


def main():
    log = make_logger()
    rows = load_rows()
    search = rows["s"].to_numpy()
    time, uncertainty = recover_time(rows)
    log("время восстановлено, доля точных до часа:", (uncertainty < 1 / 24).mean())
    draft_session = draft_sessions(rows)

    queries = prepare_texts(rows["query"])
    titles = prepare_texts(rows["title"])
    log("уникальных запросов и заголовков:", len(queries.raw), len(titles.raw))

    query_words, title_words, idf = word_tfidf(queries, titles)
    query_chars, title_chars = char_tfidf(queries, titles)
    max_idf = max(idf.values())
    features = {
        "cos_w": rowdot(query_words, title_words, queries.index, titles.index),
        "cos_c": rowdot(query_chars, title_chars, queries.index, titles.index),
    }
    log("tf-idf")
    features |= overlap_features(search, queries, titles, idf, max_idf)
    log("совпадение слов")
    features |= fuzzy_features(queries, titles)
    log("нечёткое сравнение")
    features |= shape_features(queries, titles)
    features["t_centr"] = title_centrality(search, titles.index, title_words)

    query_key = np.unique(queries.normalized, return_inverse=True)[1]
    title_key = np.unique(titles.normalized, return_inverse=True)[1]
    text_data = {
        "query_words": query_words,
        "title_words": title_words,
        "query_chars": query_chars,
        "title_chars": title_chars,
        "query_stems": queries.stems,
        "title_stems": titles.stems,
        "idf": idf,
        "max_idf": max_idf,
        "query_key": query_key,
    }
    with open("tfidf.pkl", "wb") as output:
        pickle.dump(text_data, output, protocol=5)

    rows = rows.with_columns(
        *pl.DataFrame(features).get_columns(),
        pl.Series("uid", draft_session[search]),
        pl.Series("t", time[search]),
        pl.Series("unc", uncertainty[search]),
        pl.Series("qi", queries.index),
        pl.Series("ti", titles.index),
        pl.Series("qn", query_key[queries.index]),
        pl.Series("tn", title_key[titles.index]),
    ).drop("query", "title", "search_id", "item_id")
    rows.write_parquet("static.parquet")
    log("готово", rows.shape)


if __name__ == "__main__":
    main()
