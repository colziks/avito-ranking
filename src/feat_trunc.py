"""Обрезка истории покупателя в train так же, как она обрезана в тесте."""
import sys

import numpy as np
import polars as pl

from utils import count_train_rows, history_columns

FIRST_TEST_DAY = 8
HISTORY_DAYS = 7
HISTORY_HOURS = 24 * HISTORY_DAYS
MAX_HIDDEN_DAYS = 4

# Доли подобраны так, чтобы среднее число просмотров в train было близко к тесту.
ITEM_SURVIVAL = 0.4
LOGCAT_SURVIVAL = 0.85
TOTAL_SURVIVAL = 0.95
MEAN_LOGCAT_GAP_HOURS = 22

HISTORY_COLUMNS = [
    "user_item_views_7d",
    "user_item_hours_since_view",
    "user_views_7d",
    "user_logcat_views_7d",
    "user_logcat_hours_since_view",
    "user_logcat_view_share_7d",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
    "user_history_present",
]


def read_history(rows):
    return {
        name: rows[name].cast(pl.Float64).fill_null(np.nan).to_numpy().copy()
        for name in HISTORY_COLUMNS
    }


def max_by_search(search, values):
    result = np.zeros(search.max() + 1)
    np.maximum.at(result, search, np.nan_to_num(values))
    return result


def truncate_item_views(history, truncated, hidden_hours, visible_share, hour, rng):
    """Просмотры одного объявления идут подряд, поэтому старых среди них мало."""
    views = history["user_item_views_7d"]
    hours = history["user_item_hours_since_view"]
    changed = truncated & (views > 0) & (hours < hidden_hours)
    older_views = np.maximum(np.nan_to_num(views), 1).astype(int) - 1
    remaining = rng.binomial(older_views, ITEM_SURVIVAL * visible_share)[changed]
    new_hours = rng.uniform(hidden_hours[changed], HISTORY_HOURS + hour[changed])
    views[changed] = remaining
    hours[changed] = np.where(remaining > 0, new_hours, np.nan)


def truncate_logcat_views(history, search, truncated, hidden_hours, visible_share, hour, rng):
    views = history["user_logcat_views_7d"]
    hours = history["user_logcat_hours_since_view"]
    # Объявления одной категории в одной выдаче должны получить одинаковую новую историю.
    group_key = np.c_[
        search,
        np.nan_to_num(views, nan=-1),
        np.round(np.nan_to_num(hours, nan=-1), 3),
    ]
    _, first, group = np.unique(group_key, axis=0, return_index=True, return_inverse=True)
    group = group.ravel()

    old_views = np.nan_to_num(views[first]).astype(int)
    changed = (truncated & (views > 0) & (hours < hidden_hours))[first]
    survived = rng.binomial(np.maximum(old_views - 1, 0), LOGCAT_SURVIVAL * visible_share[first])
    new_views = np.where(changed, survived, old_views)

    visible_hours = HISTORY_HOURS + hour[first] - hidden_hours[first]
    gap = np.minimum(rng.exponential(MEAN_LOGCAT_GAP_HOURS, len(first)), visible_hours * 0.95)
    last_view = np.where(new_views > 0, hidden_hours[first] + gap, np.nan)
    new_hours = np.where(changed, last_view, hours[first])

    history["user_logcat_views_7d"] = np.where(np.isnan(views), np.nan, new_views[group])
    history["user_logcat_hours_since_view"] = new_hours[group]


def truncate_total_views(history, search, truncated, visible_share, rng):
    first_row = np.unique(search, return_index=True)[1]
    views = history["user_views_7d"]
    old_views = np.nan_to_num(views[first_row]).astype(int)
    survived = rng.binomial(old_views, TOTAL_SURVIVAL * visible_share[first_row])
    new_views = np.where(truncated[first_row] & (old_views > 0), survived, old_views)
    # Всего просмотров не может быть меньше, чем в одной категории или у одного объявления.
    at_least = np.maximum(
        max_by_search(search, history["user_logcat_views_7d"]),
        max_by_search(search, history["user_item_views_7d"]),
    )
    new_views = np.maximum(new_views, at_least)
    history["user_views_7d"] = np.where(np.isnan(views), np.nan, new_views[search])


def update_dependent_columns(history, truncated):
    views = history["user_views_7d"]
    logcat_views = history["user_logcat_views_7d"]
    disappeared = truncated & (logcat_views == 0)
    for name in (
        "user_logcat_median_view_price_7d",
        "price_vs_user_logcat_median_7d",
        "user_logcat_hours_since_view",
    ):
        history[name][disappeared] = np.nan

    share = np.where(views > 0, logcat_views / np.maximum(views, 1), np.nan)
    history["user_logcat_view_share_7d"] = np.where(
        truncated, share, history["user_logcat_view_share_7d"]
    )
    history["user_history_present"] = np.where(
        truncated, views > 0, history["user_history_present"]
    )


def to_float_series(values):
    return pl.Series(np.asarray(values, np.float32)).fill_nan(None)


def add_history_features(rows):
    """Признаки истории с поправкой на число скрытых дней."""
    hidden_hours = pl.col("hcut")
    visible_days = HISTORY_DAYS - pl.col("hk")
    age_hours = pl.col("item_age_days") * 24
    item_hours = pl.col("user_item_hours_since_view")
    logcat_hours = pl.col("user_logcat_hours_since_view")
    return rows.with_columns(
        *history_columns(),
        (item_hours - hidden_hours).alias("uih_cut"),
        (logcat_hours - hidden_hours).alias("ulh_cut"),
        (pl.col("user_views_7d") / visible_days).alias("uv_day"),
        (pl.col("user_logcat_views_7d") / visible_days).alias("ulv_day"),
        (age_hours - hidden_hours).alias("age_cut"),
        (age_hours - logcat_hours).alias("age_visit"),
    )


def main():
    source, output, seed = sys.argv[1:]
    rng = np.random.default_rng(1000 + int(seed))
    rows = pl.read_parquet(source)
    search = rows["s"].to_numpy()
    session = rows["u"].to_numpy()
    hour = rows["hour"].to_numpy()
    is_train = np.arange(rows.height) < count_train_rows()

    # Просмотры посчитаны до начала теста, поэтому через k дней последние k дней не видны.
    # В train такое k выбирается случайно для каждой сессии.
    hidden_by_session = rng.integers(0, MAX_HIDDEN_DAYS + 1, session.max() + 1)
    test_hidden_days = rows["day"].to_numpy() - FIRST_TEST_DAY
    hidden_days = np.where(is_train, hidden_by_session[session], test_hidden_days)
    hidden_hours = hour + 24 * hidden_days
    visible_share = (HISTORY_DAYS - hidden_days) / HISTORY_DAYS
    truncated = is_train & (hidden_days > 0)

    history = read_history(rows)
    truncate_item_views(history, truncated, hidden_hours, visible_share, hour, rng)
    truncate_logcat_views(history, search, truncated, hidden_hours, visible_share, hour, rng)
    truncate_total_views(history, search, truncated, visible_share, rng)
    update_dependent_columns(history, truncated)

    rows = rows.with_columns(
        *[to_float_series(values).alias(name) for name, values in history.items()],
        to_float_series(hidden_hours).alias("hcut"),
        to_float_series(hidden_days).alias("hk"),
    )
    add_history_features(rows).write_parquet(output)


if __name__ == "__main__":
    main()
