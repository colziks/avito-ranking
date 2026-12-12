"""Поправка на смену модели, которая считает pctr."""
import sys

import polars as pl

# Время смены в днях от начала train. Весь тест идёт уже после неё.
SWITCH_TIME = 3.447
AVERAGED_BY = ["qn", "category", "i", "tn", "u"]
DRIFT_TO_NEXT_SHOW = ["dn", "dnc", "dnz", "dn_r", "dnc_dmax"]
DRIFT_FROM_PREVIOUS_SHOW = ["dp", "dpc"]


def hide(names, condition):
    return [
        pl.when(condition.fill_null(False)).then(None).otherwise(pl.col(name)).alias(name)
        for name in names
    ]


def main():
    source, output = sys.argv[1:]
    is_new = pl.col("new_pctr") == 1
    time = pl.col("t")
    rows = pl.read_parquet(source).with_columns(
        (time > SWITCH_TIME).cast(pl.Float32).alias("new_pctr")
    )

    # Средний pctr считается отдельно до и после смены.
    pctr = pl.col("lpctr")
    averages = [
        (pctr - pctr.mean().over(key, "w", "new_pctr")).cast(pl.Float32).alias(f"lpctr_{key}")
        for key in AVERAGED_BY
    ]

    # Разность pctr двух разных моделей ничего не говорит о покупателе.
    def next_is_new(gap):
        return ~is_new & (time + pl.col(gap) > SWITCH_TIME)

    def previous_is_old(gap):
        return is_new & (time - pl.col(gap) <= SWITCH_TIME)

    last_is_new = is_new.any().over("u", "i")
    first_is_old = (~is_new).any().over("u", "i")
    rows = rows.with_columns(
        *averages,
        *hide(DRIFT_TO_NEXT_SHOW, next_is_new("ui_dt_next")),
        *hide(DRIFT_FROM_PREVIOUS_SHOW, previous_is_old("ui_dt_prev")),
        *hide(["i_dn"], next_is_new("i_dt_next")),
        *hide(["i_dp"], previous_is_old("i_dt_prev")),
        *hide(["dlast"], ~is_new & last_is_new),
        *hide(["dfirst"], is_new & first_is_old),
    )
    rows.write_parquet(output)


if __name__ == "__main__":
    main()
