"""Перевод исходных CSV в parquet."""
import polars as pl


def main():
    for name in ("train", "test"):
        table = pl.read_csv(f"../data/{name}.csv.gz", infer_schema_length=200_000)
        table.with_row_index("row").write_parquet(f"{name}.parquet")


if __name__ == "__main__":
    main()
