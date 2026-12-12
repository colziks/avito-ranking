"""Смесь моделей: сумма нормированных внутри поиска прогнозов с весами."""
import base64
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import polars as pl

from metric import per_search
from utils import dense_index, zscore


def blend(predictions, weights, search):
    return sum(
        weight * zscore(prediction, search) for prediction, weight in zip(predictions, weights)
    )


def check_quality(predictions, weights):
    train = pl.read_parquet("train.parquet", columns=["target", "search_id", "pctr"])
    search = train.select(dense_index("search_id"))["search_id"].to_numpy()
    target = train["target"].to_numpy()
    known = np.all([~np.isnan(prediction) for prediction in predictions], axis=0)
    score = blend([prediction[known] for prediction in predictions], weights, search[known])
    quality = per_search(search[known], target[known], score)[1].mean()
    baseline = per_search(search[known], target[known], train["pctr"].to_numpy()[known])[1].mean()
    print(f"NDCG@10 на кросс-валидации: {quality:.5f}, исходный pctr: {baseline:.5f}")


def write_scores(test, score, path):
    sample = pl.read_csv("../data/sample_submission.csv", columns=["search_id", "item_id"])
    scored = test.select("search_id", "item_id", pl.Series("score", score))
    submission = sample.join(
        scored, on=["search_id", "item_id"], how="left", maintain_order="left"
    )
    assert submission.height == test.height
    assert submission["score"].null_count() == 0
    submission.write_csv(path)


def pack(scores_path, packed_path):
    packed_path.unlink(missing_ok=True)
    command = [sys.executable, "../data/pack_submission.py", scores_path]
    command += ["--candidates", "../data/test.csv.gz", "--output", packed_path]
    subprocess.run(command, check=True)


def check_packed(path, search):
    header, test_id, body = path.read_text().split("\n")[:3]
    sample = Path("../data/packed_sample_submission.csv").read_text().split("\n")
    assert [header, test_id] == sample[:2]
    positions = np.frombuffer(zlib.decompress(base64.b64decode(body)), np.uint8)
    assert len(positions) == np.minimum(np.bincount(search), 10).sum()


def main():
    name = sys.argv[1]
    parts = [argument.rsplit(":", 1) for argument in sys.argv[2:]]
    weights = [float(weight) for _, weight in parts]
    check_quality([np.load(path).astype(float) for path, _ in parts], weights)

    test = pl.read_parquet("test.parquet", columns=["search_id", "item_id"])
    search = test.select(dense_index("search_id"))["search_id"].to_numpy()
    predictions = [
        np.load(path.replace(".npy", "_test.npy")).astype(float) for path, _ in parts
    ]
    assert all(len(values) == test.height for values in predictions)
    assert all(np.isfinite(values).all() for values in predictions)

    output = Path("../subs")
    output.mkdir(exist_ok=True)
    scores_path = output / f"{name}.csv"
    packed_path = output / f"{name}-top10.txt"
    write_scores(test, blend(predictions, weights, search), scores_path)
    pack(scores_path, packed_path)
    check_packed(packed_path, search)
    print("готово:", packed_path)


if __name__ == "__main__":
    main()
