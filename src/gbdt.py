"""Градиентный бустинг: проверка по дням и прогноз на тест."""
import argparse
import time

import lightgbm as lgb
import numpy as np
import polars as pl

from metric import per_search

SERVICE_COLUMNS = ["w", "r", "s", "i", "u", "t", "day", "unc", "qn", "tn", "location_id"]
MAX_ROUNDS = 1500
EARLY_STOPPING = 100
# Значения target 0, 1 и 3 переводятся в подряд идущие классы 0, 1 и 2.
TARGET_TO_CLASS = np.array([0, 1, -1, 2])


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--worlds", required=True, help="варианты признаков через запятую")
    parser.add_argument("--obj", required=True, choices=["binary", "rank_xendcg"])
    parser.add_argument("--lr", type=float, default=0.04)
    parser.add_argument("--leaves", type=int, default=31)
    parser.add_argument("--ff", type=float, default=0.4, help="доля признаков на дерево")
    parser.add_argument("--w3", type=float, default=2.0, help="вес действий с target = 3")
    parser.add_argument("--sw", type=float, default=0, help="степень веса поиска")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--folds", default="01234")
    parser.add_argument("--test", action="store_true", help="сохранить прогноз на тест")
    return parser.parse_args()


def model_params(args):
    params = {
        "objective": args.obj,
        "learning_rate": args.lr,
        "num_leaves": args.leaves,
        "min_data_in_leaf": 200,
        "feature_fraction": args.ff,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 10,
        "max_bin": 255,
        "seed": args.seed,
        "num_threads": 8,
        "verbose": -1,
    }
    if args.obj == "binary":
        return params | {"metric": "auc"}
    return params | {
        "metric": "ndcg",
        "eval_at": [10],
        "label_gain": [0, 1, 3],
        "bagging_by_query": True,
    }


def to_matrix(rows, columns):
    return rows.select(pl.col(columns).cast(pl.Float32)).to_numpy()


def load_data(args):
    target = pl.read_parquet("train.parquet", columns=["target"])["target"].to_numpy()
    n_train = len(target)
    matrices = []
    for world in args.worlds.split(","):
        rows = pl.read_parquet(f"feat_{world}.parquet")
        if not matrices:
            columns = [name for name in rows.columns if name not in SERVICE_COLUMNS]
            test_matrix = to_matrix(rows[n_train:], columns) if args.test else None
            search = np.unique(rows["s"].to_numpy()[:n_train], return_inverse=True)[1]
            day = rows["day"].to_numpy()[:n_train]
            # Поиски без действий не дают сигнала для NDCG.
            used = np.flatnonzero((np.bincount(search, target > 0) > 0)[search])
        matrices.append(to_matrix(rows[:n_train], columns)[used])
    return matrices, test_matrix, target, search, day, used


def search_weights(search, target, power):
    """Поиск с большим числом действий не должен перевешивать остальные."""
    n_actions = np.maximum(np.bincount(search, target > 0), 1)
    weights = n_actions[search] ** (-power)
    return weights / weights.mean()


def group_sizes(search):
    return np.unique(search, return_counts=True)[1]


def make_datasets(args, matrices, target, search, weights, train, valid):
    """Варианты признаков складываются друг под другом, проверка идёт на первом из них."""
    n_copies = len(matrices)
    train_matrix = np.concatenate([matrix[train] for matrix in matrices])
    valid_matrix = matrices[0][valid]
    if args.obj == "binary":
        train_weights = np.where(target[train] == 3, args.w3, 1.0) * weights[train]
        train_set = lgb.Dataset(
            train_matrix,
            np.tile(target[train] > 0, n_copies),
            weight=np.tile(train_weights, n_copies),
        )
        return train_set, lgb.Dataset(valid_matrix, target[valid] > 0, reference=train_set)
    label = TARGET_TO_CLASS[target]
    train_set = lgb.Dataset(
        train_matrix,
        np.tile(label[train], n_copies),
        group=np.tile(group_sizes(search[train]), n_copies),
    )
    valid_set = lgb.Dataset(
        valid_matrix, label[valid], group=group_sizes(search[valid]), reference=train_set
    )
    return train_set, valid_set


def main():
    args = parse_args()
    matrices, test_matrix, full_target, full_search, full_day, used = load_data(args)
    target = full_target[used]
    search = full_search[used]
    day = full_day[used]
    weights = search_weights(search, target, args.sw)
    print(args.tag, matrices[0].shape, flush=True)

    start = time.time()
    folds = [int(fold) for fold in args.folds]
    oof = np.full(len(full_target), np.nan, np.float32)
    test_score = 0
    fold_scores = []
    for fold in folds:
        train = day != fold
        valid = day == fold
        train_set, valid_set = make_datasets(
            args, matrices, target, search, weights, train, valid
        )
        model = lgb.train(
            model_params(args),
            train_set,
            MAX_ROUNDS,
            valid_sets=[valid_set],
            callbacks=[lgb.early_stopping(EARLY_STOPPING, verbose=False)],
        )
        score = model.predict(matrices[0][valid])
        oof[used[valid]] = score
        if args.test:
            test_score += model.predict(test_matrix, raw_score=True) / len(folds)
        fold_scores.append(per_search(search[valid], target[valid], score)[1].mean())
        print(
            f"день {fold}: NDCG@10 {fold_scores[-1]:.5f}, деревьев {model.best_iteration},"
            f" {time.time() - start:.0f} с",
            flush=True,
        )

    print(f"{args.tag}: среднее по дням {np.mean(fold_scores):.5f}")
    np.save(f"{args.tag}.npy", oof)
    if args.test:
        np.save(f"{args.tag}_test.npy", test_score.astype(np.float32))


if __name__ == "__main__":
    main()
