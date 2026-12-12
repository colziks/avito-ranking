"""Обучение нейросети: проверка по дням и прогноз на тест."""
import argparse
import time

import numpy as np
import polars as pl
import torch
from torch.nn.utils import clip_grad_norm_

from metric import per_search
from nn_data import FeatureLoader, SearchBatches
from nn_model import AveragedWeights, ListRanker, softmax_loss, split_weights

SERVICE_COLUMNS = ["w", "r", "s", "i", "u", "t", "day", "unc", "qn", "tn"]
SERVICE_COLUMNS += ["location_id", "category"]
BATCH_SEARCHES = 64
PREDICT_SEARCHES = 256
MAX_TRAIN_ITEMS = 40
EPOCHS = 5
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.05
MUON_LEARNING_RATE = 3e-3
MUON_WEIGHT_DECAY = 0.02
AVERAGE_DECAY = 0.998
WARMUP_SHARE = 0.06
LOG_EVERY = 400


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--world", required=True, help="вариант признаков для прогноза")
    parser.add_argument("--aug", default="", help="второй вариант признаков для обучения")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--folds", default="01234")
    parser.add_argument("--test", action="store_true", help="сохранить прогноз на тест")
    return parser.parse_args()


def load_batches(args, target, rng):
    """Батчи, номер поиска каждой строки, день поиска и признак поиска с действиями."""
    path = f"feat_{args.world}.parquet"
    service = pl.read_parquet(path, columns=["s", "day", "category"])
    search = service["s"].to_numpy()
    category = np.unique(service["category"].to_numpy(), return_inverse=True)[1]
    n_train = len(target)
    n_searches = search.max() + 1
    day = np.zeros(n_searches, int)
    day[search] = service["day"].to_numpy()

    has_action = np.bincount(search[:n_train], target > 0, n_searches) > 0
    is_used = has_action[search]
    if args.test:
        is_used[n_train:] = True
    used_rows = np.flatnonzero(is_used)

    columns = [name for name in pl.read_parquet_schema(path) if name not in SERVICE_COLUMNS]
    loader = FeatureLoader(columns, used_rows)
    worlds = [args.world] + ([args.aug] if args.aug else [])
    variants = [loader.load(world) for world in worlds]
    batches = SearchBatches(variants, category, target, search, used_rows, MAX_TRAIN_ITEMS, rng)
    return batches, search, day, has_action


def predict(model, batches, searches):
    model.eval()
    score = np.full(len(batches.order), np.nan, np.float32)
    searches = searches[np.argsort(batches.sizes(searches))]
    with torch.no_grad(), torch.autocast("cuda", torch.float16):
        for start in range(0, len(searches), PREDICT_SEARCHES):
            part = searches[start : start + PREDICT_SEARCHES]
            rows, features, category, mask = batches.build(part, is_training=False)
            output = model(features, category, mask)
            score[rows[rows >= 0]] = output[mask].cpu().numpy()
    return score


def iterate_batches(searches, n_steps, rng):
    step = 0
    while step < n_steps:
        shuffled = rng.permutation(searches)
        for start in range(0, len(shuffled) - BATCH_SEARCHES + 1, BATCH_SEARCHES):
            if step >= n_steps:
                return
            yield shuffled[start : start + BATCH_SEARCHES]
            step += 1


def make_schedule(optimizer, n_steps):
    def factor(step):
        warmup = min(1, (step + 1) / (WARMUP_SHARE * n_steps))
        return warmup * max(0.02, 1 - step / n_steps)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def train_model(batches, searches, rng):
    model = ListRanker(
        n_features=batches.variants[0].shape[1],
        n_categories=int(batches.category.max()) + 1,
    ).cuda()
    hidden, other = split_weights(model)
    optimizers = [
        torch.optim.AdamW(other, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY),
        torch.optim.Muon(hidden, lr=MUON_LEARNING_RATE, weight_decay=MUON_WEIGHT_DECAY),
    ]
    n_steps = EPOCHS * (len(searches) // BATCH_SEARCHES)
    schedules = [make_schedule(optimizer, n_steps) for optimizer in optimizers]
    scaler = torch.amp.GradScaler("cuda")
    average = AveragedWeights(model, AVERAGE_DECAY)

    model.train()
    running_loss = 0.0
    for step, part in enumerate(iterate_batches(searches, n_steps, rng), start=1):
        rows, features, category, mask = batches.build(part, is_training=True)
        with torch.autocast("cuda", torch.float16):
            score = model(features, category, mask)
        loss = softmax_loss(score, batches.targets(rows), mask)
        scaler.scale(loss).backward()
        for optimizer in optimizers:
            scaler.unscale_(optimizer)
        clip_grad_norm_(model.parameters(), 1.0)
        for optimizer in optimizers:
            scaler.step(optimizer)
        scaler.update()
        for optimizer, schedule in zip(optimizers, schedules):
            optimizer.zero_grad(set_to_none=True)
            schedule.step()
        average.update(model)
        running_loss += loss.item()
        if step % LOG_EVERY == 0:
            print(f"  шаг {step}/{n_steps}, потери {running_loss / LOG_EVERY:.4f}", flush=True)
            running_loss = 0.0
    average.copy_to(model)
    return model


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    target = pl.read_parquet("train.parquet", columns=["target"])["target"].to_numpy()
    n_train = len(target)
    batches, search, day, has_action = load_batches(args, target, rng)
    test_searches = np.unique(search[n_train:])
    print(args.tag, tuple(batches.variants[0].shape), flush=True)

    folds = [int(fold) for fold in args.folds]
    oof = np.full(n_train, np.nan, np.float32)
    test_score = np.zeros(len(search) - n_train)
    fold_scores = []
    for fold in folds:
        start = time.time()
        train_searches = np.flatnonzero(has_action & (day != fold))
        valid_searches = np.flatnonzero(has_action & (day == fold))
        model = train_model(batches, train_searches, rng)
        score = predict(model, batches, valid_searches)[:n_train]
        valid = np.flatnonzero(~np.isnan(score))
        oof[valid] = score[valid]
        fold_scores.append(per_search(search[valid], target[valid], score[valid])[1].mean())
        print(
            f"день {fold}: NDCG@10 {fold_scores[-1]:.5f}, {time.time() - start:.0f} с",
            flush=True,
        )
        if args.test:
            test_score += predict(model, batches, test_searches)[n_train:] / len(folds)
        del model
        torch.cuda.empty_cache()

    print(f"{args.tag}: среднее по дням {np.mean(fold_scores):.5f}")
    np.save(f"{args.tag}.npy", oof)
    if args.test:
        np.save(f"{args.tag}_test.npy", test_score.astype(np.float32))


if __name__ == "__main__":
    main()
