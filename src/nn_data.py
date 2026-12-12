"""Признаки для нейросети: квантильная нормировка и сборка батчей из выдач."""
import numpy as np
import polars as pl
import torch

N_QUANTILES = 257
SAMPLE_ROWS = 200_000
COLUMNS_PER_READ = 20
MIN_MISSING_SHARE = 0.02
SAME_FLAG_SHARE = 0.999


class FeatureLoader:
    """Переводит признаки в диапазон [-1, 1] по квантилям первого загруженного варианта."""

    def __init__(self, columns, rows):
        self.columns = columns
        self.rows = rows
        self.sample = np.random.default_rng(0).choice(rows, SAMPLE_ROWS, replace=False)
        self.quantiles = {}
        self.often_missing = set()
        self.flag_columns = None

    def load(self, world):
        table = pl.scan_parquet(f"feat_{world}.parquet")
        matrix = np.zeros((len(self.rows), len(self.columns)), np.float32)
        flags = {}
        for start in range(0, len(self.columns), COLUMNS_PER_READ):
            names = self.columns[start : start + COLUMNS_PER_READ]
            block = table.select(pl.col(names).cast(pl.Float32)).collect()
            for offset, name in enumerate(names):
                values = block[name].to_numpy()
                if name not in self.quantiles:
                    self.fit(name, values[self.sample])
                values = values[self.rows]
                matrix[:, start + offset] = self.scale(name, values)
                if name in self.often_missing:
                    flags[name] = ~np.isfinite(values)
        if self.flag_columns is None:
            self.flag_columns = select_distinct_flags(flags)
        missing = np.stack([flags[name] for name in self.flag_columns], axis=1)
        # Все данные лежат в видеопамяти: копирование батчей занимало больше времени, чем обучение.
        return torch.from_numpy(np.c_[matrix, missing].astype(np.float32)).to("cuda", torch.float16)

    def fit(self, name, sample):
        known = np.isfinite(sample)
        points = np.array([0.0, 1.0])
        if known.any():
            levels = np.linspace(0, 1, N_QUANTILES)
            points = np.unique(np.quantile(sample[known], levels))
        self.quantiles[name] = points
        if (~known).mean() > MIN_MISSING_SHARE:
            self.often_missing.add(name)

    def scale(self, name, values):
        points = self.quantiles[name]
        if len(points) == 1:
            return np.zeros(len(values))
        scaled = np.interp(values, points, np.linspace(-1, 1, len(points)))
        scaled[~np.isfinite(values)] = 0
        return scaled


def select_distinct_flags(flags):
    """Многие признаки пропущены одновременно, поэтому одинаковые флаги не повторяются."""
    selected = []
    for name, flag in flags.items():
        if all((flag == flags[other]).mean() <= SAME_FLAG_SHARE for other in selected):
            selected.append(name)
    return selected


class SearchBatches:
    """Собирает батч: строки выдач, дополненные до одинаковой длины."""

    def __init__(self, variants, category, target, search, used_rows, max_train_items, rng):
        self.variants = variants
        self.category = torch.from_numpy(category.astype(np.int64)).cuda()
        self.target = target
        self.max_train_items = max_train_items
        self.rng = rng
        self.matrix_row = np.full(len(search), -1, np.int64)
        self.matrix_row[used_rows] = np.arange(len(used_rows))
        self.order = np.argsort(search, kind="stable")
        self.borders = np.searchsorted(search[self.order], np.arange(search.max() + 2))

    def sizes(self, searches):
        return self.borders[searches + 1] - self.borders[searches]

    def rows_of(self, search):
        return self.order[self.borders[search] : self.borders[search + 1]]

    def sample_rows(self, search):
        """Длинная выдача при обучении сокращается, объявления с действиями остаются."""
        rows = self.rows_of(search)
        if len(rows) <= self.max_train_items:
            return rows
        positive = rows[self.target[rows] > 0][:15]
        negative = self.rng.permutation(rows[self.target[rows] == 0])
        return np.r_[positive, negative[: self.max_train_items - len(positive)]]

    def build(self, searches, is_training):
        choose_rows = self.sample_rows if is_training else self.rows_of
        lists = [choose_rows(search) for search in searches]
        rows = np.full((len(lists), max(map(len, lists))), -1)
        for position, items in enumerate(lists):
            rows[position, : len(items)] = items
        real = rows >= 0
        flat = rows[real]

        variant = self.variants[0]
        if is_training:
            variant = self.variants[self.rng.integers(len(self.variants))]
        mask = torch.from_numpy(real).cuda()
        features = torch.zeros(*rows.shape, variant.shape[1], device="cuda")
        features[mask] = variant[torch.from_numpy(self.matrix_row[flat]).cuda()].float()
        category = torch.zeros(rows.shape, dtype=torch.long, device="cuda")
        category[mask] = self.category[torch.from_numpy(flat).cuda()]
        return rows, features, category, mask

    def targets(self, rows):
        values = np.where(rows >= 0, self.target[np.maximum(rows, 0)], 0)
        return torch.from_numpy(values.astype(np.float32)).cuda()
