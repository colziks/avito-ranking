"""NDCG@10 по правилам задачи: линейный выигрыш, при равных оценках выше меньший item_id."""
import numpy as np

CUTOFF = 10
DISCOUNT = 1 / np.log2(np.arange(2, CUTOFF + 2))


def dcg(search, target, score):
    # Строки уже отсортированы по item_id, поэтому номер строки разрешает равенство оценок.
    row = np.arange(len(search))
    order = np.lexsort((row, -score, search))
    ordered = search[order]
    starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
    position = row - np.repeat(starts, np.diff(np.r_[starts, len(search)]))
    top = position < CUTOFF
    gain = target[order][top] * DISCOUNT[position[top]]
    return np.bincount(ordered[top], weights=gain, minlength=search.max() + 1)


def per_search(search, target, score):
    """Номера поисков с действиями и NDCG@10 каждого из них."""
    search = np.asarray(search)
    target = np.asarray(target, float)
    score = np.asarray(score, float)
    ideal = dcg(search, target, target)
    valid = ideal > 0
    return np.flatnonzero(valid), dcg(search, target, score)[valid] / ideal[valid]
