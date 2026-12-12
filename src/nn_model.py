"""Нейросеть: внимание между объявлениями одной выдачи."""
import math

import torch
from torch import nn

WIDTH = 128
N_LAYERS = 2
N_HEADS = 4
CATEGORY_WIDTH = 16
N_FREQUENCIES = 12
FREQUENCY_SCALE = 0.5
PERIODIC_WIDTH = 8
DROPOUT = 0.25
FEATURE_DROPOUT = 0.1


class PeriodicEmbedding(nn.Module):
    """Периодические эмбеддинги числовых признаков (Gorishniy et al., 2022)."""

    def __init__(self, n_features, width):
        super().__init__()
        self.frequency = nn.Parameter(torch.randn(n_features, N_FREQUENCIES) * FREQUENCY_SCALE)
        self.weight = nn.Parameter(torch.randn(n_features, 2 * N_FREQUENCIES + 1, width) * 0.1)
        self.bias = nn.Parameter(torch.zeros(n_features, width))

    def forward(self, features):
        # Синусы считаются в float32: половинной точности для них мало.
        with torch.autocast("cuda", enabled=False):
            features = features.float()[..., None]
            angle = 2 * math.pi * self.frequency * features
            waves = torch.cat([torch.sin(angle), torch.cos(angle), features], -1)
        embedded = torch.einsum("nfk,fkd->nfd", waves, self.weight) + self.bias
        return torch.relu(embedded).flatten(1)


class ListRanker(nn.Module):
    def __init__(self, n_features, n_categories):
        super().__init__()
        self.category = nn.Embedding(n_categories, CATEGORY_WIDTH)
        self.periodic = PeriodicEmbedding(n_features, PERIODIC_WIDTH)
        self.input = nn.Sequential(
            nn.Linear(n_features * (1 + PERIODIC_WIDTH) + CATEGORY_WIDTH, 2 * WIDTH),
            nn.LayerNorm(2 * WIDTH),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(2 * WIDTH, WIDTH),
        )
        layer = nn.TransformerEncoderLayer(
            WIDTH,
            N_HEADS,
            2 * WIDTH,
            DROPOUT,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, N_LAYERS, enable_nested_tensor=False)
        self.output = nn.Sequential(
            nn.LayerNorm(WIDTH),
            nn.Linear(WIDTH, WIDTH),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(WIDTH, 1),
        )

    def forward(self, features, category, mask):
        if self.training:
            # Признак скрывается сразу у всей выдачи, чтобы модель не опиралась на один из них.
            shape = (features.shape[0], 1, features.shape[2])
            features = features * (torch.rand(shape, device="cuda") > FEATURE_DROPOUT)
        inputs = torch.cat([features, self.category(category)], -1)[mask]
        inputs = torch.cat([inputs, self.periodic(features[mask])], -1)
        encoded = self.input(inputs)
        items = torch.zeros(*mask.shape, WIDTH, device="cuda", dtype=encoded.dtype)
        items[mask] = encoded
        context = self.encoder(items, src_key_padding_mask=~mask)
        return self.output(items + context)[..., 0].float()


def split_weights(model):
    """Muon рассчитан на матрицы скрытых слоёв, остальные веса обучает AdamW."""
    layers = ("input.0.weight", "input.4.weight", "output.1.weight")
    hidden = []
    other = []
    for name, weight in model.named_parameters():
        is_hidden = weight.ndim == 2 and (name.startswith("encoder.") or name in layers)
        (hidden if is_hidden else other).append(weight)
    return hidden, other


class AveragedWeights:
    """Скользящее среднее весов, с которым делается прогноз."""

    def __init__(self, model, decay):
        self.decay = decay
        self.n_updates = 0
        self.weights = [weight.detach().clone() for weight in model.parameters()]

    def update(self, model):
        self.n_updates += 1
        decay = min(self.decay, (1 + self.n_updates) / (10 + self.n_updates))
        current = [weight.detach() for weight in model.parameters()]
        torch._foreach_mul_(self.weights, decay)
        torch._foreach_add_(self.weights, current, alpha=1 - decay)

    def copy_to(self, model):
        for weight, average in zip(model.parameters(), self.weights):
            weight.data.copy_(average)


def softmax_loss(score, target, mask):
    """Softmax по выдаче: вероятность распределяется между объявлениями с действиями."""
    has_action = target.sum(1) > 0
    score = score[has_action]
    target = target[has_action]
    if not len(score):
        return score.sum() * 0
    log_share = torch.log_softmax(score.masked_fill(~mask[has_action], -1e4), 1)
    return -(target / target.sum(1, keepdim=True) * log_share).sum(1).mean()
