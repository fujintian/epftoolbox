"""PyTorch 日前电价模型。每个样本按电价、风电、负荷、星期排列，共 241 列。"""
import torch
from torch import nn


def mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, outputs))


class PriceDNN(nn.Module):
    """普通全连接对照模型，输入 241 个特征，输出 24 个小时的电价。"""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(241, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 24)
        )

    def forward(self, x):
        return self.net(x)


class Branches(nn.Module):
    """三个独立的编码器，输出的分支顺序始终为电价、风电、负荷。"""

    def __init__(self):
        super().__init__()
        self.price = mlp(96, 64, 32)
        self.wind = mlp(72, 64, 32)
        self.load = mlp(72, 64, 32)
        self.weekday = nn.Embedding(7, 4)

    def forward(self, x):
        price, wind, load, weekday = x.split([96, 72, 72, 1], dim=1)
        tokens = torch.stack([self.price(price), self.wind(wind), self.load(load)], dim=1)
        return tokens, self.weekday(weekday[:, 0].long())


class ConcatDNN(nn.Module):
    """A：拼接三个 32 维向量和 4 维星期编码。"""

    def __init__(self):
        super().__init__()
        self.branches = Branches()
        self.head = mlp(100, 64, 24)

    def forward(self, x):
        tokens, weekday = self.branches(x)
        return self.head(torch.cat([tokens.flatten(1), weekday], dim=1))


class GatedDNN(nn.Module):
    """B：每小时用三个门控权重对三个候选电价加权求和。"""

    def __init__(self):
        super().__init__()
        self.branches = Branches()
        self.heads = nn.ModuleList([nn.Linear(32, 24) for _ in range(3)])
        self.gate = mlp(100, 64, 24 * 3)

    def forward(self, x, return_weights=False):
        tokens, weekday = self.branches(x)
        features = torch.cat([tokens.flatten(1), weekday], dim=1)
        weights = self.gate(features).reshape(-1, 24, 3).softmax(dim=-1)
        forecasts = torch.stack([head(tokens[:, i]) for i, head in enumerate(self.heads)], dim=-1)
        prices = (weights * forecasts).sum(dim=-1)
        return (prices, weights) if return_weights else prices


class HourlyAttention(nn.Module):
    """C：24 个小时向三个变量查询信息。D：先让三个变量做一次自注意力。"""

    def __init__(self, use_encoder=False):
        super().__init__()
        self.branches = Branches()
        self.encoder = nn.Identity()
        if use_encoder:
            self.encoder = nn.TransformerEncoderLayer(
                d_model=32, nhead=4, dim_feedforward=64, dropout=0.1, batch_first=True
            )
        self.hour = nn.Embedding(24, 32)
        self.calendar = nn.Linear(4, 32)
        self.attention = nn.MultiheadAttention(32, num_heads=4, batch_first=True)
        self.readout = mlp(32, 32, 1)

    def forward(self, x, return_weights=False):
        tokens, weekday = self.branches(x)
        memory = self.encoder(tokens)
        query = self.hour.weight.unsqueeze(0) + self.calendar(weekday).unsqueeze(1)
        # 返回的权重是四个头的均值，形状为 [样本数, 24, 3]。
        context, weights = self.attention(query, memory, memory, need_weights=return_weights)
        prices = self.readout(query + context).squeeze(-1)
        return (prices, weights) if return_weights else prices


MODELS = {
    "dnn": PriceDNN,
    "concat": ConcatDNN,
    "gate": GatedDNN,
    "cross": HourlyAttention,
    "transformer": lambda: HourlyAttention(use_encoder=True),
}
