"""直接运行比较五个模型，逐模型保存到 forecasts/。例：python run_multibranch.py --model cross"""
import argparse
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if __package__:
    from .multibranch import MODELS
else:
    sys.path.insert(0, str(ROOT))
    from multibranch import MODELS

from epftoolbox.data import read_data


def daily_samples():
    """将 Nord Pool 的逐时记录转成逐日样本。外生变量为当时可用的日前预报。"""
    train, test = read_data(path=str(ROOT / ".cache" / "datasets"), dataset="NP", years_test=2)
    frame = pd.concat([train, test])
    expected = pd.date_range("2013-01-01", periods=2184 * 24, freq="h")
    if not frame.index.equals(expected) or frame.shape[1] != 3:
        raise ValueError("NP.csv 应包含连续 2184 天的逐小时电价、负荷预报和风电预报。")
    data = torch.tensor(frame.to_numpy(dtype=np.float32)).reshape(-1, 24, 3)
    if not torch.isfinite(data).all():
        raise ValueError("NP.csv 包含缺失值或无穷值。")

    # NP.csv 的列顺序是价格、负荷、风电。特征矩阵中先放风电再放负荷。
    price, load, wind = data.unbind(dim=2)
    dates = frame.index[::24][7:]
    weekday = torch.tensor(dates.day_of_week.to_numpy(), dtype=torch.float32)[:, None]

    def curves(values, lags):
        return torch.cat([values[7 - lag:len(values) - lag] for lag in lags], dim=1)

    # 统一以昨日均价为价格基准，预测结束后恢复到 EUR/MWh。
    level = price[6:-1].mean(dim=1, keepdim=True)
    history = curves(price, [1, 2, 3, 7]) - level
    features = torch.cat([history, curves(wind, [0, 1, 7]), curves(load, [0, 1, 7]), weekday], dim=1)
    return dates, features, price[7:], level


def fit_predict(name, features, prices, level, start, stop):
    """仅用 start 之前的日期训练和早停，之后逐日使用当时已知的输入。"""
    split = start - 84
    x = features[:stop].clone()
    continuous = x[:split, :-1]
    mean = continuous.mean(0)
    scale = continuous.std(0).clamp_min(1e-6)
    x[:, :-1] = (x[:, :-1] - mean) / scale
    y = prices[:start] - level[:start]
    y_scale = y[:split].std().clamp_min(1e-6)
    y = y / y_scale

    torch.manual_seed(42)
    model = MODELS[name]()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    loss_fn = nn.L1Loss()
    best_loss = float("inf")
    best_state = None
    patience = 8
    generator = torch.Generator().manual_seed(42)
    for epoch in range(60):
        model.train()
        for indices in torch.randperm(split, generator=generator).split(128):
            loss = loss_fn(model(x[indices]), y[indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(x[split:start]), y[split:]).item()
        if not np.isfinite(val_loss):
            raise ValueError(f"{name} 训练出现非有限损失")
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = deepcopy(model.state_dict())
            best_epoch = epoch
        elif epoch - best_epoch >= patience:
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return level[start:stop] + model(x[start:stop]) * y_scale


def save_forecast(name, dates, prediction, refit_days):
    """按LEAR/DNN 格式保存，日期为行索引，h0 至 h23 为各小时电价。"""
    folder = ROOT / "forecasts"
    folder.mkdir(exist_ok=True)
    path = folder / f"Forecasts_NP_{name}_{len(dates)}d_refit{refit_days}d.csv"
    frame = pd.DataFrame(
        prediction.cpu().numpy(), index=dates, columns=[f"h{hour}" for hour in range(24)]
    )
    # 先写完再替换，避免中途中断损坏同配置的上一轮结果。
    with NamedTemporaryFile(dir=folder, delete=False) as temp:
        temporary_path = Path(temp.name)
    try:
        frame.to_csv(temporary_path, index_label="Date", date_format="%Y-%m-%d")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["all", *MODELS], default="all")
    parser.add_argument("--days", type=int, default=364, help="末尾测试天数，范围 1 到 728")
    parser.add_argument("--refit-days", type=int, default=91, help="重训间隔，设为 1 即逐日重训")
    args = parser.parse_args()
    if not 1 <= args.days <= 728 or args.refit_days < 1:
        parser.error("--days 须为 1 到 728，--refit-days 至少为 1")

    torch.set_num_threads(1)
    dates, features, prices, level = daily_samples()
    first = len(dates) - args.days
    names = list(MODELS) if args.model == "all" else [args.model]
    print(f"Nord Pool | {dates[first]:%Y-%m-%d} 至 {dates[-1]:%Y-%m-%d} | "
          f"{args.days * 24} 小时 | 每 {args.refit_days} 天重训", flush=True)
    print("模型              MAE      RMSE   (EUR/MWh)", flush=True)
    for name in names:
        forecasts = []
        for start in range(first, len(dates), args.refit_days):
            stop = min(start + args.refit_days, len(dates))
            forecasts.append(fit_predict(name, features, prices, level, start, stop))
        prediction = torch.cat(forecasts)
        path = save_forecast(name, dates[first:], prediction, args.refit_days)
        error = prediction - prices[first:]
        mae = error.abs().mean().item()
        rmse = error.square().mean().sqrt().item()
        print(f"{name:<13} {mae:8.4f}  {rmse:8.4f}  {path}", flush=True)


if __name__ == "__main__":
    main()
