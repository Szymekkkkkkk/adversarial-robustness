"""Grid search modelu bazowego z 3-krotną stratyfikowaną walidacją krzyżową.

Używany jest wyłącznie zbiór treningowy CIFAR-10 (50 000 obrazów).
Zbiór testowy nie bierze udziału w doborze metaparametrów.

    python -m src.experiments.grid_search                 # wszystko po kolei
    python -m src.experiments.grid_search --shard 0/4     # co czwarta konfiguracja
    python -m src.experiments.grid_search --summary       # tylko tabela
"""

import argparse
import itertools
import json

import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold

from src.experiments.common import (
    METRICS_DIR, accuracy, load_tensors, make_generator, new_model,
    set_seed, train_epoch
)


GRID = {
    "learning_rate": [0.0003, 0.001, 0.003],
    "dropout": [0.0, 0.3, 0.5],
    "batch_size": [64, 128],
}
FOLDS = 3
EPOCHS = 10
SEED = 42
RUNS_DIR = METRICS_DIR / "grid_search"


def configurations():
    keys = list(GRID)
    return [dict(zip(keys, values)) for values in itertools.product(*GRID.values())]


def run_fold(images, labels, train_idx, val_idx, config):
    set_seed(SEED)
    model = new_model(config["dropout"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    shuffle = make_generator(SEED + 1)
    val_x, val_y = images[val_idx], labels[val_idx]
    curve = []
    for _ in range(EPOCHS):
        train_epoch(model, optimizer, images, labels, train_idx,
                    config["batch_size"], shuffle)
        curve.append(accuracy(model, val_x, val_y))
    return curve


def summarize():
    rows = [json.loads(p.read_text()) for p in sorted(RUNS_DIR.glob("*.json"))]
    df = pd.DataFrame(rows)
    keys = list(GRID)
    summary = (
        df.groupby(keys)["val_accuracy"]
        .agg(mean="mean", std="std", folds="count").reset_index()
        .sort_values("mean", ascending=False)
    )
    summary.to_csv(METRICS_DIR / "grid_search_summary.csv", index=False)
    print(summary.round({"mean": 2, "std": 2}).to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()

    if args.summary:
        summarize()
        return

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    shard, shards = map(int, args.shard.split("/"))
    images, labels = load_tensors(train=True)
    folds = list(
        StratifiedKFold(FOLDS, shuffle=True, random_state=SEED)
        .split(labels.cpu(), labels.cpu())
    )

    jobs = list(itertools.product(configurations(), range(FOLDS)))
    for config, fold in jobs[shard::shards]:
        name = "lr{learning_rate}_do{dropout}_bs{batch_size}".format(**config)
        path = RUNS_DIR / f"{name}_fold{fold}.json"
        if path.exists():
            continue
        train_idx, val_idx = (torch.from_numpy(i) for i in folds[fold])
        curve = run_fold(images, labels, train_idx, val_idx, config)
        # Porównujemy dokładność po ostatniej epoce, aby nie wybierać
        # najlepszej epoki na tych samych danych, które służą do oceny.
        path.write_text(json.dumps(
            {**config, "fold": fold, "val_accuracy": curve[-1], "curve": curve}
        ))
        print(name, fold, f"{curve[-1]:.2f}", flush=True)

    if shards == 1:
        summarize()


if __name__ == "__main__":
    main()
