"""Tabele i wykresy z wyników grid search, badania epsilon i powtórzeń."""

import json

import matplotlib.pyplot as plt
import pandas as pd

from src.experiments.common import EPSILONS, METRICS_DIR, PROJECT_DIR
from src.experiments.grid_search import summarize as summarize_grid

FIGURES_DIR = PROJECT_DIR / "results" / "figures"
NAMES = {"none": "Baseline", "fgsm": "FGSM Defense", "pgd": "PGD Defense"}
COLORS = {"none": "steelblue", "fgsm": "darkorange", "pgd": "seagreen"}


def load_runs():
    return [json.loads(p.read_text())
            for p in sorted((METRICS_DIR / "studies").glob("*.json"))]


def plot_grid():
    df = pd.read_csv(METRICS_DIR / "grid_search_summary.csv")
    rates = sorted(df["learning_rate"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, batch_size in zip(axes, sorted(df["batch_size"].unique())):
        part = df[df["batch_size"] == batch_size]
        for dropout, group in part.groupby("dropout"):
            group = group.set_index("learning_rate").loc[rates]
            ax.errorbar(range(len(rates)), group["mean"], yerr=group["std"],
                        marker="o", capsize=4, label=f"dropout {dropout}")
        ax.set_title(f"Batch size {batch_size}")
        ax.set_xlabel("Learning rate")
        ax.set_xticks(range(len(rates)), rates)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Accuracy, walidacja krzyżowa (%)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "grid_search.png", dpi=200)
    plt.close(fig)


def summarize_seeds(runs):
    rows = [
        {"model": NAMES[r["method"]], "seed": r["seed"], **r["test"]}
        for r in runs
        if r["train_epsilon"] in (0.0, 0.01) and r["learning_rate"] == 0.001
        and r["dropout"] == 0.3 and r["batch_size"] == 128
    ]
    df = pd.DataFrame(rows).sort_values(["model", "seed"])
    df.to_csv(METRICS_DIR / "multi_seed_runs.csv", index=False)
    stats = df.drop(columns="seed").groupby("model").agg(["mean", "std"])
    stats.columns = [f"{a}_{b}" for a, b in stats.columns]
    stats.to_csv(METRICS_DIR / "multi_seed_summary.csv")
    print(stats.round(2).T.to_string())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, attack in zip(axes, ("fgsm", "pgd")):
        for method, name in NAMES.items():
            mean = [stats.loc[name, f"{attack}_{e}_mean"] for e in EPSILONS]
            std = [stats.loc[name, f"{attack}_{e}_std"] for e in EPSILONS]
            ax.errorbar(EPSILONS, mean, yerr=std, marker="o", capsize=4,
                        label=name, color=COLORS[method])
        ax.set_title(f"Atak {attack.upper()}")
        ax.set_xlabel("Epsilon ataku")
        ax.set_xticks(EPSILONS)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Robust accuracy (%)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "multi_seed.png", dpi=200)
    plt.close(fig)


def summarize_epsilon(runs):
    rows = [
        {"method": r["method"], "train_epsilon": r["train_epsilon"], **r["validation"]}
        for r in runs if r["seed"] == 42 and r["method"] != "none"
    ]
    df = pd.DataFrame(rows).sort_values(["method", "train_epsilon"])
    df.to_csv(METRICS_DIR / "epsilon_study_validation.csv", index=False)
    print(df.round(2).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, method in zip(axes, ("fgsm", "pgd")):
        part = df[df["method"] == method]
        for column, label in [("clean", "czyste obrazy")] + [
                (f"pgd_{e}", f"PGD, ε = {e}") for e in EPSILONS[:3]]:
            ax.plot(part["train_epsilon"], part[column], marker="o", label=label)
        ax.set_title(NAMES[method])
        ax.set_xlabel("Epsilon użyty w treningu")
        ax.set_xticks(sorted(df["train_epsilon"].unique()))
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Dokładność walidacyjna (%)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "epsilon_study.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    summarize_grid()
    plot_grid()
    runs = load_runs()
    summarize_seeds(runs)
    summarize_epsilon(runs)
