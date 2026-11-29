
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


# ==========================================
# KONFIGURACJA
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_DIR
    / "results"
    / "metrics"
    / "defense_comparison.csv"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "results"
    / "figures"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ORDER = [
    "Baseline",
    "FGSM Defense",
    "PGD Defense"
]

MODEL_LABELS = {
    "Baseline": "CNN Baseline",
    "FGSM Defense": "FGSM Defense",
    "PGD Defense": "PGD Defense"
}

MODEL_COLORS = {
    "Baseline": "steelblue",
    "FGSM Defense": "darkorange",
    "PGD Defense": "seagreen"
}


# ==========================================
# WCZYTYWANIE WYNIKÓW
# ==========================================

def load_results():

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Nie znaleziono pliku: {INPUT_PATH}"
        )

    df = pd.read_csv(INPUT_PATH)

    required_columns = {
        "model",
        "attack",
        "epsilon",
        "clean_accuracy",
        "robust_accuracy",
        "attack_success_rate"
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Brak wymaganych kolumn: {missing}"
        )

    print("Wczytano wyniki eksperymentów.")
    print("Liczba konfiguracji:", len(df))

    return df


# ==========================================
# WYKRES ODPORNOŚCI FGSM
# ==========================================

def plot_fgsm_robustness(df):

    plt.figure(figsize=(10, 6))

    attack_data = df[df["attack"] == "FGSM"]

    for model in MODEL_ORDER:

        model_data = attack_data[
            attack_data["model"] == model
        ].sort_values("epsilon")

        plt.plot(
            model_data["epsilon"],
            model_data["robust_accuracy"],
            marker="o",
            linewidth=2,
            label=MODEL_LABELS[model],
            color=MODEL_COLORS[model]
        )

    plt.title(
        "Model Robustness Against FGSM Attack",
        fontsize=14
    )

    plt.xlabel("Epsilon")
    plt.ylabel("Robust Accuracy (%)")

    plt.xticks([0.01, 0.02, 0.04, 0.08])
    plt.ylim(0, 100)

    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    output = OUTPUT_DIR / "final_fgsm_comparison.png"

    plt.savefig(output, dpi=300)
    plt.close()

    print("Zapisano:", output)


# ==========================================
# WYKRES ODPORNOŚCI PGD
# ==========================================

def plot_pgd_robustness(df):

    plt.figure(figsize=(10, 6))

    attack_data = df[df["attack"] == "PGD"]

    for model in MODEL_ORDER:

        model_data = attack_data[
            attack_data["model"] == model
        ].sort_values("epsilon")

        plt.plot(
            model_data["epsilon"],
            model_data["robust_accuracy"],
            marker="o",
            linewidth=2,
            label=MODEL_LABELS[model],
            color=MODEL_COLORS[model]
        )

    plt.title(
        "Model Robustness Against PGD Attack",
        fontsize=14
    )

    plt.xlabel("Epsilon")
    plt.ylabel("Robust Accuracy (%)")

    plt.xticks([0.01, 0.02, 0.04, 0.08])
    plt.ylim(0, 100)

    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    output = OUTPUT_DIR / "final_pgd_comparison.png"

    plt.savefig(output, dpi=300)
    plt.close()

    print("Zapisano:", output)


# ==========================================
# WYKRES DOKŁADNOŚCI NA CZYSTYCH DANYCH
# ==========================================

def plot_clean_accuracy(df):

    clean_data = (
        df.groupby("model")["clean_accuracy"]
        .first()
        .reindex(MODEL_ORDER)
    )

    plt.figure(figsize=(9, 6))

    bars = plt.bar(
        [MODEL_LABELS[m] for m in MODEL_ORDER],
        clean_data.values,
        color=[MODEL_COLORS[m] for m in MODEL_ORDER]
    )

    for bar, value in zip(bars, clean_data.values):

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{value:.2f}%",
            ha="center"
        )

    plt.title(
        "Clean Test Accuracy Comparison",
        fontsize=14
    )

    plt.ylabel("Accuracy (%)")
    plt.ylim(0, 100)

    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    output = OUTPUT_DIR / "final_clean_accuracy.png"

    plt.savefig(output, dpi=300)
    plt.close()

    print("Zapisano:", output)


# ==========================================
# WYKRES ATTACK SUCCESS RATE
# ==========================================

def plot_attack_success_rate(df):

    for attack in ["FGSM", "PGD"]:

        attack_data = df[df["attack"] == attack]

        plt.figure(figsize=(10, 6))

        for model in MODEL_ORDER:

            model_data = attack_data[
                attack_data["model"] == model
            ].sort_values("epsilon")

            plt.plot(
                model_data["epsilon"],
                model_data["attack_success_rate"],
                marker="o",
                linewidth=2,
                label=MODEL_LABELS[model],
                color=MODEL_COLORS[model]
            )

        plt.title(
            f"Attack Success Rate - {attack}",
            fontsize=14
        )

        plt.xlabel("Epsilon")
        plt.ylabel("Attack Success Rate (%)")

        plt.xticks([0.01, 0.02, 0.04, 0.08])
        plt.ylim(0, 100)

        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()

        output = (
            OUTPUT_DIR
            / f"final_{attack.lower()}_asr.png"
        )

        plt.savefig(output, dpi=300)
        plt.close()

        print("Zapisano:", output)


# ==========================================
# PODSUMOWANIE
# ==========================================

def print_summary(df):

    print("\n====================================")
    print("FINAL EXPERIMENTAL COMPARISON")
    print("====================================")

    summary = (
        df.groupby("model")
        .agg(
            clean_accuracy=("clean_accuracy", "first"),
            avg_robust_accuracy=("robust_accuracy", "mean"),
            avg_attack_success_rate=(
                "attack_success_rate", "mean"
            )
        )
        .reindex(MODEL_ORDER)
    )

    print(summary.round(2).to_string())

    output = (
        PROJECT_DIR
        / "results"
        / "metrics"
        / "final_model_summary.csv"
    )

    summary.to_csv(output)

    print("\nZapisano podsumowanie:", output)


# ==========================================
# MAIN
# ==========================================

def main():

    print("====================================")
    print("FINAL MODEL COMPARISON")
    print("====================================")

    df = load_results()

    plot_fgsm_robustness(df)
    plot_pgd_robustness(df)
    plot_clean_accuracy(df)
    plot_attack_success_rate(df)

    print_summary(df)

    print("\n====================================")
    print("GENEROWANIE WYKRESÓW ZAKOŃCZONE")
    print("====================================")


if __name__ == "__main__":
    main()
