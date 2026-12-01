import csv
import json
import sqlite3
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from backend.app.schemas.attack import AttackRequest
from backend.app.services.attack_service import run_attack

try:
    import torch
except ImportError:
    torch = None


BASE_DIR = Path(__file__).resolve().parents[2]
METRICS_DIR = BASE_DIR / "results" / "metrics"
EXPERIMENTS_DB = BASE_DIR / "results" / "experiments.sqlite3"

app = FastAPI(
    title="Adversarial Robustness API",
    description="API for adversarial robustness research",
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def read_csv_file(filename: str) -> list[dict]:
    file_path = METRICS_DIR / filename

    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Metrics file not found: {filename}",
        )

    try:
        with file_path.open("r", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            rows = list(reader)

        numeric_fields = {
            "epsilon",
            "clean_accuracy",
            "robust_accuracy",
            "attack_success_rate",
            "avg_robust_accuracy",
            "avg_attack_success_rate",
        }

        for row in rows:
            for field in numeric_fields:
                if field in row and row[field] != "":
                    row[field] = float(row[field])

        return rows

    except (OSError, UnicodeError, csv.Error, ValueError) as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not read {filename}: {error}",
        )


def read_json_file(filename: str) -> Any:
    file_path = METRICS_DIR / filename

    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Metrics file not found: {filename}",
        )

    try:
        with file_path.open("r", encoding="utf-8") as file:
            return json.load(file)

    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not read {filename}: {error}",
        )


def get_experiments_connection():
    """Open the local SQLite database used for persistent experiment history."""
    EXPERIMENTS_DB.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(EXPERIMENTS_DB)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_experiments_db():
    with get_experiments_connection() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS experiments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                model TEXT NOT NULL,
                attack TEXT NOT NULL,
                dataset TEXT NOT NULL,
                device TEXT NOT NULL,
                epsilon REAL NOT NULL,
                alpha REAL,
                steps INTEGER,
                random_start INTEGER,
                seed INTEGER,
                samples_evaluated INTEGER NOT NULL,
                clean_accuracy REAL NOT NULL,
                robust_accuracy REAL NOT NULL,
                attack_success_rate REAL NOT NULL,
                successful_attacks INTEGER NOT NULL,
                elapsed_seconds REAL NOT NULL
            )
            """
        )

        # Bezpieczna migracja istniejącej bazy: zachowuje wszystkie dotychczasowe rekordy.
        columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(experiments)").fetchall()
        }
        if "seed" not in columns:
            # Stare rekordy otrzymują NULL, ponieważ wcześniej seed nie był rejestrowany.
            connection.execute(
                "ALTER TABLE experiments ADD COLUMN seed INTEGER"
            )


def save_experiment(result: dict) -> int:
    """Persist the scalar metrics from a successful attack run (not image payloads)."""
    created_at = datetime.now(timezone.utc).isoformat()
    with get_experiments_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO experiments (
                created_at, model, attack, dataset, device, epsilon, alpha, steps,
                random_start, seed, samples_evaluated, clean_accuracy, robust_accuracy,
                attack_success_rate, successful_attacks, elapsed_seconds
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                str(result["model"]),
                str(result["attack"]),
                str(result["dataset"]),
                str(result["device"]),
                float(result["epsilon"]),
                result.get("alpha"),
                result.get("steps"),
                None if result.get("random_start") is None else int(bool(result["random_start"])),
                int(result.get("seed", 42)),
                int(result["samples_evaluated"]),
                float(result["clean_accuracy"]),
                float(result["robust_accuracy"]),
                float(result["attack_success_rate"]),
                int(result["successful_attacks"]),
                float(result["elapsed_seconds"]),
            ),
        )
        return int(cursor.lastrowid)


initialize_experiments_db()


@app.get("/")
def root():
    return {
        "name": "Adversarial Robustness API",
        "status": "running",
        "version": "1.1.0",
    }


@app.get("/api/health")
def health():
    return {
        "status": "healthy",
        "service": "backend",
    }


@app.get("/api/metrics")
def get_metrics():
    """Return real experimental metrics from CSV and JSON files."""
    comparison = read_csv_file("defense_comparison.csv")
    model_summary = read_csv_file("final_model_summary.csv")
    test_results = read_json_file("final_test_results.json")

    return {
        "status": "success",
        "dataset": "CIFAR-10",
        "test_samples": 10000,
        "test_results": test_results,
        "models": model_summary,
        "attack_comparison": comparison,
    }




@app.get("/api/training-history")
def get_training_history():
    """Return saved per-epoch training and validation histories."""
    baseline = read_json_file("training_history_validated.json")
    fgsm = read_json_file("fgsm_adversarial_training_history.json")
    pgd = read_json_file("pgd_adversarial_training_history.json")

    return {
        "status": "success",
        "dataset": "CIFAR-10",
        "epochs": min(
            len(baseline.get("train_loss", [])),
            len(fgsm),
            len(pgd),
        ),
        "histories": {
            "baseline": baseline,
            "fgsm": fgsm,
            "pgd": pgd,
        },
    }


@app.get("/api/settings")
def get_settings():
    """Return runtime and project-resource status without exposing absolute paths."""
    dataset_dir = BASE_DIR / "data" / "cifar-10-batches-py"
    model_files = [
        ("Baseline CNN", "results/models/cnn_baseline_validated.pth"),
        ("FGSM Defense", "results/models/cnn_fgsm_adversarial.pth"),
        ("PGD Defense", "results/models/cnn_pgd_adversarial.pth"),
    ]

    if torch is None:
        torch_version = None
        compute_device = "PyTorch unavailable"
    else:
        torch_version = str(torch.__version__)
        if torch.cuda.is_available():
            compute_device = "CUDA"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            compute_device = "Apple MPS"
        else:
            compute_device = "CPU"

    return {
        "status": "success",
        "application": "Adversarial Robustness API",
        "api_version": app.version,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch_version,
        "compute_device": compute_device,
        "dataset": {
            "name": "CIFAR-10",
            "directory": "data/cifar-10-batches-py/",
            "available": dataset_dir.exists(),
        },
        "models": [
            {"name": name, "path": relative_path, "available": (BASE_DIR / relative_path).is_file()}
            for name, relative_path in model_files
        ],
        "experiments_database": {
            "path": "results/experiments.sqlite3",
            "exists": EXPERIMENTS_DB.is_file(),
        },
    }

@app.get("/api/experiments")
def list_experiments():
    """Return saved experiment records, newest first."""
    with get_experiments_connection() as connection:
        rows = connection.execute(
            "SELECT * FROM experiments ORDER BY id DESC"
        ).fetchall()
    experiments = [dict(row) for row in rows]
    for item in experiments:
        if item["random_start"] is not None:
            item["random_start"] = bool(item["random_start"])
    return {"status": "success", "total": len(experiments), "experiments": experiments}


@app.delete("/api/experiments/{experiment_id}")
def delete_experiment(experiment_id: int):
    """Delete one saved experiment by its database ID."""
    with get_experiments_connection() as connection:
        cursor = connection.execute(
            "DELETE FROM experiments WHERE id = ?", (experiment_id,)
        )
        if cursor.rowcount == 0:
            raise HTTPException(status_code=404, detail="Experiment not found")
    return {"status": "success", "deleted_id": experiment_id}


@app.post("/api/attacks/run")
def run_configured_attack(request: AttackRequest):
    """Run FGSM or PGD and automatically persist its scalar results."""
    try:
        result = run_attack(request)
        experiment_id = save_experiment(result)
        result["experiment_id"] = experiment_id
        result["saved_to_history"] = True
        return result
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        # Keep internal paths and stack traces out of the public API response.
        raise HTTPException(
            status_code=500,
            detail=f"Attack execution failed: {type(error).__name__}: {error}",
        ) from error
