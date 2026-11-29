
import csv
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware


# Project root directory
BASE_DIR = Path(__file__).resolve().parents[2]
METRICS_DIR = BASE_DIR / "results" / "metrics"

app = FastAPI(
    title="Adversarial Robustness API",
    description="API for adversarial robustness research",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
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


def read_json_file(filename: str) -> dict:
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


@app.get("/")
def root():
    return {
        "name": "Adversarial Robustness API",
        "status": "running",
        "version": "1.0.0",
    }


@app.get("/api/health")
def health():
    return {
        "status": "healthy",
        "service": "backend",
    }


@app.get("/api/metrics")
def get_metrics():
    """
    Return real experimental metrics from CSV and JSON files.
    """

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
