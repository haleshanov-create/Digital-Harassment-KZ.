from pathlib import Path
import os
import pandas as pd

from ml_engine import load_dataset, run_ml_analysis, make_metrics_summary

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = os.environ.get("DATASET_PATH", str(BASE_DIR / "Digital_Harassment_KZ_dataset.csv"))
FEEDBACK_PATH = os.environ.get("FEEDBACK_PATH", str(BASE_DIR / "feedback.csv"))
MODEL_DIR = os.environ.get("MODEL_DIR", str(BASE_DIR / "models"))

data = load_dataset(CSV_PATH)
if data.empty:
    raise SystemExit(f"Датасет не найден или пуст: {CSV_PATH}")

analysis = run_ml_analysis(data, FEEDBACK_PATH, MODEL_DIR)
print(make_metrics_summary(analysis))

if analysis.get("topics", {}).get("available"):
    analysis["topics"]["summary"].to_csv(
        BASE_DIR / "ml_topic_clusters.csv", index=False, encoding="utf-8-sig"
    )

if analysis.get("anomalies", {}).get("available"):
    analysis["anomalies"]["anomalies"].to_csv(
        BASE_DIR / "ml_anomalies_for_review.csv", index=False, encoding="utf-8-sig"
    )

analysis["review_queue"].to_csv(
    BASE_DIR / "ml_review_queue.csv", index=False, encoding="utf-8-sig"
)

print("\nФайлы анализа сохранены рядом с проектом.")
