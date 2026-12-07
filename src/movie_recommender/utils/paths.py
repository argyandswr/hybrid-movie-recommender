"""Project path constants."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

RESULTS_DIR = PROJECT_ROOT / "results"

# Dataset pemodelan akhir: 386.886 film.
MODELING_DATASET = RESULTS_DIR / "final_dataset" / "movies_modeling.parquet"

# Artifact semantik dataset pemodelan: 386.886 film.
SEMANTIC_OUTPUT_DIR = RESULTS_DIR / "semantic"

# Baseline semantik 396.254 film, disimpan sebagai arsip pembanding.
SEMANTIC_BASELINE_ARCHIVE_DIR = ARTIFACTS_DIR / "archive" / "semantic_baseline"

# Output baseline lama untuk scripts 01 dan 02. Baseline aktif dibaca dari
# SEMANTIC_BASELINE_ARCHIVE_DIR.
SEMANTIC_BASELINE_ARTIFACTS_DIR = ARTIFACTS_DIR / "semantic_baseline"

# Master dataset setelah deduplikasi: 429.755 film.
MOVIES_PARQUET = DATA_PROCESSED_DIR / "movies.parquet"
