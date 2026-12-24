
"""Central configuration for the crop disease detection system."""

from __future__ import annotations

from pathlib import Path

# --- Paths -------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent

DATA_DIR = ROOT_DIR / "data"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
RAW_DATA_DIR = DATA_DIR / "raw"

MODELS_DIR = ROOT_DIR / "models"

MODEL_PATH = MODELS_DIR / "crop_disease_model.keras"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"
HISTORY_PLOT_PATH = MODELS_DIR / "training_history.png"
CONFUSION_MATRIX_PATH = MODELS_DIR / "confusion_matrix.png"

# --- Dataset -----------------------------------------------------------------
KAGGLE_DATASET = "abdallahalidev/plantvillage-dataset"
VAL_SPLIT = 0.2

# --- Image / Data ------------------------------------------------------------
IMG_HEIGHT = 160
IMG_WIDTH = 160
IMG_SIZE = (IMG_HEIGHT, IMG_WIDTH)
CHANNELS = 3

BATCH_SIZE = 32
SEED = 42

# --- Training ----------------------------------------------------------------
HEAD_EPOCHS = 6
HEAD_LEARNING_RATE = 1e-3

FINE_TUNE_EPOCHS = 6
FINE_TUNE_LEARNING_RATE = 5e-5
FINE_TUNE_AT = 100

DROPOUT_RATE = 0.2
EARLY_STOPPING_PATIENCE = 3


def ensure_dirs() -> None:
    """Create the directories the project writes to."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
