# config.py
import os

# Basic paths (change if you want)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "data")  # expects project root layout
RAW_DIR = os.path.join(BASE_DIR, "..", "data", "raw")
PROCESSED_DIR = os.path.join(BASE_DIR, "..", "data", "processed")
MODELS_DIR = os.path.join(BASE_DIR, "..", "models")

# Model filenames
SVM_MODEL_PATH = os.path.join(MODELS_DIR, "svm_match_model.pkl")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")

# Image preprocessing params
IMG_WIDTH = 220
IMG_HEIGHT = 120
BINARY_MAX = 255

# Training params
RANDOM_STATE = 42
SVM_C = 1.0
SVM_GAMMA = "scale"
AUGMENTATIONS_PER_IMAGE = 3  # during training feature extraction (helps limited data)

# Misc
MIN_CONTOUR_AREA = 100  # to ignore tiny noise
