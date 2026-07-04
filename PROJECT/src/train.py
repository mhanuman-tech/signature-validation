# src/train.py
import os
import numpy as np
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
from joblib import dump
from src.config import PROCESSED_DIR, MODELS_DIR, SVM_MODEL_PATH, RANDOM_STATE
from src.features import load_all_features
import warnings
warnings.filterwarnings("ignore")

# -----------------------------
# Helper to build pairwise dataset
# -----------------------------
def make_pairwise_dataset(features_dict):
    X, y = [], []
    persons = list(features_dict.keys())

    # Positive pairs (same person)
    for p in persons:
        feats = features_dict[p]
        n = len(feats)
        for i in range(n):
            for j in range(i + 1, n):
                diff = np.abs(feats[i] - feats[j])
                X.append(diff)
                y.append(1)

    # Negative pairs (different persons)
    import random
    all_feats, mapping = [], []
    for p in persons:
        for f in features_dict[p]:
            all_feats.append(f)
            mapping.append(p)

    neg_needed = len(X)
    tries = 0
    while len([label for label in y if label == 0]) < neg_needed and tries < neg_needed * 10:
        i, j = random.sample(range(len(all_feats)), 2)
        if mapping[i] != mapping[j]:
            diff = np.abs(all_feats[i] - all_feats[j])
            X.append(diff)
            y.append(0)
        tries += 1

    return np.array(X), np.array(y)

# -----------------------------
# Define custom scaler function
# -----------------------------
def scale_features():
    """Return a reusable StandardScaler for pipeline."""
    return StandardScaler()

# -----------------------------
# Train and Save Model
# -----------------------------
def train_and_save(processed_dir=PROCESSED_DIR, model_path=SVM_MODEL_PATH):
    os.makedirs(MODELS_DIR, exist_ok=True)
    print("📥 Loading features (with augmentation)...")
    features = load_all_features(processed_dir, augment=True)

    # Keep only persons with >=2 samples
    features = {p: feats for p, feats in features.items() if len(feats) >= 2}
    if len(features) < 2:
        raise RuntimeError("Need at least 2 persons with >=2 signatures each in processed dir.")

    X, y = make_pairwise_dataset(features)
    X, y = shuffle(X, y, random_state=RANDOM_STATE)
    print(f"✅ Dataset: {X.shape}, labels: {np.bincount(y)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    print("🚀 Training ultra-fast Linear SVM ...")
    pipe = Pipeline([
        ('scaler', scale_features()),
        ('svm', LinearSVC(C=1.0, class_weight='balanced', random_state=RANDOM_STATE, max_iter=5000))
    ])

    pipe.fit(X_train, y_train)
    acc = pipe.score(X_test, y_test)
    print(f"🎯 Test Accuracy: {acc * 100:.2f}%")

    dump(pipe, model_path)
    print(f"✅ Saved trained Linear SVM model to {model_path}")

# -----------------------------
if __name__ == "__main__":
    train_and_save()
