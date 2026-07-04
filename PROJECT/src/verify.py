# verify.py
import os
import numpy as np
from joblib import load
from src.features import extract_feature_vector
from src.config import SVM_MODEL_PATH, PROCESSED_DIR
import cv2

def load_model(model_path=SVM_MODEL_PATH):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Train first (python -m src.train).")
    return load(model_path)

def _get_probabilities(model, X):
    """Return probabilities or pseudo-probabilities depending on model type."""
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[:, 1]
    elif hasattr(model, "decision_function"):
        # Convert decision scores to [0,1] range using sigmoid
        scores = model.decision_function(X)
        probs = 1 / (1 + np.exp(-scores))
    else:
        raise AttributeError("Model has neither predict_proba nor decision_function.")
    return probs

def verify_with_refs(claimed_person, query_image_path, refs_dir=PROCESSED_DIR, model=None, threshold=0.5):
    """
    claimed_person: folder name e.g. person001
    query_image_path: raw or processed image path
    refs_dir: processed dataset dir with reference signatures (person subfolders)
    model: loaded pipeline (if None, it loads from default)
    threshold: decision threshold on predicted probability (average across refs)
    Returns: dict {score, decision, per_ref_scores}
    """
    if model is None:
        model = load_model()

    # Load query image
    qimg = cv2.imdecode(np.fromfile(query_image_path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if qimg is None:
        raise IOError(f"Cannot load query image {query_image_path}")

    # Ensure query size matches expected
    from src.config import IMG_WIDTH, IMG_HEIGHT
    if qimg.shape != (IMG_HEIGHT, IMG_WIDTH):
        qimg = cv2.resize(qimg, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_AREA)

    qfeat = extract_feature_vector(qimg, use_augment=False)

    # Locate reference folder
    pdir = os.path.join(refs_dir, claimed_person)
    if not os.path.isdir(pdir):
        raise FileNotFoundError(f"References for {claimed_person} not found in {refs_dir}")

    per_scores = []
    diff_magnitudes = []  # <-- added for feature difference tracking

    for fname in sorted(os.listdir(pdir)):
        path = os.path.join(pdir, fname)
        ref_img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if ref_img is None:
            continue
        if ref_img.shape != (IMG_HEIGHT, IMG_WIDTH):
            ref_img = cv2.resize(ref_img, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_AREA)
        rfeat = extract_feature_vector(ref_img, use_augment=False)

        # compute absolute feature difference
        diff = np.abs(qfeat - rfeat)
        diff_magnitudes.append(np.mean(diff))  # track difference amount
        diff = diff.reshape(1, -1)

        proba = float(_get_probabilities(model, diff)[0])
        per_scores.append((fname, proba))

    if not per_scores:
        raise RuntimeError("No valid reference images found.")

    # Aggregate: mean probability (same as before)
    avg_score = float(np.mean([s for _, s in per_scores]))

    # --- New logic starts here ---
    avg_diff_mag = float(np.mean(diff_magnitudes))  # average feature difference

    # classify feature difference type
    if avg_diff_mag > 0.15:
        feature_type = "more_extra_features"
    else:
        feature_type = "minor_extra_features"

    # decision rules
    if feature_type == "more_extra_features":
        if avg_score > 0.8:
            decision = "Genuine"
        else:
            decision = "Forged"
    else:  # minor extra features
        if avg_score > 0.7:
            decision = "Genuine"
        else:
            decision = "Forged"
    # --- New logic ends here ---

    return {
        "score": avg_score,
        "decision": decision,
        "feature_difference": feature_type,
        "average_difference": avg_diff_mag,
        "per_ref_scores": per_scores
    }
