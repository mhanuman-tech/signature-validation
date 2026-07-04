# eval.py
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from joblib import load
from src.features import load_all_features
from src.config import PROCESSED_DIR, RANDOM_STATE
from src.train import make_pairwise_dataset

def compute_eer(fpr, tpr, thresholds):
    # EER is where FNR == FPR -> 1 - TPR == FPR
    fnr = 1 - tpr
    diff = np.abs(fnr - fpr)
    idx = np.nanargmin(diff)
    eer = (fpr[idx] + fnr[idx]) / 2.0
    return eer, thresholds[idx]

def _get_probabilities(model, X):
    """Return probabilities or pseudo-probabilities depending on model type."""
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[:, 1]
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        probs = 1 / (1 + np.exp(-scores))  # sigmoid normalization
    else:
        raise AttributeError("Model has neither predict_proba nor decision_function.")
    return probs

def evaluate_model(model_path=None, processed_dir=PROCESSED_DIR, show_plot=True):
    if model_path is None:
        from src.config import SVM_MODEL_PATH
        model_path = SVM_MODEL_PATH

    if not os.path.exists(model_path):
        raise FileNotFoundError("Model file not found. Train first.")

    model = load(model_path)
    features = load_all_features(processed_dir, augment=False)
    features = {p: feats for p, feats in features.items() if len(feats) >= 2}
    X, y = make_pairwise_dataset(features)

    # --- FIXED: safe probability computation ---
    probs = _get_probabilities(model, X)

    preds = (probs >= 0.5).astype(int)
    acc = accuracy_score(y, preds)
    prec = precision_score(y, preds)
    rec = recall_score(y, preds)
    f1 = f1_score(y, preds)
    cm = confusion_matrix(y, preds)
    fpr, tpr, thresholds = roc_curve(y, probs)
    roc_auc = auc(fpr, tpr)
    eer, eer_thresh = compute_eer(fpr, tpr, thresholds)

    print("Evaluation Results")
    print("------------------")
    print(f"Pairs: {len(y)}")
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall: {rec:.4f}")
    print(f"F1-score: {f1:.4f}")
    print(f"AUC: {roc_auc:.4f}")
    print(f"EER: {eer:.4f} at threshold {eer_thresh:.4f}")
    print("Confusion Matrix (rows: true, cols: pred):")
    print(cm)

    if show_plot:
        plt.figure()
        plt.plot(fpr, tpr, label=f'ROC (AUC={roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], '--')
        plt.scatter([eer], [1 - eer], label=f'EER={eer:.3f}', color='red')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC curve')
        plt.legend()
        plt.grid(True)
        plt.show()

if __name__ == "__main__":
    evaluate_model()
