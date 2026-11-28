"""Score the held-out TEST set once and report the honest numbers."""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, roc_curve

from data import load_split, TARGET


def recall_at_fpr(y_true, probs, max_fpr=0.01):
    fpr, tpr, _ = roc_curve(y_true, probs)
    return float(tpr[fpr <= max_fpr].max())


def main():
    art = joblib.load("models/fraud.joblib")
    model, thr, feats = art["model"], art["threshold"], art["features"]
    _, _, test = load_split()
    X, y = test[feats], test[TARGET].to_numpy()
    probs = model.predict_proba(X)[:, 1]
    pred = probs >= thr

    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    print(f"Test rows: {len(y)} | fraud: {y.sum()} ({y.mean():.3%})")
    print(f"PR-AUC:              {average_precision_score(y, probs):.4f}")
    print(f"Recall @ 1% FPR:     {recall_at_fpr(y, probs, 0.01):.3f}")
    print(f"At threshold {thr:.2f}:  caught={tp}  missed={fn}  false alarms={fp}  (precision {tp / max(tp + fp, 1):.2f})")

    p, r, _ = precision_recall_curve(y, probs)
    plt.figure(figsize=(5, 4)); plt.plot(r, p); plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title("Precision-Recall (test)"); plt.tight_layout(); plt.savefig("reports/pr_curve.png", dpi=150); plt.close()

    sample = X.sample(min(2000, len(X)), random_state=0)
    sv = shap.TreeExplainer(model).shap_values(sample)
    sv = sv[1] if isinstance(sv, list) else sv
    shap.summary_plot(sv, sample, show=False)
    plt.tight_layout(); plt.savefig("reports/shap_summary.png", dpi=150); plt.close()
    print("Saved reports/pr_curve.png and reports/shap_summary.png")


if __name__ == "__main__":
    main()
