import joblib
import lightgbm as lgb
import numpy as np
from sklearn.metrics import average_precision_score

from data import feature_cols, load_split, TARGET

# Business assumptions: a missed fraud costs far more than a manual review.
COST_FN, COST_FP = 100, 5


def pick_threshold(y_true, probs, cost_fn=COST_FN, cost_fp=COST_FP):
    thresholds = np.linspace(0.01, 0.99, 99)
    costs = [
        ((probs < t) & (y_true == 1)).sum() * cost_fn + ((probs >= t) & (y_true == 0)).sum() * cost_fp
        for t in thresholds
    ]
    return float(thresholds[int(np.argmin(costs))])


def main():
    train, val, _ = load_split()
    feats = feature_cols(train)
    X_tr, y_tr = train[feats], train[TARGET]
    X_va, y_va = val[feats], val[TARGET]

    model = lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        scale_pos_weight=(y_tr == 0).sum() / max((y_tr == 1).sum(), 1),
        random_state=42,
        verbose=-1,
    )
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_va, y_va)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )

    probs = model.predict_proba(X_va)[:, 1]
    threshold = pick_threshold(y_va.to_numpy(), probs)
    print(f"Validation PR-AUC: {average_precision_score(y_va, probs):.4f} | cost-optimal threshold: {threshold:.2f}")

    joblib.dump({"model": model, "threshold": threshold, "features": feats}, "models/fraud.joblib")
    print("Saved models/fraud.joblib")


if __name__ == "__main__":
    main()
