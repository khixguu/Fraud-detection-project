import joblib
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

art = joblib.load("models/fraud.joblib")
model, threshold, features = art["model"], art["threshold"], art["features"]
explainer = shap.TreeExplainer(model)

app = FastAPI(title="Fraud Scoring API")


class Txn(BaseModel):
    features: dict[str, float]


@app.get("/health")
def health():
    return {"status": "ok", "threshold": threshold}


@app.post("/score")
def score(txn: Txn):
    missing = [f for f in features if f not in txn.features]
    if missing:
        raise HTTPException(422, f"Missing features: {missing[:5]}{'...' if len(missing) > 5 else ''}")

    X = pd.DataFrame([txn.features])[features]
    p = float(model.predict_proba(X)[0, 1])
    sv = explainer.shap_values(X)
    sv = sv[1][0] if isinstance(sv, list) else sv[0]
    top = sorted(zip(features, sv), key=lambda kv: abs(kv[1]), reverse=True)[:3]
    return {
        "fraud_probability": round(p, 4),
        "decision": "review" if p >= threshold else "approve",
        "reasons": [{"feature": f, "impact": round(float(v), 4)} for f, v in top],
    }
