# Fraud Detection: Model, API, and Live Demo

Detects fraudulent card transactions with a LightGBM model, serves scores (with SHAP reason codes) through a FastAPI endpoint, and demos the whole thing as a live transaction stream in Streamlit.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/train.py         # trains on the past, validates on the future, picks a cost-optimal threshold
python src/evaluate.py      # honest test-set metrics + reports/pr_curve.png and reports/shap_summary.png
pytest                      # sanity tests (chronological split, threshold logic)

uvicorn api.main:app --reload        # API at http://127.0.0.1:8000/docs
streamlit run demo/app.py            # live demo
```

## Data

If `data/creditcard.csv` is missing, the code generates a synthetic dataset with the same schema (`Time`, `V1`..`V28`, `Amount`, `Class`) so everything runs out of the box. **For real results**, download the Kaggle "Credit Card Fraud Detection" dataset and place it at `data/creditcard.csv`. Delete any generated file first.

## Design choices

- **Time-based split:** train on earlier transactions, test on later ones, like production.
- **PR-AUC and recall at 1% FPR**, not accuracy (fraud is well under 1% of transactions).
- **Cost-based threshold:** assumes a missed fraud costs $100 and a review costs $5 (edit `COST_FN`/`COST_FP` in `src/train.py`).
- **Explainability:** the API returns the top 3 SHAP features behind each score.

## Layout

```
src/        data loading, training, evaluation, synthetic data generator
api/        FastAPI scoring service (POST /score, GET /health)
demo/       Streamlit live-stream demo with threshold slider
tests/      pytest checks
Dockerfile  container for the API (run train.py first so models/fraud.joblib exists)
```

## Next steps

- Move to IEEE-CIS or PaySim and add engineered velocity features (transactions per card in the last hour, new device, distance from usual location).
- Add drift monitoring and scheduled retraining; run new models in shadow mode first.
- Try graph features to link fraud rings.
