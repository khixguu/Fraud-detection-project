import sys
import time

import joblib
import pandas as pd
import streamlit as st

sys.path.append("src")
from data import load_split, TARGET  # noqa: E402

st.set_page_config(page_title="Fraud Detection Demo", layout="wide")
st.title("Real-Time Fraud Detection Demo")
st.caption("Replays held-out, future transactions the model never saw during training.")


@st.cache_resource
def load_everything():
    art = joblib.load("models/fraud.joblib")
    _, _, test = load_split()
    feats = art["features"]
    # Fraud from the test set plus a slice of normal traffic, shuffled into a stream.
    fraud = test[test[TARGET] == 1].head(20)
    normal = test[test[TARGET] == 0].head(400)
    stream = pd.concat([fraud, normal]).sample(frac=1, random_state=1).reset_index(drop=True)
    stream["score"] = art["model"].predict_proba(stream[feats])[:, 1]
    return stream, art["threshold"]


stream, default_thr = load_everything()
thr = st.sidebar.slider("Decision threshold", 0.01, 0.99, float(default_thr))
delay = st.sidebar.slider("Seconds per transaction", 0.0, 0.5, 0.05)
COST_FN, COST_FP = 100, 5

cols = st.columns(4)
slots = [c.empty() for c in cols]
table = st.empty()

if st.button("Start stream", type="primary"):
    caught = missed = false_alarms = 0
    rows = []
    for _, r in stream.iterrows():
        flagged, actual = r.score >= thr, r[TARGET] == 1
        caught += int(flagged and actual)
        missed += int((not flagged) and actual)
        false_alarms += int(flagged and not actual)
        rows.insert(0, {
            "Amount": f"${r.Amount:,.2f}",
            "Fraud score": round(float(r.score), 3),
            "Decision": "REVIEW" if flagged else "approve",
            "Actually fraud": "YES" if actual else "",
        })
        slots[0].metric("Fraud caught", caught)
        slots[1].metric("Fraud missed", missed)
        slots[2].metric("False alarms", false_alarms)
        slots[3].metric("Estimated cost", f"${missed * COST_FN + false_alarms * COST_FP:,}")
        table.dataframe(pd.DataFrame(rows[:12]), use_container_width=True, hide_index=True)
        time.sleep(delay)
