"""Fraud detection logic used by the Streamlit app (no Streamlit code in here)."""
import numpy as np
import pandas as pd

RISKY_TYPES = ["TRANSFER", "CASH_OUT"]          # fraud only occurs in these two types
ALL_TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]
RULE_COLS = ["type", "amount", "oldbalanceOrg", "newbalanceOrig"]
MODEL_COLS = RULE_COLS + ["oldbalanceDest", "newbalanceDest"]


def rule_checks(d: pd.DataFrame) -> pd.DataFrame:
    """The four conditions of the rule, one boolean column each."""
    return pd.DataFrame({
        "type is TRANSFER or CASH_OUT": d["type"].isin(RISKY_TYPES),
        "sender had money (old balance > 0)": d["oldbalanceOrg"] > 0,
        "amount equals the sender's whole balance": np.isclose(d["amount"], d["oldbalanceOrg"]),
        "sender is left with 0": d["newbalanceOrig"] == 0,
    }, index=d.index)


def rule_flag(d: pd.DataFrame) -> np.ndarray:
    """True where all four rule conditions hold."""
    return rule_checks(d).all(axis=1).to_numpy()


def build_features(d: pd.DataFrame) -> pd.DataFrame:
    """The same 10 features that were used to train the model in the notebook."""
    return pd.DataFrame({
        "is_transfer": (d["type"] == "TRANSFER").astype(int),
        "amount": d["amount"],
        "oldbalanceOrg": d["oldbalanceOrg"],
        "newbalanceOrig": d["newbalanceOrig"],
        "oldbalanceDest": d["oldbalanceDest"],
        "newbalanceDest": d["newbalanceDest"],
        "errorBalanceOrig": (d["oldbalanceOrg"] - d["amount"] - d["newbalanceOrig"]).round(2),
        "errorBalanceDest": (d["oldbalanceDest"] + d["amount"] - d["newbalanceDest"]).round(2),
        "amt_over_oldbalOrg": (d["amount"] / (d["oldbalanceOrg"] + 1)).clip(upper=10),
        "dest_zero_before": (d["oldbalanceDest"] == 0).astype(int),
    }, index=d.index)


def model_probability(d: pd.DataFrame, bundle: dict) -> np.ndarray:
    """Fraud probability from the trained model. Types other than TRANSFER/CASH_OUT get 0."""
    prob = np.zeros(len(d))
    mask = d["type"].isin(RISKY_TYPES).to_numpy()
    if mask.any():
        feats = build_features(d[mask])[bundle["features"]]
        prob[mask] = bundle["model"].predict_proba(feats)[:, 1]
    return prob
