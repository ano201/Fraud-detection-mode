import numpy as np
import pandas as pd
import streamlit as st

# Jodi apnar project-e detector.py thake, tahole nicher import-gulo use korte paren;
# na thakle fallback helper-gulo nijer moto kaj korbe.
try:
    from detector import evaluate_transaction, load_bundle  # type: ignore
    HAS_DETECTOR = True
except Exception:
    HAS_DETECTOR = False


PRESETS = {
    "Fraud-like: account emptied": {
        "type": "TRANSFER",
        "amount": 5000.0,
        "oldbalanceOrg": 5000.0,
        "newbalanceOrig": 0.0,
        "oldbalanceDest": 1200.0,
        "newbalanceDest": 6200.0,
    },
    "Normal payment": {
        "type": "PAYMENT",
        "amount": 1200.0,
        "oldbalanceOrg": 10000.0,
        "newbalanceOrig": 8800.0,
        "oldbalanceDest": 0.0,
        "newbalanceDest": 0.0,
    },
}

TX_TYPES = ["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT"]


def init_state() -> None:
    defaults = PRESETS["Fraud-like: account emptied"]
    for key, val in defaults.items():
        st.session_state.setdefault(f"tx_{key}", val)
    st.session_state.setdefault("auto_calc_sender_after", True)
    st.session_state.setdefault("active_preset", "Fraud-like: account emptied")


def apply_preset(preset_name: str) -> None:
    preset = PRESETS[preset_name]
    for key, val in preset.items():
        st.session_state[f"tx_{key}"] = val
    st.session_state["active_preset"] = preset_name


def sync_sender_after() -> None:
    if st.session_state.get("auto_calc_sender_after", True):
        before_bal = float(st.session_state.get("tx_oldbalanceOrg", 0.0))
        amt = float(st.session_state.get("tx_amount", 0.0))
        updated_after = max(0.0, before_bal - amt)
        st.session_state["tx_newbalanceOrig"] = round(updated_after, 2)


def run_rule_check(
    tx_type: str,
    amount: float,
    oldbalance_org: float,
    newbalance_orig: float,
) -> dict[str, bool]:
    is_target_type = tx_type in {"TRANSFER", "CASH_OUT"}
    has_sender_balance = oldbalance_org > 0.0
    amount_matches_before = bool(np.isclose(amount, oldbalance_org, rtol=1e-5, atol=1e-2))
    sender_emptied = bool(np.isclose(newbalance_orig, 0.0, rtol=0.0, atol=1e-6))
    triggered = is_target_type and has_sender_balance and amount_matches_before and sender_emptied
    return {
        "is_target_type": is_target_type,
        "has_sender_balance": has_sender_balance,
        "amount_matches_before": amount_matches_before,
        "sender_emptied": sender_emptied,
        "triggered": triggered,
    }


def fallback_ml_probability(tx_type: str, amount: float, oldbalance_org: float, newbalance_orig: float) -> float:
    if tx_type not in {"TRANSFER", "CASH_OUT"}:
        return 0.0
    ratio = amount / max(oldbalance_org, 1.0)
    emptied_bonus = 0.45 if np.isclose(newbalance_orig, 0.0, atol=1e-6) else 0.0
    prob = min(0.99, max(0.0, 0.35 * min(ratio, 1.5) + emptied_bonus))
    return round(float(prob), 4)


def score_row(
    row: dict,
    method: str,
    threshold: float,
    bundle: object = None,
) -> tuple[str, float, dict[str, bool]]:
    tx_type = str(row["type"])
    amount = float(row["amount"])
    old_org = float(row["oldbalanceOrg"])
    new_org = float(row["newbalanceOrig"])

    rules = run_rule_check(tx_type, amount, old_org, new_org)

    if HAS_DETECTOR and bundle is not None:
        result = evaluate_transaction(bundle, row, threshold=threshold)
        prob = round(float(result.get("fraud_probability", 0.0)), 4)
        rule_hit = bool(result.get("rule_triggered", rules["triggered"]))
    else:
        prob = fallback_ml_probability(tx_type, amount, old_org, new_org)
        rule_hit = rules["triggered"]

    ml_hit = prob >= threshold

    if method == "Rule":
        is_flagged = rule_hit
    elif method == "ML model":
        is_flagged = ml_hit
    else:
        is_flagged = rule_hit or ml_hit

    verdict = "Flagged (Suspicious)" if is_flagged else "Looks normal"
    return verdict, prob, rules


def main() -> None:
    st.set_page_config(page_title="Transaction Fraud Checker", layout="wide")
    init_state()

    bundle = None
    if HAS_DETECTOR:
        try:
            bundle = load_bundle()
        except Exception as exc:
            st.sidebar.warning(f"Model bundle load issue: {exc}")

    with st.sidebar:
        st.header("Settings")
        method = st.radio(
            "Detection method",
            options=["Both", "Rule", "ML model"],
            index=0,
            key="detection_method",
        )
        threshold = st.slider(
            "ML probability threshold",
            min_value=0.05,
            max_value=0.95,
            value=0.50,
            step=0.05,
            key="ml_threshold",
        )
        st.caption("Rule triggers on TRANSFER or CASH_OUT when sender balance is emptied to 0.")

    st.title("Transaction Fraud Checker")
    tab_single, tab_csv = st.tabs(["Check one transaction", "Check a CSV file"])

    with tab_single:
        col_p1, col_p2, col_p3 = st.columns([1, 1, 2])
        with col_p1:
            st.button(
                "Load Fraud Preset",
                on_click=apply_preset,
                args=("Fraud-like: account emptied",),
                use_container_width=True,
            )
        with col_p2:
            st.button(
                "Load Normal Preset",
                on_click=apply_preset,
                args=("Normal payment",),
                use_container_width=True,
            )
        with col_p3:
            st.checkbox(
                "Auto-update Sender balance after when Amount or Before changes",
                key="auto_calc_sender_after",
                on_change=sync_sender_after,
            )

        left, right = st.columns([1.15, 1])

        with left:
            st.subheader("Transaction inputs")
            tx_type = st.selectbox("Type", options=TX_TYPES, key="tx_type")
            amount = st.number_input(
                "Amount",
                min_value=0.0,
                step=100.0,
                key="tx_amount",
                on_change=sync_sender_after,
            )
            oldbalance_org = st.number_input(
                "Sender balance before",
                min_value=0.0,
                step=100.0,
                key="tx_oldbalanceOrg",
                on_change=sync_sender_after,
            )
            newbalance_orig = st.number_input(
                "Sender balance after",
                min_value=0.0,
                step=100.0,
                key="tx_newbalanceOrig",
            )
            oldbalance_dest = st.number_input(
                "Receiver balance before",
                min_value=0.0,
                step=100.0,
                key="tx_oldbalanceDest",
            )
            newbalance_dest = st.number_input(
                "Receiver balance after",
                min_value=0.0,
                step=100.0,
                key="tx_newbalanceDest",
            )

        tx_payload = {
            "type": tx_type,
            "amount": float(amount),
            "oldbalanceOrg": float(oldbalance_org),
            "newbalanceOrig": float(newbalance_orig),
            "oldbalanceDest": float(oldbalance_dest),
            "newbalanceDest": float(newbalance_dest),
        }

        verdict, prob, rules = score_row(tx_payload, method=method, threshold=threshold, bundle=bundle)

        with right:
            st.subheader("Result")
            if "Flagged" in verdict:
                st.error(f"Verdict: {verdict}")
            else:
                st.success(f"Verdict: {verdict}")

            m1, m2 = st.columns(2)
            m1.metric("ML fraud probability", f"{prob * 100:.2f}%")
            m2.metric("Rule triggered", "Yes" if rules["triggered"] else "No")

            st.markdown("**Rule breakdown**")
            st.write(f"- {'✅' if rules['is_target_type'] else '❌'} Type is TRANSFER or CASH_OUT")
            st.write(f"- {'✅' if rules['has_sender_balance'] else '❌'} Sender balance before is greater than 0")
            st.write(f"- {'✅' if rules['amount_matches_before'] else '❌'} Amount matches sender balance before")
            st.write(f"- {'✅' if rules['sender_emptied'] else '❌'} Sender balance after is 0")

    with tab_csv:
        st.subheader("Batch CSV check")
        uploaded = st.file_uploader("Upload CSV", type=["csv"])
        required_cols = {"type", "amount", "oldbalanceOrg", "newbalanceOrig"}
        if uploaded is not None:
            df = pd.read_csv(uploaded)
            missing = required_cols - set(df.columns)
            if missing:
                st.error(f"Missing required columns: {', '.join(sorted(missing))}")
            else:
                verdicts = []
                probs = []
                rule_hits = []
                for _, r in df.iterrows():
                    v, p, rl = score_row(r.to_dict(), method=method, threshold=threshold, bundle=bundle)
                    verdicts.append(v)
                    probs.append(p)
                    rule_hits.append(rl["triggered"])
                out_df = df.copy()
                out_df["rule_triggered"] = rule_hits
                out_df["ml_probability"] = probs
                out_df["verdict"] = verdicts
                st.dataframe(out_df, use_container_width=True)


if __name__ == "__main__":
    main()
