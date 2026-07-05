import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from fraud_model import HybridFraudModel

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Fraud Detection App",
    page_icon="💳",
    layout="centered",
)

st.markdown(
    """
    <style>
    body { background-color: #f8f9fb; }
    .main { background-color: #f8f9fb; }
    .block-container { padding-top: 2rem; }
    .stButton>button {
        width: 100%;
        background-color: #2563eb;
        color: white;
        border-radius: 8px;
        padding: 0.6rem;
        font-size: 16px;
    }
    .stButton>button:hover { background-color: #1d4ed8; }
    </style>
    """,
    unsafe_allow_html=True,
)

model_path = BASE_DIR / "fraud_model.pkl"
if not model_path.exists():
    st.error("Missing model file: fraud_model.pkl. Please train the model or place the file in the project folder.")
    st.stop()
with open(model_path, "rb") as file:
    model = pickle.load(file)

if isinstance(model, dict):
    model = model.get("model")

if not hasattr(model, "predict") or not hasattr(model, "predict_proba"):
    raise TypeError("The loaded model does not expose the required predict/predict_proba methods.")

if not isinstance(model, HybridFraudModel):
    try:
        model = HybridFraudModel(model)
    except Exception:
        pass

analysis_path = BASE_DIR / "analysis_summary.json"
if not analysis_path.exists():
    st.error("Missing analysis_summary.json. Please generate it in the project folder.")
    st.stop()
with open(analysis_path, "r") as file:
    analysis = json.load(file)


def style_light_chart(fig, ax):
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.grid(False)
    ax.set_title(ax.get_title(), color="black")
    ax.tick_params(colors="black")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cccccc")
    ax.spines["bottom"].set_color("#cccccc")
    for label in [ax.get_xlabel(), ax.get_ylabel()]:
        if label:
            ax.set_xlabel(ax.get_xlabel(), color="black")
            ax.set_ylabel(ax.get_ylabel(), color="black")
    for text in ax.get_xticklabels() + ax.get_yticklabels():
        text.set_color("black")


def reset_form_state():
    st.session_state["transaction_type"] = "PAYMENT"
    st.session_state["amount"] = 0.0
    st.session_state["oldbalance_org"] = 0.0
    st.session_state["newbalance_org"] = 0.0
    st.session_state["oldbalance_dest"] = 0.0
    st.session_state["newbalance_dest"] = 0.0


def build_prediction_summary(transaction_type, amount, oldbalance_org, newbalance_org, oldbalance_dest, newbalance_dest, prediction_value, probability):
    result_label = "Fraudulent" if prediction_value == 1 else "Legitimate"
    return pd.DataFrame(
        [
            {
                "Transaction Type": transaction_type,
                "Amount": f"{amount:.2f}",
                "Old Balance (Sender)": f"{oldbalance_org:.2f}",
                "New Balance (Sender)": f"{newbalance_org:.2f}",
                "Old Balance (Receiver)": f"{oldbalance_dest:.2f}",
                "New Balance (Receiver)": f"{newbalance_dest:.2f}",
                "Prediction": result_label,
                "Confidence": f"{probability:.2f}%",
            }
        ]
    )


def render_prediction_page():
    st.title("Fraud Detection Prediction App")
    st.caption("Enter transaction details and click Predict")
    st.divider()

    if "prediction_history" not in st.session_state:
        st.session_state.prediction_history = []

    with st.form("fraud_form"):
        transaction_type = st.selectbox(
            "Transaction Type",
            ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"],
            key="transaction_type",
        )
        amount = st.number_input(
            "Amount",
            min_value=0.0,
            value=st.session_state.get("amount", 0.0),
            step=100.0,
            key="amount",
        )
        oldbalance_org = st.number_input(
            "Old Balance (Sender)",
            min_value=0.0,
            value=st.session_state.get("oldbalance_org", 0.0),
            step=500.0,
            key="oldbalance_org",
        )
        newbalance_org = st.number_input(
            "New Balance (Sender)",
            min_value=0.0,
            value=st.session_state.get("newbalance_org", 0.0),
            step=500.0,
            key="newbalance_org",
        )
        oldbalance_dest = st.number_input(
            "Old Balance (Receiver)",
            min_value=0.0,
            value=st.session_state.get("oldbalance_dest", 0.0),
            step=500.0,
            key="oldbalance_dest",
        )
        newbalance_dest = st.number_input(
            "New Balance (Receiver)",
            min_value=0.0,
            value=st.session_state.get("newbalance_dest", 0.0),
            step=500.0,
            key="newbalance_dest",
        )
        col_submit, col_reset = st.columns(2)
        with col_submit:
            submit = st.form_submit_button("Predict")
        with col_reset:
            reset = st.form_submit_button("Reset")

    if reset:
        reset_form_state()
        st.rerun()

    if submit:
        type_map = {
            "PAYMENT": 0,
            "TRANSFER": 1,
            "CASH_OUT": 2,
            "DEBIT": 3,
            "CASH_IN": 4,
        }
        input_data = pd.DataFrame(
            [[
                type_map[transaction_type],
                amount,
                oldbalance_org,
                newbalance_org,
                oldbalance_dest,
                newbalance_dest,
            ]],
            columns=[
                "type",
                "amount",
                "oldbalanceOrg",
                "newbalanceOrig",
                "oldbalanceDest",
                "newbalanceDest",
            ],
        )
        prediction = model.predict(input_data)
        probability = model.predict_proba(input_data)[0][1] * 100
        display_confidence = probability if prediction[0] == 1 else 100 - probability

        st.divider()
        if prediction[0] == 1:
            st.error(f"🚨 Fraudulent Transaction Detected\n\nConfidence: **{probability:.2f}%**")
        else:
            st.success(f"✅ Legitimate Transaction\n\nConfidence: **{100 - probability:.2f}%**")

        st.subheader("Prediction Summary")
        summary_df = build_prediction_summary(
            transaction_type,
            amount,
            oldbalance_org,
            newbalance_org,
            oldbalance_dest,
            newbalance_dest,
            int(prediction[0]),
            display_confidence,
        )
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

        st.session_state.prediction_history.append(summary_df.iloc[0].to_dict())

        if st.session_state.prediction_history:
            st.subheader("Prediction History")
            history_df = pd.DataFrame(st.session_state.prediction_history)
            st.dataframe(history_df, use_container_width=True, hide_index=True)


def render_analysis_page():
    st.title("📊 Fraud Analysis Dashboard")
    st.caption("Summary of your submitted predictions")
    st.divider()

    history = st.session_state.get("prediction_history", [])
    if not history:
        st.info("No predictions yet. Submit a prediction from the Prediction page to build your personal analysis.")
        return

    history_df = pd.DataFrame(history)
    st.subheader("Your Prediction History")
    st.dataframe(history_df, use_container_width=True, hide_index=True)

    labels = ["Legitimate", "Fraudulent"]
    counts = [
        int((history_df["Prediction"] == "Legitimate").sum()),
        int((history_df["Prediction"] == "Fraudulent").sum()),
    ]

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Legitimate vs Fraudulent Count")
        fig1, ax1 = plt.subplots(figsize=(5.5, 3.8))
        ax1.bar(labels, counts, color=["#2ecc71", "#e74c3c"])
        ax1.set_ylabel("Number of Predictions")
        style_light_chart(fig1, ax1)
        st.pyplot(fig1)

    with col2:
        st.subheader("Legitimate vs Fraudulent Proportion")
        fig2, ax2 = plt.subplots(figsize=(5.5, 3.8))
        ax2.pie(
            counts,
            labels=labels,
            autopct="%1.2f%%",
            colors=["#2ecc71", "#e74c3c"],
            textprops={"color": "black"},
        )
        style_light_chart(fig2, ax2)
        st.pyplot(fig2)

    st.subheader("Fraudulent Predictions by Transaction Type")
    fraud_by_type = history_df[history_df["Prediction"] == "Fraudulent"]["Transaction Type"].value_counts()
    if fraud_by_type.empty:
        st.info("No fraudulent predictions yet.")
    else:
        fig3, ax3 = plt.subplots(figsize=(8, 4))
        ax3.bar(fraud_by_type.index, fraud_by_type.values, color="#e74c3c")
        ax3.set_ylabel("Number of Fraudulent Predictions")
        ax3.set_xlabel("Transaction Type")
        style_light_chart(fig3, ax3)
        st.pyplot(fig3)


page = st.sidebar.radio("Navigation", ["Prediction", "Analysis"])
if page == "Analysis":
    render_analysis_page()
else:
    render_prediction_page()
