import pickle
from pathlib import Path

import pandas as pd


def test_model_can_be_loaded():
    model_path = Path(__file__).resolve().parents[1] / "fraud_model.pkl"
    assert model_path.exists(), "fraud_model.pkl must exist before loading"

    with model_path.open("rb") as handle:
        model = pickle.load(handle)

    sample = pd.DataFrame(
        [[2, 10000, 10000, 0, 0, 10000]],
        columns=["type", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"],
    )

    prediction = model.predict(sample)
    assert prediction.shape[0] == 1


def test_model_detects_sender_drained_fraud_patterns():
    model_path = Path(__file__).resolve().parents[1] / "fraud_model.pkl"
    with model_path.open("rb") as handle:
        model = pickle.load(handle)

    samples = pd.DataFrame(
        [
            [2, 10000, 10000, 0, 0, 10000],
            [1, 50000, 50000, 0, 0, 50000],
            [1, 181, 181, 0, 0, 0],
        ],
        columns=["type", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"],
    )

    assert model.predict(samples).tolist() == [1, 1, 1]


def test_model_keeps_non_fraud_transaction_types_legitimate():
    model_path = Path(__file__).resolve().parents[1] / "fraud_model.pkl"
    with model_path.open("rb") as handle:
        model = pickle.load(handle)

    samples = pd.DataFrame(
        [
            [0, 120, 500, 380, 0, 0],
            [4, 2500, 1000, 3500, 5000, 2500],
        ],
        columns=["type", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"],
    )

    assert model.predict(samples).tolist() == [0, 0]
