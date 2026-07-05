import pickle

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fraud_model import HybridFraudModel


FEATURE_COLUMNS = [
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]

TYPE_MAP = {
    "PAYMENT": 0,
    "TRANSFER": 1,
    "CASH_OUT": 2,
    "DEBIT": 3,
    "CASH_IN": 4,
}

LEGIT_SAMPLE_SIZE = 100_000


data = pd.read_csv("paysim.csv")
data = data[FEATURE_COLUMNS + ["isFraud"]]
data["type"] = data["type"].map(TYPE_MAP)
data.fillna(0, inplace=True)

fraud_rows = data[data["isFraud"] == 1]
legit_rows = data[data["isFraud"] == 0].sample(
    n=min(LEGIT_SAMPLE_SIZE, int((data["isFraud"] == 0).sum())),
    random_state=42,
)
training_data = pd.concat([fraud_rows, legit_rows]).sample(frac=1, random_state=42)

X = training_data.drop("isFraud", axis=1)
y = training_data["isFraud"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

base_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000, class_weight="balanced"),
)
base_model.fit(X_train, y_train)

hybrid_model = HybridFraudModel(base_model)

y_pred = hybrid_model.predict(X_test)
print("\nModel Evaluation Report:")
print(classification_report(y_test, y_pred))

with open("fraud_model.pkl", "wb") as file:
    pickle.dump(hybrid_model, file)

print("\nHybrid fraud model trained and saved as fraud_model.pkl")
