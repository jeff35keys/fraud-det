import pandas as pd


FRAUD_TYPES = {1, 2}


class HybridFraudModel:
    def __init__(self, base_model):
        self.base_model = base_model

    def _prepare_features(self, X):
        if isinstance(X, pd.DataFrame):
            features = X.copy()
        else:
            features = pd.DataFrame(
                X,
                columns=[
                    "type",
                    "amount",
                    "oldbalanceOrg",
                    "newbalanceOrig",
                    "oldbalanceDest",
                    "newbalanceDest",
                ],
            )

        features = features.copy()
        features = features.astype({"type": float})
        features["amount"] = features["amount"].fillna(0.0)
        features["oldbalanceOrg"] = features["oldbalanceOrg"].fillna(0.0)
        features["newbalanceOrig"] = features["newbalanceOrig"].fillna(0.0)
        features["oldbalanceDest"] = features["oldbalanceDest"].fillna(0.0)
        features["newbalanceDest"] = features["newbalanceDest"].fillna(0.0)
        return features

    def _heuristic_fraud_score(self, row):
        score = 0.0
        transaction_type = row.get("type", 0)
        amount = float(row.get("amount", 0.0))
        old_balance_org = float(row.get("oldbalanceOrg", 0.0))
        new_balance_org = float(row.get("newbalanceOrig", 0.0))
        old_balance_dest = float(row.get("oldbalanceDest", 0.0))
        new_balance_dest = float(row.get("newbalanceDest", 0.0))

        if transaction_type in FRAUD_TYPES:
            score += 0.18

        if transaction_type in FRAUD_TYPES and amount > 0 and old_balance_org >= amount and abs(new_balance_org) <= 1e-9:
            score += 0.35

        if transaction_type in FRAUD_TYPES and amount > 0 and abs(old_balance_org - amount) <= 1e-6 and abs(new_balance_org) <= 1e-9:
            score += 0.30

        if transaction_type in FRAUD_TYPES and old_balance_dest <= 1e-9 and new_balance_dest >= amount:
            score += 0.25

        if transaction_type in FRAUD_TYPES and abs((old_balance_org - amount) - new_balance_org) <= 1e-6:
            score += 0.10

        if transaction_type in FRAUD_TYPES and abs((old_balance_dest + amount) - new_balance_dest) <= 1e-6:
            score += 0.10

        if transaction_type in FRAUD_TYPES and amount >= 10000:
            score += 0.08

        if transaction_type in FRAUD_TYPES and amount >= 50000:
            score += 0.12

        return min(score, 0.95)

    def predict_proba(self, X):
        features = self._prepare_features(X)
        base_probs = self.base_model.predict_proba(features)
        adjusted_probs = base_probs.copy()

        for position, (_, row) in enumerate(features.iterrows()):
            fraud_score = self._heuristic_fraud_score(row)
            transaction_type = row.get("type", 0)
            if transaction_type not in FRAUD_TYPES:
                adjusted_probs[position, 1] = min(base_probs[position, 1], 0.20)
            else:
                adjusted_probs[position, 1] = min(0.999, max(base_probs[position, 1], fraud_score))
            adjusted_probs[position, 0] = 1 - adjusted_probs[position, 1]

        return adjusted_probs

    def predict(self, X):
        probs = self.predict_proba(X)
        return (probs[:, 1] >= 0.5).astype(int)
