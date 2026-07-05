import pickle
import pandas as pd

with open('fraud_model.pkl', 'rb') as f:
    model = pickle.load(f)

sample = pd.DataFrame(
    [[2, 10000, 10000, 0, 0, 10000]],
    columns=['type', 'amount', 'oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest']
)

print('prediction:', model.predict(sample)[0])
print('probability:', model.predict_proba(sample)[0][1])
