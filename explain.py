import shap
import xgboost as xgb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

FEATURES = ['amount', 'time_since_last_transaction', 'transaction_hour', 'is_international', 
            'previous_transaction_amount', 'is_home_city', 'is_preferred_device']

# Load JSON model (No scaler needed)
print("Loading model...")
model = xgb.XGBClassifier()
model.load_model('fraud_model.json')

df = pd.read_csv('transactions.csv')
sample = df.sample(500, random_state=42)
X_sample = sample[FEATURES] # Keep as DataFrame, not array

print("Creating SHAP explainer...")
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_sample)

plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_sample, show=False)
plt.savefig('shap_summary.png', bbox_inches='tight')
plt.close()

print("✅ SHAP analysis complete!")