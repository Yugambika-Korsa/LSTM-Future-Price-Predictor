import numpy as np
import pandas as pd
import yfinance as yf
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

# -----------------------------
# LOAD MODEL
# -----------------------------
model = load_model("models/lstm_model.h5")

# -----------------------------
# DOWNLOAD LATEST STOCK DATA
# -----------------------------
stock_name = "AAPL"   # change as needed
data = yf.download(stock_name, start="2015-01-01", end="2025-01-01")
df = data["Close"].values.reshape(-1, 1)

scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(df)

# Create last 60 days input
last_60 = scaled_data[-60:]
X_input = np.array(last_60).reshape(1, 60, 1)

# -----------------------------
# PREDICT
# -----------------------------
pred_scaled = model.predict(X_input)
prediction = scaler.inverse_transform(pred_scaled)[0][0]

print(f"📈 Predicted next closing price for {stock_name}: ${prediction:.2f}")
