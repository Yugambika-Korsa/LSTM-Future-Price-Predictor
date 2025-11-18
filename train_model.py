import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Dropout
import os

# -----------------------------
# DOWNLOAD STOCK DATA
# -----------------------------
stock_name = "AAPL"  # you can change to: TSLA, RELIANCE.NS, BTC-USD, etc.
data = yf.download(stock_name, start="2015-01-01", end="2024-01-01")

os.makedirs("data", exist_ok=True)
data.to_csv("data/stock.csv")

# -----------------------------
# PREPROCESSING
# -----------------------------
df = data["Close"].values.reshape(-1, 1)

scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(df)

train_size = int(len(scaled_data) * 0.8)
train_data = scaled_data[:train_size]
test_data = scaled_data[train_size:]

# Create dataset (60 timesteps)
def create_dataset(data):
    X, y = [], []
    for i in range(60, len(data)):
        X.append(data[i-60:i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)

X_train, y_train = create_dataset(train_data)
X_test, y_test = create_dataset(test_data)

X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

# -----------------------------
# LSTM MODEL
# -----------------------------
model = Sequential([
    LSTM(50, return_sequences=True, input_shape=(60, 1)),
    Dropout(0.2),
    LSTM(50, return_sequences=False),
    Dropout(0.2),
    Dense(25),
    Dense(1)
])

model.compile(optimizer='adam', loss='mean_squared_error')
model.summary()

# -----------------------------
# TRAIN MODEL
# -----------------------------
model.fit(X_train, y_train, epochs=20, batch_size=32)

os.makedirs("models", exist_ok=True)
model.save("models/lstm_model.h5")

print("Model Saved Successfully!")
