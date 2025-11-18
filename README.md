📈 LSTM Future Price Predictor

This project uses a Long Short-Term Memory (LSTM) deep learning model to predict future stock prices based on historical market data.
It fetches stock data using Yahoo Finance, preprocesses it, trains an LSTM model, and predicts the next closing price.

🚀 Features

Predicts next-day stock price

Uses 60 previous days of closing prices

LSTM deep learning model

Downloads real stock data (AAPL by default)

Easy to train and run

Clean and professional project structure

🛠️ Technologies Used

Python

TensorFlow / Keras

NumPy & Pandas

Matplotlib

scikit-learn

yfinance API

📁 Project Structure
LSTM-Future-Price-Predictor/
│── train_model.py        # Train the LSTM model
│── app.py                # Predict next stock price
│── requirements.txt      # Dependencies
│── README.md             # Documentation
│── data/
│── models/

📦 Installation
1️⃣ Install dependencies
pip install -r requirements.txt

2️⃣ Train the model
python train_model.py

3️⃣ Predict next day’s stock price
python app.py
