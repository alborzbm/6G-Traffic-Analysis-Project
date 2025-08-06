# src/data_loader.py

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def load_and_prepare_lstm_data(file_path, validation_split=0.2):
    """Loads and prepares the dataset for the SP-LSTM model."""
    print("Loading and preparing data...")
    data = pd.read_csv(file_path)

    features = ["Link_ID", "Time", "Moving_Average_throughput", "Instantaneous_throughput", "Time_average_throughput"]
    target = "Moving_Average_throughput"

    X = data[features].values
    y = data[target].values

    scaler = MinMaxScaler()
    X_normalized = scaler.fit_transform(X)

    train_size = int((1 - validation_split) * len(X_normalized))
    X_train, X_test = X_normalized[:train_size], X_normalized[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]

    # Reshape for LSTM: [samples, timesteps, features]
    X_train = X_train.reshape((X_train.shape[0], 1, X_train.shape[1]))
    X_test = X_test.reshape((X_test.shape[0], 1, X_test.shape[1]))

    print(f"Data prepared: {len(X_train)} training samples, {len(X_test)} testing samples.")
    return X_train, X_test, y_train, y_test, data, train_size