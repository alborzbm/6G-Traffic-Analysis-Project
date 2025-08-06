# train_lstm_simple.py - Simplified version without TensorFlow

import os
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

import config
from src.data_loader import load_and_prepare_lstm_data
from src.visualization import plot_prediction_results

def train_and_evaluate_simple():
    """Simplified training function using Random Forest instead of SP-LSTM."""
    if not os.path.exists(config.ARTIFACTS_DIR):
        os.makedirs(config.ARTIFACTS_DIR)

    # 1. Load Data
    print("Loading and preparing data...")
    data = pd.read_csv(config.DATA_FILE)
    
    features = ["Link_ID", "Time", "Moving_Average_throughput", "Instantaneous_throughput", "Time_average_throughput"]
    target = "Moving_Average_throughput"

    X = data[features].values
    y = data[target].values

    scaler = MinMaxScaler()
    X_normalized = scaler.fit_transform(X)

    train_size = int((1 - config.LSTM_VALIDATION_SPLIT) * len(X_normalized))
    X_train, X_test = X_normalized[:train_size], X_normalized[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]

    print(f"Data prepared: {len(X_train)} training samples, {len(X_test)} testing samples.")

    # 2. Build Simple Model (Random Forest instead of SP-LSTM)
    print("Building Random Forest model...")
    model = RandomForestRegressor(n_estimators=100, random_state=42)

    # 3. Train Model
    print("Training model...")
    start_time = time.time()
    model.fit(X_train, y_train)
    print(f"Training finished in {time.time() - start_time:.2f} seconds.")

    # 4. Evaluate and Predict
    print("Evaluating model and making predictions...")
    y_train_pred = model.predict(X_train)
    predictions = model.predict(X_test)
    
    train_mse = mean_squared_error(y_train, y_train_pred)
    test_mse = mean_squared_error(y_test, predictions)
    train_mae = mean_absolute_error(y_train, y_train_pred)
    test_mae = mean_absolute_error(y_test, predictions)
    
    print(f"Training MSE: {train_mse:.4f}")
    print(f"Test MSE: {test_mse:.4f}")
    print(f"Training MAE: {train_mae:.4f}")
    print(f"Test MAE: {test_mae:.4f}")
    
    # 5. Save Predictions
    predicted_output = pd.DataFrame({
        "Link_ID": data["Link_ID"].values[train_size:],
        "Time": data["Time"].values[train_size:],
        "Current_Moving_Average_throughput": y_test,
        "Predicted_Moving_Average_throughput": predictions
    })
    predicted_output.to_csv(config.PREDICTIONS_FILE, index=False)
    print(f"Predicted output saved to {config.PREDICTIONS_FILE}")

    # 6. Visualize Results
    plot_prediction_results(predicted_output)

if __name__ == "__main__":
    train_and_evaluate_simple() 