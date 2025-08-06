# train_lstm.py

import os
import time
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping

import config
from src.model import SP_LSTM
from src.data_loader import load_and_prepare_lstm_data
from src.visualization import plot_prediction_results

def train_and_evaluate():
    """Main function to train the SP-LSTM model and save predictions."""
    if not os.path.exists(config.ARTIFACTS_DIR):
        os.makedirs(config.ARTIFACTS_DIR)

    # 1. Load Data
    X_train, X_test, y_train, y_test, original_data, train_size = load_and_prepare_lstm_data(
        config.DATA_FILE, config.LSTM_VALIDATION_SPLIT
    )

    # 2. Build Model
    print("Building SP-LSTM model...")
    model = Sequential()
    model.add(SP_LSTM(units=config.LSTM_UNITS, input_dim=X_train.shape[2], return_sequences=True))
    model.add(SP_LSTM(units=config.LSTM_UNITS, input_dim=config.LSTM_UNITS, return_sequences=False))
    model.add(Dense(units=1))

    # 3. Compile Model
    lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=config.LSTM_INITIAL_LR,
        decay_steps=config.LSTM_DECAY_STEPS,
        decay_rate=config.LSTM_DECAY_RATE,
        staircase=True
    )
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule, clipvalue=0.5)
    model.compile(loss="mean_squared_error", optimizer=optimizer, metrics=['mae'])
    
    # 4. Train Model
    print("Training model...")
    start_time = time.time()
    callback = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
    model.fit(
        X_train, y_train,
        epochs=config.LSTM_EPOCHS,
        batch_size=config.LSTM_BATCH_SIZE,
        validation_data=(X_test, y_test),
        callbacks=[callback],
        verbose=1
    )
    print(f"Training finished in {time.time() - start_time:.2f} seconds.")

    # 5. Evaluate and Predict
    print("Evaluating model and making predictions...")
    y_train_pred = model.predict(X_train)
    predictions = model.predict(X_test)
    
    train_mse = np.mean((y_train_pred.flatten() - y_train) ** 2)
    test_mse = np.mean((predictions.flatten() - y_test) ** 2)
    
    print(f"Training MSE: {train_mse:.4f}")
    print(f"Test MSE: {test_mse:.4f}")
    
    # 6. Save Predictions
    predicted_output = pd.DataFrame({
        "Link_ID": original_data["Link_ID"].values[train_size:],
        "Time": original_data["Time"].values[train_size:],
        "Current_Moving_Average_throughput": y_test,
        "Predicted_Moving_Average_throughput": predictions.flatten()
    })
    predicted_output.to_csv(config.PREDICTIONS_FILE, index=False)
    print(f"Predicted output saved to {config.PREDICTIONS_FILE}")

    # 7. Visualize Results
    plot_prediction_results(predicted_output)

if __name__ == "__main__":
    train_and_evaluate()