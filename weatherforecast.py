
# ==========================================
# WEATHER TEMPERATURE FORECASTING
# LSTM + ATTENTION PROJECT
# ==========================================

import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.preprocessing import MinMaxScaler

from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib

import joblib
from datetime import timedelta

import streamlit as st

# Streamlit Web App Configuration

st.set_page_config(
    page_title="Delhi Weather Forecasting",
    page_icon="🌤️",
    layout="wide"
)
# ==========================================
# STEP 1: PROJECT SETTINGS
# ==========================================

LATITUDE = 28.6139
LONGITUDE = 77.2090

START_DATE = "2015-01-01"
END_DATE = "2025-12-31"

LOOKBACK = 30
FORECAST_HORIZON = 7

# Project folders
DATASET_FOLDER = Path("dataset")
OUTPUTS_FOLDER = Path("outputs")
MODELS_FOLDER = Path("models")

DATASET_FOLDER.mkdir(exist_ok=True)
OUTPUTS_FOLDER.mkdir(exist_ok=True)
MODELS_FOLDER.mkdir(exist_ok=True)

FILE_PATH = DATASET_FOLDER / "weather_data.csv"


# ==========================================
# STEP 2: DOWNLOAD WEATHER DATA
# ==========================================

def download_weather_data():

    API_URL = "https://archive-api.open-meteo.com/v1/archive"

    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "daily": "temperature_2m_mean",
        "timezone": "Asia/Kolkata",
        "temperature_unit": "celsius"
    }

    print("\nDownloading Delhi historical weather data...")

    response = requests.get(
        API_URL,
        params=params,
        timeout=60
    )

    response.raise_for_status()

    data = response.json()

    df = pd.DataFrame({
        "date": data["daily"]["time"],
        "temperature": data["daily"]["temperature_2m_mean"]
    })

    # Data cleaning
    df["date"] = pd.to_datetime(df["date"])

    df["temperature"] = pd.to_numeric(
        df["temperature"],
        errors="coerce"
    )

    df = df.dropna()
    df = df.reset_index(drop=True)

    # Save dataset
    df.to_csv(FILE_PATH, index=False)

    print("\nDataset downloaded successfully!")
    print("Total records:", len(df))
    print("Saved file:", FILE_PATH)

    return df


# ==========================================
# STEP 3: EXPLORATORY DATA ANALYSIS
# ==========================================

def perform_eda(df):

    print("\n========== DATASET ANALYSIS ==========")

    print("Dataset shape:", df.shape)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nTemperature Statistics:")
    print(df["temperature"].describe())

    # Historical temperature graph
    plt.figure(figsize=(14, 5))

    plt.plot(
        df["date"],
        df["temperature"],
        linewidth=0.7,
        label="Daily Mean Temperature"
    )

    plt.title("Delhi Historical Daily Temperature (2015-2025)")
    plt.xlabel("Date")
    plt.ylabel("Temperature (°C)")

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUTS_FOLDER / "historical_temperature.png",
        dpi=300
    )

    plt.show()

    print("\nHistorical graph saved successfully!")


# ==========================================
# STEP 4: DATA PREPROCESSING FOR LSTM
# ==========================================

def preprocess_data(df):

    temperature_data = df[["temperature"]].values

    # Chronological 80:20 split
    split_index = int(len(temperature_data) * 0.80)

    train_data = temperature_data[:split_index]
    test_data = temperature_data[split_index:]

    # Scale data using training data only
    scaler = MinMaxScaler(feature_range=(0, 1))

    train_scaled = scaler.fit_transform(train_data)
    test_scaled = scaler.transform(test_data)

    # Combine scaled data
    all_scaled = np.concatenate(
        (train_scaled, test_scaled)
    )

    X = []
    y = []

    # Create 30-day input and 7-day output sequences
    for i in range(
        LOOKBACK,
        len(all_scaled) - FORECAST_HORIZON + 1
    ):

        X.append(
            all_scaled[i - LOOKBACK:i, 0]
        )

        y.append(
            all_scaled[i:i + FORECAST_HORIZON, 0]
        )

    X = np.array(X)
    y = np.array(y)

    # Keep training targets completely before test period
    train_sequence_count = (
        split_index - LOOKBACK - FORECAST_HORIZON + 1
    )

    X_train = X[:train_sequence_count]
    y_train = y[:train_sequence_count]

    X_test = X[train_sequence_count:]
    y_test = y[train_sequence_count:]

    # LSTM input shape: samples, time steps, features
    X_train = X_train.reshape(
        X_train.shape[0], LOOKBACK, 1
    )

    X_test = X_test.reshape(
        X_test.shape[0], LOOKBACK, 1
    )

    print("\n========== PREPROCESSING RESULTS ==========")

    print("Training input shape:", X_train.shape)
    print("Training output shape:", y_train.shape)

    print("Testing input shape:", X_test.shape)
    print("Testing output shape:", y_test.shape)

    print("\nPreprocessing completed successfully!")

    return X_train, y_train, X_test, y_test, scaler

# ==========================================
# STEP 6: BUILD LSTM + ATTENTION MODEL
# ==========================================

import tensorflow as tf

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Layer

# Attention Layer
class AttentionLayer(Layer):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def build(self, input_shape):

        self.W = self.add_weight(
            name="attention_weight",
            shape=(input_shape[-1], 1),
            initializer="glorot_uniform",
            trainable=True
        )

        self.b = self.add_weight(
            name="attention_bias",
            shape=(1,),
            initializer="zeros",
            trainable=True
        )

        super().build(input_shape)

    def call(self, inputs):

        scores = tf.nn.tanh(
            tf.matmul(inputs, self.W) + self.b
        )

        attention_weights = tf.nn.softmax(
            scores,
            axis=1
        )

        context_vector = tf.reduce_sum(
            inputs * attention_weights,
            axis=1
        )

        return context_vector, attention_weights
# Build Model
def build_model():

    inputs = Input(shape=(LOOKBACK, 1))

    lstm_output = LSTM(
        64,
        return_sequences=True
    )(inputs)

    attention_output, attention_weights = AttentionLayer()(lstm_output)
    output = Dense(FORECAST_HORIZON)(attention_output)

    model = Model(inputs=inputs, outputs=output)

    model.compile(
        optimizer="adam",
        loss="mean_squared_error",
        metrics=["mae"]
    )

    return model


# ==========================================
# STEP 5: MAIN EXECUTION
# ==========================================
def show_dashboard():

    st.title("🌤️ Delhi Weather Temperature Forecasting")

    st.subheader("LSTM + Attention Mechanism")

    st.write(
        "A Machine Learning project for predicting "
        "Delhi's temperature for the next 7 days."
    )

    st.divider()

    st.header("7-Day Temperature Forecast")

    forecast_file = OUTPUTS_FOLDER / "7_day_forecast.csv"

    if forecast_file.exists():

        forecast_df = pd.read_csv(forecast_file)

        st.dataframe(
            forecast_df,
            use_container_width=True
        )

        st.subheader("Temperature Forecast Graph")

        st.line_chart(
            forecast_df.set_index("date")["predicted_temperature"]
        )

    else:

        st.warning("Forecast data not found.")

    st.divider()

    st.header("Project Visualizations")

    graphs = {
        "Historical Temperature": "historical_temperature.png",
        "Actual vs Predicted": "actual_vs_predicted.png",
        "Attention Weights": "attention_weights.png"
    }

    for title, filename in graphs.items():

        image_path = OUTPUTS_FOLDER / filename

        if image_path.exists():

            st.subheader(title)
            st.image(str(image_path), use_container_width=True)

    st.divider()

    st.caption("Powered by LSTM + Attention Mechanism")

if __name__ == "__main__" and not st.runtime.exists():

    try:

        # Download weather data
        df = download_weather_data()

        # Perform EDA
        perform_eda(df)

        # Preprocessing
        X_train, y_train, X_test, y_test, scaler = preprocess_data(df)

        # Build LSTM + Attention Model
        model = build_model()

        print("\n========== MODEL SUMMARY ==========")
        model.summary()

        # Model Training
        print("\n========== MODEL TRAINING STARTED ==========")

        history = model.fit(
            X_train,
            y_train,
            epochs=30,
            batch_size=32,
            validation_split=0.1,
            verbose=1
        )

        print("\nModel training completed successfully!")



        # ==========================================
        # STEP 8: MODEL EVALUATION
        # ==========================================

        print("\n========== MODEL EVALUATION ==========")

        # Predict test data
        y_pred_scaled = model.predict(X_test)

        # Convert scaled values to Celsius
        y_test_actual = scaler.inverse_transform(
            y_test.reshape(-1, 1)
        ).reshape(y_test.shape)

        y_pred_actual = scaler.inverse_transform(
            y_pred_scaled.reshape(-1, 1)
        ).reshape(y_pred_scaled.shape)

        # Calculate MAE
        mae = mean_absolute_error(
            y_test_actual.flatten(),
            y_pred_actual.flatten()
        )

        # Calculate RMSE
        rmse = np.sqrt(
            mean_squared_error(
                y_test_actual.flatten(),
                y_pred_actual.flatten()
            )
        )

        # Calculate MAPE
        actual_values = y_test_actual.flatten()
        predicted_values = y_pred_actual.flatten()

        non_zero_mask = np.abs(actual_values) > 0.01

        mape = np.mean(
            np.abs(
                (actual_values[non_zero_mask] -
                 predicted_values[non_zero_mask]) /
                actual_values[non_zero_mask]
            )
        ) * 100

        print("\nMAE:", round(mae, 3), "°C")
        print("RMSE:", round(rmse, 3), "°C")
        print("MAPE:", round(mape, 2), "%")

        # Actual vs Predicted Graph
        plt.figure(figsize=(14, 5))

        plt.plot(
            y_test_actual[:, 0],
            label="Actual Temperature"
        )

        plt.plot(
            y_pred_actual[:, 0],
            label="Predicted Temperature"
        )

        plt.title("Actual vs Predicted Temperature")
        plt.xlabel("Test Samples")
        plt.ylabel("Temperature (°C)")

        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            OUTPUTS_FOLDER / "actual_vs_predicted.png",
            dpi=300
        )

        plt.show()

        print("\nEvaluation graph saved successfully!")

        # Save scaler
        joblib.dump(
            scaler,
            MODELS_FOLDER / "temperature_scaler.pkl"
        )

        print("Scaler saved successfully!")

        # Save trained model
        model.save(
            MODELS_FOLDER / "weather_lstm_attention.keras"
        )

        print("\nTrained model saved successfully!")


        # ==========================================
        # STEP 9: 7-DAY TEMPERATURE FORECAST
        # ==========================================

        print("\n========== 7-DAY WEATHER FORECAST ==========")

        # Get last 30 days temperature
        last_30_days = df["temperature"].tail(LOOKBACK).values

        last_30_days = last_30_days.reshape(-1, 1)

        # Scale input data
        last_30_days_scaled = scaler.transform(last_30_days)

        # Reshape for LSTM
        forecast_input = last_30_days_scaled.reshape(
            1, LOOKBACK, 1
        )

        # Predict next 7 days
        forecast_scaled = model.predict(
            forecast_input,
            verbose=0
        )

        # Convert predictions into Celsius
        forecast_temperature = scaler.inverse_transform(
            forecast_scaled.reshape(-1, 1)
        ).flatten()

        # Generate next 7 dates
        last_date = df["date"].iloc[-1]

        forecast_dates = [
            last_date + timedelta(days=i)
            for i in range(1, FORECAST_HORIZON + 1)
        ]

        # Create forecast DataFrame
        forecast_df = pd.DataFrame({
            "date": forecast_dates,
            "predicted_temperature": forecast_temperature
        })

        print("\nNext 7 Days Temperature Forecast:")
        print(forecast_df.round(2))

        # Save forecast CSV
        forecast_df.to_csv(
            OUTPUTS_FOLDER / "7_day_forecast.csv",
            index=False
        )

        # Plot forecast graph
        plt.figure(figsize=(12, 5))

        plt.plot(
            df["date"].tail(30),
            df["temperature"].tail(30),
            marker="o",
            label="Historical Temperature"
        )

        plt.plot(
            forecast_dates,
            forecast_temperature,
            marker="o",
            linestyle="--",
            label="7-Day Predicted Temperature"
        )

        plt.title("Delhi - Next 7 Days Temperature Forecast")
        plt.xlabel("Date")
        plt.ylabel("Temperature (°C)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()

        plt.savefig(
            OUTPUTS_FOLDER / "7_day_forecast.png",
            dpi=300
        )

        plt.show()

        print("\n7-Day Forecast CSV and Graph saved successfully!")
        # Attention Weights Visualization

        attention_layer = model.get_layer("attention_layer")

        lstm_layer = model.get_layer("lstm")

        lstm_model = Model(
            inputs=model.input,
            outputs=lstm_layer.output
        )

        lstm_values = lstm_model.predict(
            X_test[:1],
            verbose=0
        )

        scores = np.tanh(
            np.matmul(lstm_values, attention_layer.W.numpy())
            + attention_layer.b.numpy()
        )

        exp_scores = np.exp(
            scores - np.max(scores, axis=1, keepdims=True)
        )

        weights = exp_scores / np.sum(
            exp_scores,
            axis=1,
            keepdims=True
        )

        weights = weights.flatten()

        plt.figure(figsize=(10, 5))

        plt.bar(range(1, LOOKBACK + 1), weights)

        plt.xlabel("Previous 30 Days")
        plt.ylabel("Attention Weight")
        plt.title("LSTM Attention Weights Visualization")

        plt.tight_layout()

        plt.savefig(
            OUTPUTS_FOLDER / "attention_weights.png",
            dpi=300
        )

        plt.close()

        print("Attention Weights Graph saved successfully!")
    except requests.exceptions.RequestException as error:

        print("\nWeather API error:", error)

    except (KeyError, TypeError, ValueError) as error:

        print("\nData processing error:", error)

        # Run Streamlit Dashboard
if __name__ == "__main__" and st.runtime.exists():

    show_dashboard()