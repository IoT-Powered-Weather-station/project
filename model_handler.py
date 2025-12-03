# model_handler.py
# FINAL "ONLINE" VERSION (Multivariate: Temp + Hum)
import time
import influxdb_client
import pandas as pd
import numpy as np
import os
import math
from datetime import datetime, timedelta, timezone

# --- TF and Keras ---
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense

# --- Sklearn ---
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.ensemble import IsolationForest
import joblib

# --- Plotting ---
import matplotlib
matplotlib.use('Agg') # MUST be before pyplot import
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# --- MQTT ---
import paho.mqtt.client as mqtt
from influxdb_client.client.write_api import SYNCHRONOUS

# --- Configuration ---
INFLUX_URL = "https://us-east-1-1.aws.cloud2.influxdata.com"
INFLUX_TOKEN = "imUOigmCdpxnFt5jUwoM-nLMD5wrjIKSRr31v6_Mr_Hf4u-UxW4b61i86DWKeqldTJgZofjOWCnsrpIzOG0b8Q=="
INFLUX_ORG = "iot"
INFLUX_BUCKET = "weather_data"

# --- MQTT Configuration ---
MQTT_BROKER_HOST = "broker.hivemq.com"
MQTT_BROKER_PORT = 1883
MQTT_FORECAST_TOPIC = "utsav/weather/forecast"
MQTT_LED_TOPIC = "utsav/weather/led_control"
MQTT_STATUS_TOPIC = "utsav/weather/status"#

# --- Model File Paths ---
MODEL_DIR = "saved_model"
MODEL_PATH = os.path.join(MODEL_DIR, "weather_lstm_model.h5")
SCALER_PATH = os.path.join(MODEL_DIR, "weather_data_scaler.gz")
ANOMALY_MODEL_PATH = os.path.join(MODEL_DIR, "anomaly_model.joblib")

os.makedirs(MODEL_DIR, exist_ok=True)

#
# ======================================================================
#  DATA FUNCTIONS
# ======================================================================
#
def get_weather_data() -> pd.DataFrame:
    """
    Fetches historical weather data (Temp & Hum) from InfluxDB Cloud.
    """
    client = influxdb_client.InfluxDBClient(url=INFLUX_URL, token=INFLUX_TOKEN, org=INFLUX_ORG)
    query_api = client.query_api()
    flux_query = f'''
    from(bucket: "{INFLUX_BUCKET}")
      |> range(start: -30d) 
      |> filter(fn: (r) => r["_measurement"] == "mqtt_consumer")
      |> filter(fn: (r) => r["_field"] == "temperature" or r["_field"] == "humidity")
      |> pivot(rowKey:["_time"], columnKey: ["_field"], valueColumn: "_value")
      |> keep(columns: ["_time", "temperature", "humidity"])
    '''
    print("Fetching data from InfluxDB Cloud...")
    try:
        result = query_api.query_data_frame(query=flux_query)
        if result.empty:
            return pd.DataFrame()
        
        result = result.drop(columns=['result', 'table'], errors='ignore')
        
        # --- FIX for mixed time formats ---
        # Use format='mixed' to handle different timestamp formats
        result['_time'] = pd.to_datetime(result['_time'], format='mixed')
        
        result.set_index('_time', inplace=True)
        return result.dropna()
        
    except Exception as e:
        print(f"Error fetching data from InfluxDB: {e}")
        return pd.DataFrame()


def create_sequences(data, n_lookback):
    """Helper function to create sequences for LSTM."""
    X, y = [], []
    for i in range(len(data) - n_lookback):
        X.append(data[i:(i + n_lookback)])
        y.append(data[i + n_lookback])
    return np.array(X), np.array(y)

#
# ======================================================================
#  FORECAST MODEL FUNCTIONS (LSTM)
# ======================================================================
#
def train_model():
    """
    Fetches data, splits it, and trains a MULTIVARIATE LSTM model
    to predict BOTH temperature and humidity.
    """
    print("Fetching data for multivariate LSTM training...")
    df = get_weather_data()
    
    features = ['temperature', 'humidity']
    if len(df) < 50:
        print("Not enough data to train model. Need at least 50 data points.")
        return {"status": "error", "message": "Not enough data to train model."}
    
    data = df[features].values
    n_features = len(features) # This will be 2
    
    # Scale the data (both columns)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)
    
    # Create sequences
    n_lookback = 24 # Your lookback period
    if len(scaled_data) <= n_lookback:
         print(f"Not enough data ({len(scaled_data)}) for lookback ({n_lookback}).")
         return {"status": "error", "message": "Not enough data for n_lookback."}
         
    X, y = create_sequences(scaled_data, n_lookback)

    # --- VALIDATION: Split into Train and Test sets ---
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

    if len(X_train) == 0 or len(X_test) == 0:
        print("Data split resulted in empty train or test set. Need more data.")
        return {"status": "error", "message": "Train/test split failed. Need more data."}

    print(f"Training with {len(X_train)} samples, testing with {len(X_test)} samples.")
    print(f"Model features: {n_features} (Temp & Hum)")

    # --- Define the multivariate model ---
    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(X.shape[1], X.shape[2])),
        LSTM(50, return_sequences=False), 
        Dense(25), 
        Dense(n_features) # Output layer predicts 2 values
    ])
    model.compile(optimizer='adam', loss='mean_squared_error')
    
    print("Training model...")
    model.fit(X_train, y_train, batch_size=1, epochs=10, verbose=0)
    
    print("Model training complete. Evaluating...")

    # --- VALIDATION: Evaluate on the Test Set ---
    y_pred_scaled = model.predict(X_test)
    y_pred = scaler.inverse_transform(y_pred_scaled)
    y_test_orig = scaler.inverse_transform(y_test)
    
    # --- Calculate metrics for EACH feature ---
    mae_temp = mean_absolute_error(y_test_orig[:, 0], y_pred[:, 0])
    rmse_temp = math.sqrt(mean_squared_error(y_test_orig[:, 0], y_pred[:, 0]))
    mae_hum = mean_absolute_error(y_test_orig[:, 1], y_pred[:, 1])
    rmse_hum = math.sqrt(mean_squared_error(y_test_orig[:, 1], y_pred[:, 1]))
    
    print("Model Evaluation Complete:")
    print(f"  Temp MAE: {mae_temp:.2f} °C / RMSE: {rmse_temp:.2f} °C")
    print(f"  Hum MAE:  {mae_hum:.2f} % / RMSE: {rmse_hum:.2f} %")

    # --- NEW PLOTTING STEP (2 subplots) ---
    print("Generating offline validation plot...")
    plot_filename = "offline_validation_plot.png"
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    
    ax1.plot(y_test_orig[:, 0], color='blue', label='Actual Temp')
    ax1.plot(y_pred[:, 0], color='red', label='Predicted Temp', linestyle='--')
    ax1.set_title('Offline Model Validation - Temperature')
    ax1.set_ylabel('Temperature (°C)')
    ax1.legend()
    ax1.grid(True)
    
    ax2.plot(y_test_orig[:, 1], color='blue', label='Actual Hum')
    ax2.plot(y_pred[:, 1], color='green', label='Predicted Hum', linestyle='--')
    ax2.set_title('Offline Model Validation - Humidity')
    ax2.set_xlabel('Time Step (in Test Set)')
    ax2.set_ylabel('Humidity (%)')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(plot_filename)
    plt.close()
    print(f"Plot saved as {plot_filename}")
    
    model.save(MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print("Model and scaler saved successfully.")
    
    return {
        "status": "success", 
        "message": "Model trained and evaluated successfully.",
        "validation_metrics": {
            "temp_mae": round(mae_temp, 2),
            "temp_rmse": round(rmse_temp, 2),
            "hum_mae": round(mae_hum, 2),
            "hum_rmse": round(rmse_hum, 2)
        }
    }


def generate_forecast(hours=6):
    """
    Generates a multivariate forecast (Temp & Hum) and sends it
    to InfluxDB and MQTT.
    """
    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        return {"status": "error", "message": "Model not found. Please train first."}
    
    model, scaler = load_model(MODEL_PATH), joblib.load(SCALER_PATH)
    df = get_weather_data()
    n_lookback = 24
    n_features = 2 # Temp & Hum
    
    last_points = df[['temperature', 'humidity']].values[-n_lookback:]
    scaled_last_points = scaler.transform(last_points)
    
    forecast_list = []
    current_batch = scaled_last_points.reshape((1, n_lookback, n_features))
    
    for _ in range(hours):
        next_pred_scaled = model.predict(current_batch, verbose=0)[0]
        next_pred = scaler.inverse_transform([next_pred_scaled])[0]
        
        pred_temp = round(float(next_pred[0]), 2)
        pred_hum = round(float(next_pred[1]), 2)
        forecast_list.append([pred_temp, pred_hum])
        
        next_pred_scaled_reshaped = next_pred_scaled.reshape((1, 1, n_features))
        current_batch = np.append(current_batch[:, 1:, :], next_pred_scaled_reshaped, axis=1)
    
    # Write BOTH fields to InfluxDB
    client = influxdb_client.InfluxDBClient(url=INFLUX_URL, token=INFLUX_TOKEN, org=INFLUX_ORG)
    write_api = client.write_api(write_options=SYNCHRONOUS)
    start_time = datetime.now(timezone.utc)
    
    print("Writing forecast data to InfluxDB (Temp & Hum)...")
    points = []
    for i, forecast_values in enumerate(forecast_list):
        point_time = start_time + timedelta(hours=i+1)
        point = influxdb_client.Point("weather_forecast") \
            .tag("source", "LSTM_model") \
            .field("temperature", forecast_values[0]) \
            .field("humidity", forecast_values[1]) \
            .time(point_time)
        points.append(point)
    write_api.write(bucket=INFLUX_BUCKET, org=INFLUX_ORG, record=points)
    print(f"Forecast data written to InfluxDB: {forecast_list}")

    # Update MQTT summary
    first_forecast = forecast_list[0]
    forecast_summary = f"1h Fcast: {first_forecast[0]}C, {first_forecast[1]}%"
    
    mqtt_client = mqtt.Client()
    mqtt_client.connect(MQTT_BROKER_HOST, MQTT_BROKER_PORT, 60)
    mqtt_client.publish(MQTT_FORECAST_TOPIC, forecast_summary)
    time.sleep(0.5)
    mqtt_client.disconnect()
    print(f"Forecast summary published to MQTT: {forecast_summary}")

    return {"status": "success", "forecast": forecast_list}

#
# ======================================================================
#  VALIDATION & PLOTTING FUNCTIONS
# ======================================================================
#
def validate_realtime_forecasts(hours_to_check=6):
    """
    Compares recent multivariate (Temp & Hum) forecasts with
    actual sensor data, calculates metrics, and PLOTS the comparison.
    """
    client = influxdb_client.InfluxDBClient(url=INFLUX_URL, token=INFLUX_TOKEN, org=INFLUX_ORG)
    query_api = client.query_api()
    
    range_start = f"-{hours_to_check}h"
    
    # FLUX query to get BOTH temp and hum for forecast and actuals
    flux_query = f'''
        import "math"

        forecast_data = from(bucket: "{INFLUX_BUCKET}")
          |> range(start: {range_start})
          |> filter(fn: (r) => r["_measurement"] == "weather_forecast")
          |> filter(fn: (r) => r["_field"] == "temperature" or r["_field"] == "humidity")
          |> pivot(rowKey:["_time"], columnKey: ["_field"], valueColumn: "_value")
          |> keep(columns: ["_time", "temperature", "humidity"])
          |> rename(columns: {{temperature: "forecast_temp", humidity: "forecast_hum"}})

        actual_data = from(bucket: "{INFLUX_BUCKET}")
          |> range(start: {range_start})
          |> filter(fn: (r) => r["_measurement"] == "mqtt_consumer")
          |> filter(fn: (r) => r["_field"] == "temperature" or r["_field"] == "humidity")
          // --- IMPORTANT: UN-COMMENT this line when using REAL sensor data! ---
          // |> aggregateWindow(every: 1h, fn: mean, createEmpty: false)
          |> pivot(rowKey:["_time"], columnKey: ["_field"], valueColumn: "_value")
          |> keep(columns: ["_time", "temperature", "humidity"])
          |> rename(columns: {{temperature: "actual_temp", humidity: "actual_hum"}})
        
        join(
          tables: {{f: forecast_data, a: actual_data}},
          on: ["_time"]
        )
    '''
    
    print(f"Fetching forecast and actual data for validation (last {hours_to_check}h)...")
    try:
        df = query_api.query_data_frame(query=flux_query)
    except Exception as e:
        print(f"InfluxDB query failed: {e}")
        return {"status": "error", "message": f"InfluxDB query failed: {e}"}

    if df.empty:
        print("No matching forecast/actual data found for this period.")
        return {"status": "no_data", "message": "No matching data."}
        
    required_cols = ['actual_temp', 'forecast_temp', 'actual_hum', 'forecast_hum']
    if not all(col in df.columns for col in required_cols):
        print("Query result missing required columns.")
        return {"status": "error", "message": "Query result missing required columns."}

    df_clean = df[['_time'] + required_cols].dropna()
    
    if df_clean.empty:
        print("Data found, but no aligned time points after cleaning.")
        return {"status": "no_data", "message": "No aligned time points."}

    df_clean.set_index('_time', inplace=True)

    # Calculate metrics for BOTH
    mae_temp = mean_absolute_error(df_clean['actual_temp'], df_clean['forecast_temp'])
    rmse_temp = math.sqrt(mean_squared_error(df_clean['actual_temp'], df_clean['forecast_temp']))
    mae_hum = mean_absolute_error(df_clean['actual_hum'], df_clean['forecast_hum'])
    rmse_hum = math.sqrt(mean_squared_error(df_clean['actual_hum'], df_clean['forecast_hum']))
    
    print(f"Real-time Validation Complete ({len(df_clean)} points):")
    print(f"  Temp MAE: {mae_temp:.2f} °C / RMSE: {rmse_temp:.2f} °C")
    print(f"  Hum MAE:  {mae_hum:.2f} % / RMSE: {rmse_hum:.2f} %")

    # Plot BOTH
    print("Generating online validation plot...")
    plot_filename = "online_validation_plot.png"
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    
    ax1.plot(df_clean.index, df_clean['actual_temp'], 'bo-', label='Actual Temp')
    ax1.plot(df_clean.index, df_clean['forecast_temp'], 'ro--', label='Forecast Temp')
    ax1.set_title(f'Online Validation - Temperature (Last {hours_to_check} Hours)')
    ax1.set_ylabel('Temperature (°C)')
    ax1.legend()
    ax1.grid(True)
    
    ax2.plot(df_clean.index, df_clean['actual_hum'], 'bo-', label='Actual Hum')
    ax2.plot(df_clean.index, df_clean['forecast_hum'], 'go--', label='Forecast Hum')
    ax2.set_title(f'Online Validation - Humidity (Last {hours_to_check} Hours)')
    ax2.set_ylabel('Humidity (%)')
    ax2.legend()
    ax2.grid(True)
    
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d %H:%M'))
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(plot_filename)
    plt.close()
    print(f"Plot saved as {plot_filename}")

    
    return {
        "status": "success",
        "hours_checked": hours_to_check,
        "data_points_compared": len(df_clean),
        "plot_generated": plot_filename,
        "metrics": {
            "temp_mae": round(mae_temp, 2),
            "temp_rmse": round(rmse_temp, 2),
            "hum_mae": round(mae_hum, 2),
            "hum_rmse": round(rmse_hum, 2)
        }
    }


def plot_historical_data(days=7):
    """
    Fetches historical data (Temp & Hum) from InfluxDB and
    generates a 2-panel plot.
    """
    print(f"Generating historical data plot for last {days} days...")
    
    client = influxdb_client.InfluxDBClient(url=INFLUX_URL, token=INFLUX_TOKEN, org=INFLUX_ORG)
    query_api = client.query_api()
    
    flux_query = f'''
    from(bucket: "{INFLUX_BUCKET}")
      |> range(start: -{days}d) 
      |> filter(fn: (r) => r["_measurement"] == "mqtt_consumer")
      |> filter(fn: (r) => r["_field"] == "temperature" or r["_field"] == "humidity")
      |> keep(columns: ["_time", "_field", "_value"])
    '''
    
    try:
        df = query_api.query_data_frame(query=flux_query)
        if df.empty:
            return {"status": "error", "message": "No data found to plot."}
    except Exception as e:
        return {"status": "error", "message": str(e)}

    # Create 2 subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 8), sharex=True)
    
    temp_data = df[df['_field'] == 'temperature']
    ax1.plot(temp_data['_time'], temp_data['_value'], color='red', label='Temperature')
    ax1.set_ylabel("Temperature (°C)")
    ax1.legend(loc='upper left')
    ax1.grid(True)

    hum_data = df[df['_field'] == 'humidity']
    ax2.plot(hum_data['_time'], hum_data['_value'], color='blue', label='Humidity')
    ax2.set_ylabel("Humidity (%)")
    ax2.legend(loc='upper left')
    ax2.grid(True)
    
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d %H:%M'))
    plt.xticks(rotation=45)
    
    plt.xlabel("Time")
    fig.suptitle(f"Sensor Data (Last {days} Days)", fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    
    plot_filename = "historical_data_plot.png"
    plt.savefig(plot_filename)
    plt.close()
    
    print(f"Plot saved as {plot_filename}")
    return {"status": "success", "plot_path": plot_filename}

#
# ======================================================================
#  ANOMALY MODEL FUNCTIONS (ISOLATION FOREST)
# ======================================================================
#
def train_anomaly_model():
    """
    Fetches all historical data (Temp & Hum) from InfluxDB and trains
    an IsolationForest anomaly detection model.
    """
    print("Fetching data for anomaly model training...")
    df = get_weather_data()
    
    df_train = df[['temperature', 'humidity']].dropna()

    if len(df_train) < 50:
        print("Not enough data to train anomaly model. Need at least 50 points.")
        return {"status": "error", "message": "Not enough data (need 50)."}

    print(f"Training IsolationForest with {len(df_train)} data points...")
    model = IsolationForest(contamination=0.05, random_state=42)
    model.fit(df_train)

    joblib.dump(model, ANOMALY_MODEL_PATH)
    print(f"Anomaly model trained and saved to {ANOMALY_MODEL_PATH}")
    return {"status": "success", "message": "Anomaly model trained and saved."}


# def check_anomaly_and_alert():
#     """
#     Fetches the latest sensor data from InfluxDB, predicts if it's an
#     anomaly using the IsolationForest model, and alerts via MQTT.
#     """
#     if not os.path.exists(ANOMALY_MODEL_PATH):
#         return {"status": "error", "message": "Anomaly model not trained."}
    
#     model = joblib.load(ANOMALY_MODEL_PATH)
    
#     # Get the most recent sensor data (temp & humidity) from INFLUXDB
#     client = influxdb_client.InfluxDBClient(url=INFLUX_URL, token=INFLUX_TOKEN, org=INFLUX_ORG)
#     query_api = client.query_api()

#     flux_query_actual = f'''
#         from(bucket: "{INFLUX_BUCKET}")
#           |> range(start: -10m) 
#           |> filter(fn: (r) => r["_measurement"] == "mqtt_consumer")
#           |> filter(fn: (r) => r["_field"] == "temperature" or r["_field"] == "humidity")
#           |> pivot(rowKey:["_time"], columnKey: ["_field"], valueColumn: "_value")
#           |> keep(columns: ["_time", "temperature", "humidity"])
#           |> dropna(columns: ["temperature", "humidity"])
#           |> last(column: "_time")
#     '''
    
#     try:
#         print("Checking for anomalies using IsolationForest (from InfluxDB)...")
#         df_actual = query_api.query_data_frame(query=flux_query_actual)
        
#         if df_actual.empty:
#             print("No recent sensor data found to check.")
#             return {"status": "no_data", "message": "No recent sensor data found."}

#         latest_data = df_actual.iloc[0]
#         current_temp = latest_data['temperature']
#         current_hum = latest_data['humidity']

#         # Predict anomaly
#         data_to_check = pd.DataFrame(
#             [[current_temp, current_hum]], 
#             columns=["temperature", "humidity"]
#         )
#         result = model.predict(data_to_check)[0] # -1 for anomaly, 1 for normal

#         # Connect to MQTT and Actuate
#         mqtt_client = mqtt.Client()
#         mqtt_client.connect(MQTT_BROKER_HOST, MQTT_BROKER_PORT, 60)
        
#         status_message = f"Temp: {current_temp}C, Hum: {current_hum}%"
        
#         if result == -1:
#             print(f"  ANOMALY DETECTED! {status_message}")
#             mqtt_client.publish(MQTT_LED_TOPIC, "1")
#             mqtt_client.publish(MQTT_STATUS_TOPIC, f"ANOMALY: {status_message}")
            
#             mqtt_client.disconnect()
#             return {
#                 "status": "anomaly_detected", 
#                 "temperature": current_temp,
#                 "humidity": current_hum
#             }
#         else:
#             print(f"  Status: Normal. {status_message}")
#             mqtt_client.publish(MQTT_LED_TOPIC, "0")
#             mqtt_client.publish(MQTT_STATUS_TOPIC, f"OK: {status_message}")
            
#             mqtt_client.disconnect()
#             return {
#                 "status": "normal", 
#                 "temperature": current_temp,
#                 "humidity": current_hum
#             }

#     except Exception as e:
#         print(f"Error during anomaly check: {e}")
#         return {"status": "error", "message": str(e)}
# model_handler.py

# ... (all your other functions) ...

#
# ======================================================================
#  CORRECTED FUNCTION: Anomaly Detection (Fixed 'dropna' bug)
# ======================================================================
#
def check_anomaly_and_alert():
    """
    Fetches the latest sensor data from InfluxDB, predicts if it's an
    anomaly using the IsolationForest model, and alerts via MQTT.
    """
    if not os.path.exists(ANOMALY_MODEL_PATH):
        return {"status": "error", "message": "Anomaly model not trained."}
    
    model = joblib.load(ANOMALY_MODEL_PATH)
    
    # Get the most recent sensor data (temp & humidity) from INFLUXDB
    client = influxdb_client.InfluxDBClient(url=INFLUX_URL, token=INFLUX_TOKEN, org=INFLUX_ORG)
    query_api = client.query_api()

    # --- THIS QUERY IS NOW FIXED ---
    flux_query_actual = f'''
        from(bucket: "{INFLUX_BUCKET}")
          |> range(start: -10m) 
          |> filter(fn: (r) => r["_measurement"] == "mqtt_consumer")
          |> filter(fn: (r) => r["_field"] == "temperature" or r["_field"] == "humidity")
          |> pivot(rowKey:["_time"], columnKey: ["_field"], valueColumn: "_value")
          |> keep(columns: ["_time", "temperature", "humidity"])
          
          // --- THIS IS THE FIX ---
          // Replaced 'dropna' with the correct Flux filter
          |> filter(fn: (r) => exists r.temperature and exists r.humidity)
          // -----------------------

          |> last(column: "_time")
    '''
    
    try:
        print("Checking for anomalies using IsolationForest (from InfluxDB)...")
        df_actual = query_api.query_data_frame(query=flux_query_actual)
        
        if df_actual.empty:
            print("No recent sensor data (with both temp & hum) found to check.")
            return {"status": "no_data", "message": "No recent sensor data found."}

        latest_data = df_actual.iloc[0]
        current_temp = latest_data['temperature']
        current_hum = latest_data['humidity']

        # Predict anomaly
        data_to_check = pd.DataFrame(
            [[current_temp, current_hum]], 
            columns=["temperature", "humidity"]
        )
        result = model.predict(data_to_check)[0] # -1 for anomaly, 1 for normal

        # Connect to MQTT and Actuate
        mqtt_client = mqtt.Client()
        mqtt_client.connect(MQTT_BROKER_HOST, MQTT_BROKER_PORT, 60)
        
        status_message = f"Temp: {current_temp}C, Hum: {current_hum}%"
        
        if result == -1:
            print(f"  ANOMALY DETECTED! {status_message}")
            mqtt_client.publish(MQTT_LED_TOPIC, "1")
            mqtt_client.publish(MQTT_STATUS_TOPIC, f"ANOMALY: {status_message}")
            
            mqtt_client.disconnect()
            return {
                "status": "anomaly_detected", 
                "temperature": current_temp,
                "humidity": current_hum
            }
        else:
            print(f"  Status: Normal. {status_message}")
            mqtt_client.publish(MQTT_LED_TOPIC, "0")
            mqtt_client.publish(MQTT_STATUS_TOPIC, f"OK: {status_message}")
            
            mqtt_client.disconnect()
            return {
                "status": "normal", 
                "temperature": current_temp,
                "humidity": current_hum
            }

    except Exception as e:
        print(f"Error during anomaly check: {e}")
        return {"status": "error", "message": str(e)}
    

#
# ======================================================================
#  FUNCTIONS FOR THE WEB DASHBOARD
# ======================================================================
#
def get_latest_status():
    """
    Fetches the latest sensor reading, its anomaly status,
    and the latest forecast for the web dashboard.
    """
    client = influxdb_client.InfluxDBClient(url=INFLUX_URL, token=INFLUX_TOKEN, org=INFLUX_ORG)
    query_api = client.query_api()
    
    latest_sensor = {}
    latest_forecast = {}
    is_anomaly = False

    try:
        # 1. Get last sensor reading
        flux_query_actual = f'''
            from(bucket: "{INFLUX_BUCKET}")
              |> range(start: -10m) 
              |> filter(fn: (r) => r["_measurement"] == "mqtt_consumer")
              |> pivot(rowKey:["_time"], columnKey: ["_field"], valueColumn: "_value")
              |> keep(columns: ["_time", "temperature", "humidity"])
              |> filter(fn: (r) => exists r.temperature and exists r.humidity)
              |> last(column: "_time")
        '''
        df_actual = query_api.query_data_frame(query=flux_query_actual)
        if not df_actual.empty:
            latest_data = df_actual.iloc[0]
            current_temp = latest_data['temperature']
            current_hum = latest_data['humidity']
            
            latest_sensor = {
                "temp": current_temp,
                "hum": current_hum,
                "time": latest_data['_time'].isoformat()
            }

            # 2. Check its anomaly status
            if os.path.exists(ANOMALY_MODEL_PATH):
                model = joblib.load(ANOMALY_MODEL_PATH)
                data_to_check = pd.DataFrame(
                    [[current_temp, current_hum]], 
                    columns=["temperature", "humidity"]
                )
                result = model.predict(data_to_check)[0] # -1 for anomaly
                if result == -1:
                    is_anomaly = True
            
            latest_sensor["is_anomaly"] = is_anomaly

    except Exception as e:
        print(f"Error in get_latest_status (sensor): {e}")

    try:
        # 3. Get last written forecast
        flux_query_forecast = f'''
            from(bucket: "{INFLUX_BUCKET}")
              |> range(start: -24h) 
              |> filter(fn: (r) => r["_measurement"] == "weather_forecast")
              |> pivot(rowKey:["_time"], columnKey: ["_field"], valueColumn: "_value")
              |> keep(columns: ["_time", "temperature", "humidity"])
              |> filter(fn: (r) => exists r.temperature and exists r.humidity)
              |> last(column: "_time")
        '''
        df_forecast = query_api.query_data_frame(query=flux_query_forecast)
        if not df_forecast.empty:
            latest_forecast = {
                "temp": df_forecast.iloc[0]['temperature'],
                "hum": df_forecast.iloc[0]['humidity'],
                "time": df_forecast.iloc[0]['_time'].isoformat()
            }
    except Exception as e:
        print(f"Error in get_latest_status (forecast): {e}")
        
    return {"status": "success", "latest_sensor": latest_sensor, "latest_forecast": latest_forecast}


# def get_chart_data(time_range='-1h'):
#     """
#     Fetches sensor data and forecast data from a specified time range
#     for the interactive dashboard chart.
#     """
#     client = influxdb_client.InfluxDBClient(url=INFLUX_URL, token=INFLUX_TOKEN, org=INFLUX_ORG)
#     query_api = client.query_api()
    
#     # We query for a bit longer for actuals to ensure we get data
#     actual_range = time_range
#     if 'h' in time_range:
#         hours = int(time_range.replace('-', '').replace('h', '')) * 2
#         actual_range = f"-{hours}h"
#     elif 'd' in time_range:
#         days = int(time_range.replace('-', '').replace('d', '')) * 2
#         actual_range = f"-{days}d"
        
#     flux_query = f'''
#         actuals = from(bucket: "{INFLUX_BUCKET}")
#           |> range(start: {actual_range}) 
#           |> filter(fn: (r) => r["_measurement"] == "mqtt_consumer")
#           |> filter(fn: (r) => r["_field"] == "temperature" or r["_field"] == "humidity")
#           |> aggregateWindow(every: 10m, fn: mean, createEmpty: false) // Aggregate data to 10m averages
#           |> pivot(rowKey:["_time"], columnKey: ["_field"], valueColumn: "_value")
#           |> keep(columns: ["_time", "temperature", "humidity"])
#           |> rename(columns: {{temperature: "actual_temp", humidity: "actual_hum"}})

#         forecasts = from(bucket: "{INFLUX_BUCKET}")
#           |> range(start: {time_range})
#           |> filter(fn: (r) => r["_measurement"] == "weather_forecast")
#           |> filter(fn: (r) => r["_field"] == "temperature" or r["_field"] == "humidity")
#           |> pivot(rowKey:["_time"], columnKey: ["_field"], valueColumn: "_value")
#           |> keep(columns: ["_time", "temperature", "humidity"])
#           |> rename(columns: {{temperature: "forecast_temp", humidity: "forecast_hum"}})
          
#         // Join both on time.
#         join(
#           tables: {{a: actuals, f: forecasts}},
#           on: ["_time"],
#           method: "outer" // Use outer join to get all points from both
#         )
#     '''

#     try:
#         df = query_api.query_data_frame(query=flux_query)
#         if df.empty:
#             return {"status": "no_data", "message": "No data found for this range."}

#         df = df.drop(columns=['result', 'table'], errors='ignore')
#         # Convert time to milliseconds timestamp for Chart.js
#         timestamps = pd.to_datetime(df['_time']).view('int64') // 10**6

#         # Prepare data, filling gaps with None (which Chart.js understands)
#         return {
#             "status": "success",
#             "timestamps": timestamps.tolist(),
#             "actual_temp": df['actual_temp'].where(pd.notna(df['actual_temp']), None).tolist(),
#             "forecast_temp": df['forecast_temp'].where(pd.notna(df['forecast_temp']), None).tolist(),
#             "actual_hum": df['actual_hum'].where(pd.notna(df['actual_hum']), None).tolist(),
#             "forecast_hum": df['forecast_hum'].where(pd.notna(df['forecast_hum']), None).tolist(),
#         }
        
#     except Exception as e:
#         print(f"Error getting chart data: {e}")
#         return {"status": "error", "message": str(e)}

# def get_chart_data(time_range='-1h'):
#     """
#     Fetches sensor data and forecast data from a specified time range
#     for the interactive dashboard chart.
#     (This version is "backward-compatible" and handles old forecast data
#     that may be missing the 'humidity' field)
#     """
#     client = influxdb_client.InfluxDBClient(url=INFLUX_URL, token=INFLUX_TOKEN, org=INFLUX_ORG)
#     query_api = client.query_api()
    
#     actual_range = time_range
#     if 'h' in time_range:
#         try:
#             hours = int(time_range.replace('-', '').replace('h', '')) * 2
#             actual_range = f"-{hours}h"
#         except ValueError:
#             actual_range = '-2h' # Default fallback
#     elif 'd' in time_range:
#         try:
#             days = int(time_range.replace('-', '').replace('d', '')) * 2
#             actual_range = f"-{days}d"
#         except ValueError:
#             actual_range = '-2d' # Default fallback
        
#     # --- THIS FLUX QUERY IS NOW FIXED ---
#     flux_query = f'''
#         // 1. Get ACTUAL data (which has both temp and hum)
#         actuals = from(bucket: "{INFLUX_BUCKET}")
#           |> range(start: {actual_range}) 
#           |> filter(fn: (r) => r["_measurement"] == "mqtt_consumer")
#           |> filter(fn: (r) => r["_field"] == "temperature" or r["_field"] == "humidity")
#           |> aggregateWindow(every: 10m, fn: mean, createEmpty: false)
#           |> set(key: "data_type", value: "actual")

#         // 2. Get FORECAST data (which might ONLY have temp)
#         forecasts = from(bucket: "{INFLUX_BUCKET}")
#           |> range(start: {time_range})
#           |> filter(fn: (r) => r["_measurement"] == "weather_forecast")
#           |> filter(fn: (r) => r["_field"] == "temperature" or r["_field"] == "humidity") // It's OK if humidity is not found
#           |> set(key: "data_type", value: "forecast") 
          
#         // 3. Combine them
#         union(tables: [actuals, forecasts])
#           |> pivot(
#               rowKey:["_time"],
#               columnKey: ["_field", "data_type"],
#               valueColumn: "_value"
#             )
#           // 4. Rename ONLY the columns we know will exist
#           |> rename(columns: {{
#               temperature_actual: "actual_temp",
#               humidity_actual: "actual_hum",
#               temperature_forecast: "forecast_temp"
#               // We intentionally DO NOT try to rename humidity_forecast
#             }})
#           |> sort(columns: ["_time"])
#     '''
#     # --- END OF FIX ---

#     try:
#         df = query_api.query_data_frame(query=flux_query)
#         if df.empty:
#             return {"status": "no_data", "message": "No data found for this range."}

#         df = df.drop(columns=['result', 'table'], errors='ignore')
#         timestamps = pd.to_datetime(df['_time']).view('int64') // 10**6

#         # --- THIS PYTHON BLOCK IS ALSO FIXED ---
#         # It will now safely check if a column exists. If not, it
#         # returns a list of 'None' for that dataset.
        
#         def safe_get_list(df, col_name):
#             if col_name in df.columns:
#                 return df[col_name].where(pd.notna(df[col_name]), None).tolist()
#             # If column doesn't exist, return a list of nulls
#             return [None] * len(timestamps)

#         return {
#             "status": "success",
#             "timestamps": timestamps.tolist(),
#             "actual_temp": safe_get_list(df, "actual_temp"),
#             "forecast_temp": safe_get_list(df, "forecast_temp"),
#             "actual_hum": safe_get_list(df, "actual_hum"),
#             "forecast_hum": safe_get_list(df, "forecast_hum") # This will now work
#         }
        
#     except Exception as e:
#         print(f"Error getting chart data: {e}")
#         return {"status": "error", "message": str(e)}


def get_chart_data(time_range='-1h'):
    """
    Fetches sensor data and forecast data from a specified time range
    for the interactive dashboard chart.
    (This is a robust version using 'union' that handles all data cases)
    """
    client = influxdb_client.InfluxDBClient(url=INFLUX_URL, token=INFLUX_TOKEN, org=INFLUX_ORG)
    query_api = client.query_api()
    
    actual_range = time_range
    if 'h' in time_range:
        try:
            hours = int(time_range.replace('-', '').replace('h', '')) * 2
            actual_range = f"-{hours}h"
        except ValueError:
            actual_range = '-2h'
    elif 'd' in time_range:
        try:
            days = int(time_range.replace('-', '').replace('d', '')) * 2
            actual_range = f"-{days}d"
        except ValueError:
            actual_range = '-2d'

    # --- THIS IS THE FINAL, ROBUST FLUX QUERY USING UNION ---
    # It prepares two data streams, unions them, and pivots them.
    # NO rename is performed in Flux, to avoid errors with missing data.
    flux_query = f'''
        actuals = from(bucket: "{INFLUX_BUCKET}")
          |> range(start: {actual_range})
          |> filter(fn: (r) => r["_measurement"] == "mqtt_consumer")
          |> filter(fn: (r) => r["_field"] == "temperature" or r["_field"] == "humidity")
          |> aggregateWindow(every: 10m, fn: mean, createEmpty: false)
          |> set(key: "data_type", value: "actual")

        forecasts = from(bucket: "{INFLUX_BUCKET}")
          |> range(start: {time_range})
          |> filter(fn: (r) => r["_measurement"] == "weather_forecast")
          |> filter(fn: (r) => r["_field"] == "temperature" or r["_field"] == "humidity")
          |> set(key: "data_type", value: "forecast") 
          
        union(tables: [actuals, forecasts])
          |> pivot(
              rowKey:["_time"],
              columnKey: ["_field", "data_type"],
              valueColumn: "_value"
            )
          |> sort(columns: ["_time"])
    '''
    # --- END OF CORRECTED QUERY ---

    try:
        result = query_api.query_data_frame(query=flux_query)
        
        if isinstance(result, list):
            if not result:
                return {"status": "no_data", "message": "No data found for this range."}
            df = result[0]
        else:
            df = result

        if df.empty:
            return {"status": "no_data", "message": "No data found for this range."}

        df = df.drop(columns=['result', 'table'], errors='ignore')
        timestamps = pd.to_datetime(df['_time']).view('int64') // 10**6

        # This helper function safely gets a column if it exists, otherwise returns nulls.
        def safe_get_list(df, col_name):
            if col_name in df.columns:
                return df[col_name].where(pd.notna(df[col_name]), None).tolist()
            return [None] * len(timestamps)

        # The Python code now expects the column names created by the pivot operation.
        return {
            "status": "success",
            "timestamps": timestamps.tolist(),
            "actual_temp": safe_get_list(df, "temperature_actual"),
            "forecast_temp": safe_get_list(df, "temperature_forecast"),
            "actual_hum": safe_get_list(df, "humidity_actual"),
            "forecast_hum": safe_get_list(df, "humidity_forecast")
        }
        
    except Exception as e:
        print(f"Error getting chart data: {e}")
        return {"status": "error", "message": str(e)}

#
# ======================================================================
#  ADD THIS NEW FUNCTION FOR EMAIL SUBSCRIPTIONS
# ======================================================================
#
def add_subscriber(email: str):
    """
    Saves a new subscriber email to the InfluxDB 'subscribers' measurement.
    """
    if not email or "@" not in email:
        return {"status": "error", "message": "Invalid email format."}
        
    print(f"Attempting to add new subscriber: {email}")
    
    try:
        client = influxdb_client.InfluxDBClient(url=INFLUX_URL, token=INFLUX_TOKEN, org=INFLUX_ORG)
        write_api = client.write_api(write_options=SYNCHRONOUS)
        
        # We store subscribers in a new "subscribers" measurement
        point = influxdb_client.Point("subscribers") \
            .field("email", email) \
            .time(datetime.now(timezone.utc))
            
        write_api.write(bucket=INFLUX_BUCKET, org=INFLUX_ORG, record=point)
        
        print(f"Successfully added subscriber: {email}")
        return {"status": "success", "message": "Email subscribed successfully."}
        
    except Exception as e:
        print(f"Error adding subscriber: {e}")
        return {"status": "error", "message": "Failed to save email."}







#
# ======================================================================
#  CORRECTED FUNCTION: Get Column Names
# ======================================================================
#
def get_table_columns(measurement_name: str):
    """
    Fetches the column names of a specific measurement after pivoting.
    
    Args:
        measurement_name: The name of the measurement (e.g., "mqtt_consumer").
    
    Returns:
        A dictionary containing the list of column names.
    """
    print(f"Fetching column names for measurement: '{measurement_name}'...")
    try:
        client = influxdb_client.InfluxDBClient(url=INFLUX_URL, token=INFLUX_TOKEN, org=INFLUX_ORG)
        query_api = client.query_api()
        
        flux_query = f'''
            from(bucket: "{INFLUX_BUCKET}")
              |> range(start: -30d) 
              |> filter(fn: (r) => r["_measurement"] == "{measurement_name}")
              |> pivot(rowKey:["_time"], columnKey: ["_field"], valueColumn: "_value")
              |> limit(n: 1)
        '''
        
        # --- THIS IS THE FIX ---
        # The query can return a list of DataFrames, so we handle that case.
        result = query_api.query_data_frame(query=flux_query)
        
        if isinstance(result, list):
            if not result: # Check if the list itself is empty
                return {"status": "no_data", "message": f"No data found for measurement '{measurement_name}'."}
            df = result[0] # Get the first DataFrame from the list
        else:
            df = result # If not a list, it's already a DataFrame
        # --- END OF FIX ---

        if df.empty:
            return {"status": "no_data", "message": f"No data found for measurement '{measurement_name}'."}

        columns = df.columns.tolist()
        
        print(f"Found columns: {columns}")
        return {"status": "success", "columns": columns}

    except Exception as e:
        print(f"Error fetching column names: {e}")
        return {"status": "error", "message": str(e)}

#
# ======================================================================
#  CORRECTED FUNCTION: Get Complete Table Data
# ======================================================================
#
def get_complete_table(measurement_name: str, time_range: str = '-24h'):
    """
    Fetches the complete, pivoted data from a measurement for a specified time range.
    
    Args:
        measurement_name: The name of the measurement (e.g., "mqtt_consumer").
        time_range: The time range to query (e.g., "-1h", "-7d"). Defaults to "-24h".
        
    Returns:
        A dictionary containing the table data as a list of records.
    """
    print(f"Fetching complete table for '{measurement_name}' for the last {time_range}...")
    try:
        client = influxdb_client.InfluxDBClient(url=INFLUX_URL, token=INFLUX_TOKEN, org=INFLUX_ORG)
        query_api = client.query_api()
        
        flux_query = f'''
            from(bucket: "{INFLUX_BUCKET}")
              |> range(start: {time_range})
              |> filter(fn: (r) => r["_measurement"] == "{measurement_name}")
              |> pivot(rowKey:["_time"], columnKey: ["_field"], valueColumn: "_value")
              |> sort(columns: ["_time"], desc: true)
        '''
        
        # --- THIS IS THE FIX (Applied here as well) ---
        result = query_api.query_data_frame(query=flux_query)

        if isinstance(result, list):
            if not result:
                return {"status": "no_data", "message": f"No data found for '{measurement_name}' in the last {time_range}."}
            df = result[0]
        else:
            df = result
        # --- END OF FIX ---
        
        if df.empty:
            return {"status": "no_data", "message": f"No data found for '{measurement_name}' in the last {time_range}."}

        df['_time'] = df['_time'].dt.strftime('%Y-%m-%dT%H:%M:%SZ')
        table_data = df.to_dict(orient='records')
        
        print(f"Successfully fetched {len(table_data)} records.")
        return {"status": "success", "data": table_data}

    except Exception as e:
        print(f"Error fetching complete table: {e}")
        return {"status": "error", "message": str(e)}