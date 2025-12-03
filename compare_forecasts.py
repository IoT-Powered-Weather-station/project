
# compare_forecasts.py
# FINAL VERSION (Compares BOTH Temp & Hum)

import requests
import pandas as pd
from datetime import datetime, UTC
import time

# --- Configuration ---
YOUR_APP_URL = "http://127.0.0.1:8080"
OWM_API_KEY = "7a8ab6eab5403fa82dd6dd5cb2dc582f" 
KHARAGPUR_LAT = 22.34
KHARAGPUR_LON = 87.31
HOURS_TO_COMPARE = 48 

def get_your_models_forecast(hours) -> pd.DataFrame:
    """
    Calls your /forecast endpoint to get your model's predictions
    for both Temperature and Humidity.
    """
    print(f"Calling your local server to generate a {hours}-hour forecast...")
    try:
        response = requests.get(f"{YOUR_APP_URL}/forecast?hours={hours}")
        response.raise_for_status()
        data = response.json()
    except Exception as e:
        print(f"Error calling your server at {YOUR_APP_URL}: {e}")
        print("Please make sure your app.py server is running.")
        return pd.DataFrame()

    if data.get('status') != 'success':
        print(f"Your server returned an error: {data.get('message')}")
        return pd.DataFrame()
    
    # data['forecast'] is a list of lists, e.g., [[26.34, 55.1], [27.62, 54.9], ...]
    forecast_list = data['forecast']
    
    forecast_data = []
    
    # Create a timezone-aware timestamp and round it, then make it naive
    start_time = pd.to_datetime(datetime.now(UTC)).ceil('h').tz_convert(None)
    
    # --- THIS IS THE CHANGE ---
    # Loop through the [temp, hum] pairs and save both
    for i, forecast_pair in enumerate(forecast_list):
        forecast_data.append({
            'time': start_time + pd.Timedelta(hours=i),
            'your_model_temp': forecast_pair[0], # Get Temp
            'your_model_hum': forecast_pair[1]   # Get Hum
        })

    df = pd.DataFrame(forecast_data)
    print(f"Successfully got your model's {len(df)}-point forecast (Temp & Hum).")
    return df


def get_professional_forecast() -> pd.DataFrame:
    """
    Fetches the 5-day/3-hour forecast (Temp & Hum) from OpenWeatherMap.
    """
    print("Fetching 5-day professional forecast from OpenWeatherMap...")
    
    api_url = f"https://api.openweathermap.org/data/2.5/forecast?lat={KHARAGPUR_LAT}&lon={KHARAGPUR_LON}&appid={OWM_API_KEY}&units=metric"
    
    try:
        response = requests.get(api_url)
        response.raise_for_status() 
        data = response.json()
    except Exception as e:
        print(f"Error fetching from OpenWeatherMap: {e}")
        return pd.DataFrame()

    if 'list' not in data:
        print("Error: 'list' data not found in OWM response.")
        return pd.DataFrame()

    forecast_data = []
    
    # --- THIS IS THE CHANGE ---
    # Extract both temp and humidity
    for hour in data['list']:
        forecast_data.append({
            'time': pd.to_datetime(hour['dt'], unit='s', utc=True).tz_convert(None), 
            'pro_forecast_temp': hour['main']['temp'],
            'pro_forecast_hum': hour['main']['humidity'] # Get Hum
        })
    
    df = pd.DataFrame(forecast_data)
    
    if df.empty:
        print("No forecast points were processed from OWM.")
        return pd.DataFrame()
        
    df['time'] = df['time'].dt.round('h')
    
    print(f"Successfully fetched {len(df)} professional forecast points (Temp & Hum).")
    return df

if __name__ == "__main__":
    print("Starting comparison...")
    
    df_your_model = get_your_models_forecast(hours=HOURS_TO_COMPARE)
    
    if df_your_model.empty:
        print("Stopping benchmark: Could not get your model's forecast.")
        exit()

    print("Waiting 5 seconds to align API calls...")
    time.sleep(5)
    df_pro_model = get_professional_forecast()

    if df_pro_model.empty:
        print("Stopping benchmark: Could not get OWM's forecast.")
        exit()

    print("Comparing your forecast to the professional forecast...")
    df_comparison = pd.merge(df_your_model, df_pro_model, on='time', how='inner')
    
    if df_comparison.empty:
        print("Error: No overlapping timestamps found between the two forecasts.")
        print("This can happen if your model's start time and OWM's start time don't align.")
        print("\nYour model's first few forecast times (UTC):")
        print(df_your_model['time'].head())
        print("\nOWM's first few forecast times (UTC):")
        print(df_pro_model['time'].head())
    else:
        # --- THIS IS THE CHANGE ---
        # Calculate difference for both metrics
        df_comparison['temp_diff'] = df_comparison['your_model_temp'] - df_comparison['pro_forecast_temp']
        df_comparison['hum_diff'] = df_comparison['your_model_hum'] - df_comparison['pro_forecast_hum']
        
        avg_diff_temp = df_comparison['temp_diff'].abs().mean()
        avg_diff_hum = df_comparison['hum_diff'].abs().mean()

        print("\n--- Forecast Comparison Complete ---")
        print(f"Compared {len(df_comparison)} overlapping hourly forecasts.")
        print(f"  Average Temp Difference: {avg_diff_temp:.2f} °C")
        print(f"  Average Hum Difference:  {avg_diff_hum:.2f} %")
        print("--------------------------------------")
        
        print("\nComparison Data (first 10 matches):")
        # Update columns to show
        cols_to_show = ['time', 'your_model_temp', 'pro_forecast_temp', 'your_model_hum', 'pro_forecast_hum']
        print(df_comparison.head(10).to_string(columns=cols_to_show))

        df_comparison.to_csv("forecast_comparison.csv")
        print("\nFull comparison saved to 'forecast_comparison.csv'")