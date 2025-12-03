# # anomaly_monitor.py

# import paho.mqtt.client as mqtt
# import joblib
# import pandas as pd
# import json
# import os

# # --- NEW: Email Imports ---
# import smtplib
# import ssl
# from email.message import EmailMessage

# # --- NEW: InfluxDB Imports (to read the list) ---
# import influxdb_client

# # --- Configuration (from model_handler.py) ---
# MQTT_BROKER_HOST = "test.mosquitto.org"
# MQTT_BROKER_PORT = 1883

# # 1. TOPIC TO LISTEN TO (from the ESP)
# SENSOR_TOPIC = "weather/station1" 

# # 2. TOPIC TO PUBLISH TO (for the LED)
# LED_TOPIC = "utsav/weather/led_control"

# # Path to the trained model
# MODEL_DIR = "saved_model"
# ANOMALY_MODEL_PATH = os.path.join(MODEL_DIR, "anomaly_model.joblib")


# # --- NEW: InfluxDB Configuration (for reading subscriber list) ---
# INFLUX_URL = "https://us-east-1-1.aws.cloud2.influxdata.com"
# INFLUX_TOKEN = "imUOigmCdpxnFt5jUwoM-nLMD5wrjIKSRr31v6_Mr_Hf4u-UxW4b61i86DWKeqldTJgZofjOWCnsrpIzOG0b8Q=="
# INFLUX_ORG = "iot"
# INFLUX_BUCKET = "weather_data"



# # 
# # ======================================================================
# #  Email Alert Configuration
# # ======================================================================
# #
# # --- !!! IMPORTANT: READ THIS !!! ---
# # To use Gmail, you CANNOT use your regular password.
# # You must generate a 16-digit "App Password".
# # 1. Go to your Google Account: myaccount.google.com
# # 2. Go to "Security"
# # 3. Ensure "2-Step Verification" is TURNED ON.
# # 4. Under "Signing in to Google," click "App Passwords".
# # 5. Select "Mail" for the app and "Other (Custom name)" for the device.
# # 6. Name it "IoT Project Alert" and click "Generate".
# # 7. Copy the 16-digit password (e.g., "abcd efgh ijkl mnop")
# # 8. Paste it below WITHOUT the spaces.

# EMAIL_SENDER = "utsavigohil22+iot@gmail.com"  # Your Gmail address
# EMAIL_PASSWORD = "qotjzizjpcyzkzvp" # The App Password
# # EMAIL_RECEIVER is no longer needed, we get it from the DB

# # Cooldown to prevent spam (1 email every 10 minutes)
# ALERT_COOLDOWN_SECONDS = 600 # 10 minutes
# last_email_sent_time = 0 
# # ----------------------------------------------------------------------


# # --- Load the Anomaly Model ---
# if not os.path.exists(ANOMALY_MODEL_PATH):
#     print(f"Error: Model file not found at {ANOMALY_MODEL_PATH}")
#     print("Please run the /train_anomaly endpoint on your server first!")
#     exit()

# print(f"Loading anomaly model from {ANOMALY_MODEL_PATH}...")
# model = joblib.load(ANOMALY_MODEL_PATH)
# print("Model loaded successfully. Starting monitor...")



# # ======================================================================
# #  NEW: Function to get subscriber list from InfluxDB
# # ======================================================================
# def get_subscribers():
#     """
#     Fetches the list of unique subscriber emails from InfluxDB.
#     """
#     print("  Fetching subscriber list from InfluxDB...")
#     subscriber_list = []
#     try:
#         client = influxdb_client.InfluxDBClient(url=INFLUX_URL, token=INFLUX_TOKEN, org=INFLUX_ORG)
#         query_api = client.query_api()
        
#         flux_query = f'''
#             from(bucket: "{INFLUX_BUCKET}")
#               |> range(start: -30d) 
#               |> filter(fn: (r) => r["_measurement"] == "subscribers")
#               |> filter(fn: (r) => r["_field"] == "email")
#               |> unique(column: "_value")
#               |> keep(columns: ["_value"])
#         '''
        
#         df = query_api.query_data_frame(query=flux_query)
        
#         if not df.empty:
#             subscriber_list = df['_value'].tolist()
#             print(f"  Found {len(subscriber_list)} subscribers.")
#         else:
#             print("  No subscribers found in database.")
            
#     except Exception as e:
#         print(f"  Error fetching subscriber list: {e}")
        
#     return subscriber_list

# # ======================================================================
# #  UPDATED: Email Sending Function
# # ======================================================================
# def send_email_alert(temp, hum):
#     """
#     Fetches the subscriber list and sends an email alert to all of them.
#     """
#     global last_email_sent_time
    
#     current_time = time.time()
#     if (current_time - last_email_sent_time) < ALERT_COOLDOWN_SECONDS:
#         print("  Email alert is in cooldown. Skipping.")
#         return

#     # 1. Get the list of recipients
#     recipients = get_subscribers()
#     if not recipients:
#         print("  No subscribers to email. Skipping.")
#         return

#     print(f"  Sending email alert to {len(recipients)} subscribers...")
    
#     # 2. Create the email
#     subject = "ANOMALY DETECTED on IoT Weather Station"
#     body = f"""
#     An anomaly was detected by your IoT project.

#     Sensor Reading:
#     - Temperature: {temp}°C
#     - Humidity: {hum}%

#     The system has flagged this as an unusual reading.
#     """
    
#     em = EmailMessage()
#     em['From'] = EMAIL_SENDER
#     em['Subject'] = subject
#     em.set_content(body)
    
#     # 3. Send the email
#     context = ssl.create_default_context()
#     try:
#         with smtplib.SMTP_SSL('smtp.gmail.com', 465, context=context) as smtp:
#             smtp.login(EMAIL_SENDER, EMAIL_PASSWORD)
            
#             # Send to all recipients.
#             # We add the sender to the recipient list for BCC.
#             # Using BCC means subscribers don't see each other's emails.
#             smtp.sendmail(EMAIL_SENDER, [EMAIL_SENDER] + recipients, em.as_string())
        
#         print("  Email sent successfully.")
#         last_email_sent_time = current_time # Reset the timer
        
#     except Exception as e:
#         print(f"  Error: Could not send email: {e}")


# # ======================================================================
# #  MQTT Callback Functions
# # ======================================================================

# def on_connect(client, userdata, flags, rc, properties=None):
#     """Callback for when the client connects to the broker."""
#     if rc == 0:
#         print(f"Connected to MQTT Broker at {MQTT_BROKER_HOST}")
#         # Subscribe to the sensor topic
#         client.subscribe(SENSOR_TOPIC)
#         print(f"Subscribed to sensor topic: {SENSOR_TOPIC}")
#     else:
#         print(f"Failed to connect, return code {rc}")

# def on_message(client, userdata, msg):
#     """
#     Callback for when a message is received from the sensor.
#     This is where the magic happens.
#     """
#     try:
#         # 1. Decode the message (e.g., '{"temperature":27.4,"humidity":53.0}')
#         payload = msg.payload.decode('utf-8')
#         data = json.loads(payload)
        
#         temp = data['temperature']
#         hum = data['humidity']

#         # 2. Prepare data for the model
#         data_to_check = pd.DataFrame(
#             [[temp, hum]], 
#             columns=["temperature", "humidity"]
#         )

#         # 3. Check for anomaly
#         result = model.predict(data_to_check)[0] # -1 for anomaly, 1 for normal

#         # 4. Publish the result to the LED topic
#         if result == -1:
#             print(f"--> ANOMALY DETECTED: Temp={temp}C, Hum={hum}%  ...  Publishing '1' to {LED_TOPIC}")
#             client.publish(LED_TOPIC, "1")
#         else:
#             print(f"    Normal reading: Temp={temp}C, Hum={hum}%  ...  Publishing '0' to {LED_TOPIC}")
#             client.publish(LED_TOPIC, "0")

#     except Exception as e:
#         print(f"Error processing message: {e}")

# # ======================================================================
# #  Main Execution
# # ======================================================================

# # Set up the MQTT client
# client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
# client.on_connect = on_connect
# client.on_message = on_message

# # Connect and loop forever
# try:
#     client.connect(MQTT_BROKER_HOST, MQTT_BROKER_PORT, 60)
#     client.loop_forever() # This blocks the script, keeping it running
# except KeyboardInterrupt:
#     print("Monitor stopped.")
# except Exception as e:
#     print(f"Connection failed: {e}")


# anomaly_monitor.py

import paho.mqtt.client as mqtt
import joblib
import pandas as pd
import json
import os

# --- Configuration (from model_handler.py) ---
# MQTT_BROKER_HOST = "test.mosquitto.org"
MQTT_BROKER_HOST = "broker.hivemq.com"

MQTT_BROKER_PORT = 1883

# 1. TOPIC TO LISTEN TO (from the ESP)
SENSOR_TOPIC = "weather/station1" 

# 2. TOPIC TO PUBLISH TO (for the LED)
LED_TOPIC = "utsav/weather/led_control"

# Path to the trained model
MODEL_DIR = "saved_model"
ANOMALY_MODEL_PATH = os.path.join(MODEL_DIR, "anomaly_model.joblib")

# --- Load the Anomaly Model ---
if not os.path.exists(ANOMALY_MODEL_PATH):
    print(f"Error: Model file not found at {ANOMALY_MODEL_PATH}")
    print("Please run the /train_anomaly endpoint on your server first!")
    exit()

print(f"Loading anomaly model from {ANOMALY_MODEL_PATH}...")
model = joblib.load(ANOMALY_MODEL_PATH)
print("Model loaded successfully. Starting monitor...")

# ======================================================================
#  MQTT Callback Functions
# ======================================================================

def on_connect(client, userdata, flags, rc, properties=None):
    """Callback for when the client connects to the broker."""
    if rc == 0:
        print(f"Connected to MQTT Broker at {MQTT_BROKER_HOST}")
        # Subscribe to the sensor topic
        client.subscribe(SENSOR_TOPIC)
        print(f"Subscribed to sensor topic: {SENSOR_TOPIC}")
    else:
        print(f"Failed to connect, return code {rc}")

def on_message(client, userdata, msg):
    """
    Callback for when a message is received from the sensor.
    """
    try:
        # 1. Decode the message (e.g., '{"temperature":27.4,"humidity":53.0}')
        payload = msg.payload.decode('utf-8')
        data = json.loads(payload)
        
        temp = data['temperature']
        hum = data['humidity']

        # 2. Prepare data for the model
        data_to_check = pd.DataFrame(
            [[temp, hum]], 
            columns=["temperature", "humidity"]
        )

        # 3. Check for anomaly
        result = model.predict(data_to_check)[0] # -1 for anomaly, 1 for normal

        # 4. Publish the result to the LED topic
        if result == -1:
            print(f"--> ANOMALY DETECTED: Temp={temp}C, Hum={hum}%  ...  Publishing '1' to {LED_TOPIC}")
            client.publish(LED_TOPIC, "1")
        else:
            print(f"    Normal reading: Temp={temp}C, Hum={hum}%  ...  Publishing '0' to {LED_TOPIC}")
            client.publish(LED_TOPIC, "0")

    except Exception as e:
        print(f"Error processing message: {e}")

# ======================================================================
#  Main Execution
# ======================================================================

# Set up the MQTT client
client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
client.on_connect = on_connect
client.on_message = on_message

# Connect and loop forever
try:
    client.connect(MQTT_BROKER_HOST, MQTT_BROKER_PORT, 60)
    client.loop_forever() # This blocks the script, keeping it running
except KeyboardInterrupt:
    print("Monitor stopped.")
except Exception as e:
    print(f"Connection failed: {e}")