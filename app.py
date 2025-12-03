# app.py

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import model_handler
import os
app = Flask(__name__)
CORS(app) # Enable Cross-Origin Resource Sharing

@app.route('/train', methods=['POST'])
def trigger_training():
    print("Received request to train model...")
    result = model_handler.train_model()
    return jsonify(result)

@app.route('/forecast', methods=['GET'])
def get_forecast():
    try:
        hours = int(request.args.get('hours', 6))
        print(f"Received request for {hours}-hour forecast...")
        result = model_handler.generate_forecast(hours)
        return jsonify(result)
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route('/validate', methods=['GET'])
def get_validation():
    """
    Triggers the real-time forecast validation.
    Compares generated forecasts vs. actual sensor data.
    """
    try:
        # Check for the 'hours' query parameter, default to 6
        hours = int(request.args.get('hours', 6))
        print(f"Received request for validation for last {hours} hours...")
        result = model_handler.validate_realtime_forecasts(hours)
        return jsonify(result)
    except Exception as e:
        print(f"Error during validation: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500
# -----------------------------
# 
# ======================================================================
#  NEW ENDPOINT: Get Historical Plot
# ======================================================================
#
@app.route('/plot/history', methods=['GET'])
def get_history_plot():
    """
    Generates and returns a plot of historical sensor data.
    """
    try:
        days = int(request.args.get('days', 7))
        result = model_handler.plot_historical_data(days)
        
        if result["status"] == "success":
            # Send the image file back to the browser
            plot_path = os.path.join(os.getcwd(), result["plot_path"])
            return send_file(plot_path, mimetype='image/png')
        else:
            return jsonify(result), 404
            
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500
# -----------------------------

# 
# ======================================================================
#  NEW ENDPOINT: Train Anomaly Model
# ======================================================================
#
@app.route('/train_anomaly', methods=['POST'])
def trigger_anomaly_training():
    """
    Triggers training for the IsolationForest anomaly model.
    """
    print("Received request to train anomaly model...")
    result = model_handler.train_anomaly_model()
    return jsonify(result)
# -----------------------------


# ======================================================================
#  NEW ENDPOINT: Anomaly Detection
# ======================================================================
#
@app.route('/check_anomaly', methods=['POST'])
def trigger_anomaly_check():
    """
    Triggers the anomaly check and actuation function.
    This can be called by a scheduler or by the ESP32 itself.
    """
    try:
        result = model_handler.check_anomaly_and_alert()
        return jsonify(result)
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500
# -----------------------------

@app.route('/latest-status', methods=['GET'])
def get_latest_status_data():
    """
    Gets the latest sensor reading and the latest forecast.
    """
    try:
        result = model_handler.get_latest_status()
        return jsonify(result)
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/get_chart_data', methods=['GET'])
def get_chart_data():
    """
    Gets historical and forecast data for a specified time range.
    """
    try:
        # Get time range from query param, default to -1h
        time_range = request.args.get('range', '-1h')
        result = model_handler.get_chart_data(time_range)
        return jsonify(result)
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# 
# ======================================================================
#  ADD THIS NEW ENDPOINT FOR EMAIL SUBSCRIPTIONS
# ======================================================================
#
@app.route('/subscribe', methods=['POST'])
def subscribe_email():
    """
    Receives an email from the website and adds it to the subscriber list.
    """
    try:
        data = request.get_json()
        if not data or 'email' not in data:
            return jsonify({"status": "error", "message": "No email provided"}), 400
        
        email = data['email']
        result = model_handler.add_subscriber(email)
        
        if result["status"] == "success":
            return jsonify(result)
        else:
            return jsonify(result), 500
            
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500
# -----------------------------






# app.py

# ... (your other imports and app setup) ...

# ======================================================================
#  ADD THESE NEW ENDPOINTS FOR DATA EXPLORATION
# ======================================================================

@app.route('/table/columns', methods=['GET'])
def get_columns():
    """
    Gets the column names for a specified measurement.
    Query Parameter: ?measurement=mqtt_consumer
    """
    try:
        measurement = request.args.get('measurement')
        if not measurement:
            return jsonify({"status": "error", "message": "Measurement parameter is required."}), 400
        
        result = model_handler.get_table_columns(measurement)
        return jsonify(result)
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/table/data', methods=['GET'])
def get_table_data():
    """
    Gets the complete data for a specified measurement and time range.
    Query Parameters: ?measurement=mqtt_consumer&range=-1h
    """
    try:
        measurement = request.args.get('measurement')
        time_range = request.args.get('range', '-24h') # Default to -24h if not provided
        
        if not measurement:
            return jsonify({"status": "error", "message": "Measurement parameter is required."}), 400
            
        result = model_handler.get_complete_table(measurement, time_range)
        return jsonify(result)
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# ... (your other existing endpoints and the main execution block) ...

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080)
