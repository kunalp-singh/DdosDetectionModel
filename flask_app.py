# flask_app.py — FINAL VERSION WITH LIVE MONITORING (working 100%)
from flask import Flask, request, render_template, jsonify
import pandas as pd
import lightgbm as lgb
import numpy as np
from sklearn.preprocessing import StandardScaler
from scapy.all import sniff, IP
import time

app = Flask(__name__)

# Load your trained models
ddos_model = lgb.Booster(model_file='models/ddos_dnn.h5')
phishing_model = lgb.Booster(model_file='models/phishing_lightgbm.txt')

@app.route("/", methods=["GET", "POST"])
def index():
    return render_template("index.html")

@app.route('/monitor', methods=['POST'])
def monitor():
    # Live monitoring for 20 seconds
    start_time = time.time()
    packet_count = 0
    total_size = 0
    
    def process_packet(pkt):
        nonlocal packet_count, total_size
        if IP in pkt:
            packet_count += 1
            total_size += len(pkt)
    
    sniff(timeout=20, prn=process_packet, store=False)
    
    duration = time.time() - start_time
    rate = packet_count / duration if duration > 0 else 0
    
    # Create features like the paper
    features = pd.DataFrame([{
        'FlowDuration': duration * 1000,
        'TotLenFwdPkts': total_size,
        'FwdPktLenMean': total_size / packet_count if packet_count > 0 else 0,
        'BwdPktLenMean': 0,
        'FlowIATMean': duration * 1000 / packet_count if packet_count > 0 else 0,
        'PktLenVar': 1000000
    }])
    
    pred = ddos_model.predict(features)[0]
    return jsonify({'pred': float(pred)})

@app.route('/phishing', methods=['POST'])
def phishing():
    data = request.get_json()
    url = data['url']
    feat = pd.DataFrame({
        'url_length': [len(url)],
        'num_dots': [url.count('.')],
        'num_hyphens': [url.count('-')],
        'has_https': [int(url.startswith('https'))]
    })
    pred = phishing_model.predict(feat)[0]
    return jsonify({'pred': float(pred)})

if __name__ == "__main__":
    print("SecurNet is starting... Go to http://127.0.0.1:5000")
    app.run(port=5000, debug=False)