"""
app.py — Flask Backend for Fake Review Detector
================================================
Endpoints:
  GET  /              → Serve the web UI
  POST /predict       → Predict fake/genuine for a review
  GET  /metrics       → Return model training metrics
  GET  /health        → Health check
"""

import os
import sys
import json

from flask import Flask, render_template, request, jsonify

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from utils.model_utils import predict_review, load_artifacts

app = Flask(__name__)

# Pre-load model on startup
print("🔄 Loading model...")
try:
    load_artifacts()
    print("✅ Model loaded successfully")
except FileNotFoundError as e:
    print(f"⚠️  {e}")
    print("   Run `python train_model.py` from the project root first.")


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    POST /predict
    Body: { "review": "..." }
    Returns: prediction result JSON
    """
    data = request.get_json(silent=True) or {}
    review_text = data.get("review", "").strip()
    
    if not review_text:
        return jsonify({"error": "No review text provided"}), 400
    
    if len(review_text) < 10:
        return jsonify({"error": "Review is too short (min 10 characters)"}), 400
    
    if len(review_text) > 5000:
        return jsonify({"error": "Review is too long (max 5000 characters)"}), 400
    
    try:
        result = predict_review(review_text)
        return jsonify(result)
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 503
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500


@app.route("/metrics")
def metrics():
    """GET /metrics — Return saved model comparison metrics."""
    metrics_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "model", "model_metrics.json"
    )
    
    if not os.path.exists(metrics_path):
        return jsonify({"error": "Metrics not found. Run training first."}), 404
    
    with open(metrics_path) as f:
        data = json.load(f)
    
    return jsonify(data)


@app.route("/health")
def health():
    """GET /health — Health check."""
    from utils.model_utils import _model
    return jsonify({
        "status": "ok",
        "model_loaded": _model is not None
    })


# ─── Entry Point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
