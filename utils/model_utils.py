"""
Model Utilities
================
Helper functions for model loading, prediction, and explainability.
"""

import os
import joblib
import numpy as np
from utils.preprocessing import preprocess_text, extract_features

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "model")

# Cached model artifacts
_model = None
_vectorizer = None


def load_artifacts():
    """Load the trained model and vectorizer from disk."""
    global _model, _vectorizer
    
    model_path = os.path.join(MODEL_DIR, "best_model.pkl")
    vectorizer_path = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run `python train_model.py` first."
        )
    
    _model = joblib.load(model_path)
    _vectorizer = joblib.load(vectorizer_path)
    return _model, _vectorizer


def get_artifacts():
    """Return cached artifacts, loading if needed."""
    if _model is None or _vectorizer is None:
        load_artifacts()
    return _model, _vectorizer


def predict_review(review_text: str) -> dict:
    """
    Predict whether a review is fake or genuine.
    
    Returns:
        dict with keys: label, confidence, probability_fake,
                        probability_genuine, features, top_words
    """
    model, vectorizer = get_artifacts()
    
    # Preprocess
    processed = preprocess_text(review_text)
    
    # Vectorize
    X = vectorizer.transform([processed])
    
    # Predict
    prediction = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]
    
    prob_genuine = float(probabilities[0])
    prob_fake = float(probabilities[1])
    
    # Label
    label = "FAKE" if prediction == 1 else "GENUINE"
    confidence = max(prob_fake, prob_genuine) * 100
    
    # Feature importance (explainability)
    top_words = get_top_words(model, vectorizer, processed, prediction)
    
    # Linguistic features
    linguistic = extract_features(review_text)
    
    return {
        "label": label,
        "confidence": round(confidence, 2),
        "probability_fake": round(prob_fake * 100, 2),
        "probability_genuine": round(prob_genuine * 100, 2),
        "top_words": top_words,
        "linguistic_features": linguistic,
        "processed_text": processed,
    }


def get_top_words(model, vectorizer, processed_text: str, prediction: int, top_n: int = 10) -> list:
    """
    Extract the top TF-IDF words most influencing the prediction.
    Works for Logistic Regression (coefficients) and other linear models.
    """
    try:
        feature_names = vectorizer.get_feature_names_out()
        X = vectorizer.transform([processed_text])
        tfidf_scores = X.toarray()[0]
        
        # Get model coefficients for the predicted class
        if hasattr(model, 'coef_'):
            # Logistic Regression
            if prediction == 1:
                coef = model.coef_[0]
            else:
                coef = -model.coef_[0]
            
            # Score = tfidf * coefficient (contribution to fake class)
            word_scores = tfidf_scores * coef
            
            # Get non-zero features only
            nonzero_idx = np.where(tfidf_scores > 0)[0]
            if len(nonzero_idx) == 0:
                return []
            
            top_idx = nonzero_idx[np.argsort(word_scores[nonzero_idx])[::-1][:top_n]]
            
            return [
                {
                    "word": feature_names[i],
                    "score": round(float(word_scores[i]), 4),
                    "direction": "fake" if word_scores[i] > 0 else "genuine"
                }
                for i in top_idx
            ]
        
        elif hasattr(model, 'feature_importances_'):
            # Random Forest
            importances = model.feature_importances_
            nonzero_idx = np.where(tfidf_scores > 0)[0]
            if len(nonzero_idx) == 0:
                return []
            
            scored = [(feature_names[i], float(importances[i] * tfidf_scores[i])) for i in nonzero_idx]
            scored.sort(key=lambda x: -x[1])
            return [{"word": w, "score": round(s, 4), "direction": "influential"} for w, s in scored[:top_n]]
    
    except Exception as e:
        pass
    
    return []
