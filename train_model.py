"""
train_model.py
==============
Complete ML training pipeline for Fake Review Detection.

Usage:
    python train_model.py

This script:
1. Loads/generates the dataset
2. Preprocesses text
3. Extracts TF-IDF features
4. Trains Logistic Regression, Naive Bayes, and Random Forest
5. Evaluates all models and selects the best
6. Saves the best model + vectorizer to /model/
7. Prints a full evaluation report
"""

import os
import sys
import json
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
from sklearn.pipeline import Pipeline

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))
from utils.preprocessing import preprocess_text

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(__file__)
DATA_PATH   = os.path.join(BASE_DIR, "data", "reviews_dataset.csv")
MODEL_DIR   = os.path.join(BASE_DIR, "model")
os.makedirs(MODEL_DIR, exist_ok=True)


# ─── 1. Load Dataset ──────────────────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        print("📦 Dataset not found. Generating synthetic dataset...")
        sys.path.insert(0, os.path.join(BASE_DIR, "data"))
        from generate_dataset import generate_dataset
        generate_dataset(n_samples=2000, output_path=path)
    
    df = pd.read_csv(path)
    print(f"✅ Loaded {len(df)} reviews")
    print(f"   Label distribution:\n{df['label'].value_counts().to_string()}")
    return df


# ─── 2. Preprocess ────────────────────────────────────────────────────────────
def preprocess_dataset(df: pd.DataFrame) -> pd.DataFrame:
    print("\n🔄 Preprocessing text...")
    df = df.dropna(subset=['review_text', 'label']).copy()
    df['processed_text'] = df['review_text'].apply(preprocess_text)
    df = df[df['processed_text'].str.len() > 0]
    print(f"   Samples after cleaning: {len(df)}")
    return df


# ─── 3. Feature Extraction ────────────────────────────────────────────────────
def create_vectorizer():
    return TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),       # Unigrams + bigrams
        min_df=2,                  # At least 2 docs
        max_df=0.95,               # Not in >95% docs
        sublinear_tf=True,         # Apply log normalization
    )


# ─── 4. Model Definitions ─────────────────────────────────────────────────────
def get_models():
    return {
        "Logistic Regression": LogisticRegression(
            C=1.0,
            max_iter=1000,
            solver='lbfgs',
            random_state=42
        ),
        "Naive Bayes": MultinomialNB(
            alpha=0.1
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1
        ),
    }


# ─── 5. Evaluation ────────────────────────────────────────────────────────────
def evaluate_model(name, model, X_train, X_test, y_train, y_test):
    """Train and evaluate a single model. Returns metrics dict."""
    start = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start
    
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    acc   = accuracy_score(y_test, y_pred)
    prec  = precision_score(y_test, y_pred, zero_division=0)
    rec   = recall_score(y_test, y_pred, zero_division=0)
    f1    = f1_score(y_test, y_pred, zero_division=0)
    cm    = confusion_matrix(y_test, y_pred).tolist()
    
    print(f"\n{'─'*50}")
    print(f"  Model: {name}")
    print(f"{'─'*50}")
    print(f"  Accuracy:  {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall:    {rec:.4f}")
    print(f"  F1 Score:  {f1:.4f}")
    print(f"  Train time: {train_time:.2f}s")
    print(f"\n  Confusion Matrix:")
    print(f"    TN={cm[0][0]}  FP={cm[0][1]}")
    print(f"    FN={cm[1][0]}  TP={cm[1][1]}")
    print(f"\n  Classification Report:")
    report = classification_report(y_test, y_pred, target_names=["Genuine", "Fake"])
    for line in report.split('\n'):
        print(f"    {line}")
    
    return {
        "name": name,
        "model": model,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "confusion_matrix": cm,
        "train_time": train_time,
    }


# ─── 6. Cross-Validation ──────────────────────────────────────────────────────
def run_cross_validation(model, X, y, cv=5):
    scores = cross_val_score(model, X, y, cv=cv, scoring='f1', n_jobs=-1)
    return scores.mean(), scores.std()


# ─── 7. Save Artifacts ────────────────────────────────────────────────────────
def save_artifacts(best_model, vectorizer, results):
    joblib.dump(best_model, os.path.join(MODEL_DIR, "best_model.pkl"))
    joblib.dump(vectorizer,  os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
    
    # Save metrics for dashboard display
    metrics_to_save = []
    for r in results:
        metrics_to_save.append({
            "name": r["name"],
            "accuracy":  round(r["accuracy"], 4),
            "precision": round(r["precision"], 4),
            "recall":    round(r["recall"], 4),
            "f1_score":  round(r["f1_score"], 4),
            "confusion_matrix": r["confusion_matrix"],
        })
    
    with open(os.path.join(MODEL_DIR, "model_metrics.json"), "w") as f:
        json.dump(metrics_to_save, f, indent=2)
    
    print(f"\n✅ Model saved to {MODEL_DIR}/best_model.pkl")
    print(f"✅ Vectorizer saved to {MODEL_DIR}/tfidf_vectorizer.pkl")
    print(f"✅ Metrics saved to {MODEL_DIR}/model_metrics.json")


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  FAKE REVIEW DETECTOR — Training Pipeline")
    print("=" * 60)
    
    # 1. Load data
    df = load_data(DATA_PATH)
    
    # 2. Preprocess
    df = preprocess_dataset(df)
    
    # 3. Split
    X_text = df['processed_text'].values
    y      = df['label'].values
    
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X_text, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n📊 Train size: {len(X_train_text)}, Test size: {len(X_test_text)}")
    
    # 4. Vectorize
    print("\n🔢 Extracting TF-IDF features...")
    vectorizer = create_vectorizer()
    X_train = vectorizer.fit_transform(X_train_text)
    X_test  = vectorizer.transform(X_test_text)
    print(f"   Feature matrix: {X_train.shape[0]} samples × {X_train.shape[1]} features")
    
    # 5. Train & evaluate all models
    print("\n🤖 Training models...")
    models  = get_models()
    results = []
    
    for name, model in models.items():
        result = evaluate_model(name, model, X_train, X_test, y_train, y_test)
        
        # Cross-validation
        cv_mean, cv_std = run_cross_validation(model, X_train, y_train)
        result["cv_f1_mean"] = cv_mean
        result["cv_f1_std"]  = cv_std
        print(f"\n  5-Fold CV F1: {cv_mean:.4f} ± {cv_std:.4f}")
        
        results.append(result)
    
    # 6. Select best model
    best = max(results, key=lambda x: x["f1_score"])
    
    print("\n" + "=" * 60)
    print(f"  🏆 Best Model: {best['name']}")
    print(f"     F1 Score:  {best['f1_score']:.4f}")
    print(f"     Accuracy:  {best['accuracy']:.4f}")
    print("=" * 60)
    
    # 7. Save artifacts
    save_artifacts(best["model"], vectorizer, results)
    
    # 8. Quick prediction test
    print("\n🔍 Quick Prediction Test:")
    test_cases = [
        ("This product is absolutely amazing! Best purchase ever! 5 stars!!!", "Expected: FAKE"),
        ("Works fine. The color was slightly different than pictured but I don't mind.", "Expected: GENUINE"),
        ("Incredible beyond words! Changed my life completely! Buy now!!!", "Expected: FAKE"),
    ]
    
    for text, expected in test_cases:
        processed = preprocess_text(text)
        X = vectorizer.transform([processed])
        pred = best["model"].predict(X)[0]
        prob = best["model"].predict_proba(X)[0]
        label = "FAKE" if pred == 1 else "GENUINE"
        print(f"\n  Review:   {text[:60]}...")
        print(f"  {expected}")
        print(f"  Got:      {label} (Fake: {prob[1]*100:.1f}%, Genuine: {prob[0]*100:.1f}%)")
    
    print("\n✅ Training complete!")


if __name__ == "__main__":
    main()
