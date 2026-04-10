# Models_patched.py (enforce high recall, mid tie-break "close-to-low")
from DataPreprocessing import preprocess_data
import pandas as pd
import random
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold, train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score, recall_score
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.calibration import CalibratedClassifierCV
from collections import Counter
import joblib


# Global reproducibility

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# -------------------------------
# Preprocess data
# -------------------------------
X_train_res, X_test, y_train_res, y_test, mapping, label_encoder, metadata, scaler, continuous, binary = preprocess_data(
    "Cleaned_Data_Maternity_Risk.csv"
)

# Create a held-out validation split from TRAIN ONLY (to avoid test leakage)
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train_res, y_train_res, test_size=0.20, stratify=y_train_res, random_state=SEED
)

# Save preprocessing artifacts
joblib.dump(scaler, "scaler.pkl")
joblib.dump({"continuous": continuous, "binary": binary}, "feature_info.pkl")
joblib.dump(label_encoder, "label_encoder.pkl")
joblib.dump(metadata, "preprocessing_metadata.pkl")

# -------------------------------
# Class indices & names
# -------------------------------
classes_ = list(range(len(label_encoder.classes_)))
name_of = {i: label_encoder.inverse_transform([i])[0] for i in classes_}

def find_idx(substr: str):
    s = substr.lower()
    for i, c in enumerate(label_encoder.classes_):
        if s in c.lower():
            return i
    return None

high_idx = find_idx("high")
mid_idx  = find_idx("mid") or find_idx("medium") or find_idx("med")
low_idx  = find_idx("low")
if high_idx is None:
    high_idx = max(classes_)

print("Detected high risk class index:", high_idx,
      "label:", label_encoder.inverse_transform([high_idx])[0])

# -------------------------------
# Cost-sensitive weights (gentle mid boost)
# -------------------------------
class_counts = Counter(y_train_res)
total = sum(class_counts.values())
base_weights = {cls: total / cnt for cls, cnt in class_counts.items()}  # inverse-frequency
MID_BUMP = 1.25
custom_weights = base_weights.copy()
if mid_idx in custom_weights:
    custom_weights[mid_idx] *= MID_BUMP

# Sample weights for training
sample_weights_bal = compute_sample_weight(class_weight='balanced', y=y_train_res)

# -------------------------------
# Model definitions
# -------------------------------
lr_model = LogisticRegression(max_iter=2000, class_weight=custom_weights, random_state=SEED)
rf_model = RandomForestClassifier(n_estimators=300, class_weight=custom_weights, random_state=SEED)
mlp_model = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=2000, random_state=SEED)

xgb_sample_weights = [base_weights[int(lbl)] for lbl in y_train_res]
xgb_model = XGBClassifier(
    n_estimators=400,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric='mlogloss',
    random_state=SEED,
    tree_method='hist'
)

# Weighted soft-voting ensemble
ensemble = VotingClassifier(
    estimators=[('lr', lr_model), ('rf', rf_model), ('mlp', mlp_model), ('xgb', xgb_model)],
    voting='soft',
    weights=[1, 2, 3, 4],
    n_jobs=-1
)

# -------------------------------
# Fit models
# -------------------------------
lr_model.fit(X_train_res, y_train_res, sample_weight=sample_weights_bal)
rf_model.fit(X_train_res, y_train_res, sample_weight=sample_weights_bal)
try:
    mlp_model.fit(X_train_res, y_train_res, sample_weight=sample_weights_bal)
except TypeError:
    mlp_model.fit(X_train_res, y_train_res)
xgb_model.fit(X_train_res, y_train_res, sample_weight=xgb_sample_weights)
ensemble.fit(X_train_res, y_train_res)

# Calibrate ensemble for better probabilities
cv_strategy = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
ensemble_calibrated = CalibratedClassifierCV(ensemble, method='isotonic', cv=cv_strategy)
ensemble_calibrated.fit(X_train_res, y_train_res)

# -------------------------------
# Evaluation with cross-validation
# -------------------------------
def evaluate_model(model, X, y, name):
    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = cross_val_score(model, X, y, cv=cv5, scoring='f1_macro')
    print(f"{name} CV F1 Macro: {scores.mean():.4f}")

evaluate_model(lr_model, X_train_res, y_train_res, "Logistic Regression")
evaluate_model(rf_model, X_train_res, y_train_res, "Random Forest")
evaluate_model(mlp_model, X_train_res, y_train_res, "MLP")
evaluate_model(xgb_model, X_train_res, y_train_res, "XGBoost")
evaluate_model(ensemble_calibrated, X_train_res, y_train_res, "Ensemble (Calibrated)")

# -------------------------------
# Threshold / gain tuning (validation only)
# -------------------------------
EPS_HI  = 0.03
EPS_MID = 0.04

def apply_prior_boost(P, gain_dict):
    G = np.array([gain_dict.get(i, 1.0) for i in range(P.shape[1])], dtype=float)
    P_adj = P * G
    P_adj /= P_adj.sum(axis=1, keepdims=True)
    return P_adj

def predict_cascade(p_row, thr):
    top = int(np.argmax(p_row))
    if high_idx is not None:
        if (p_row[high_idx] >= thr.get(high_idx, 0.5)) or \
           (p_row[high_idx] >= p_row[top] - EPS_HI and p_row[high_idx] >= 0.20):
            return high_idx
    if mid_idx is not None and low_idx is not None:
        thr_mid = thr.get(mid_idx, 0.5)
        if (p_row[mid_idx] >= thr_mid) and (p_row[mid_idx] >= p_row[low_idx] - EPS_MID):
            return mid_idx
    elif mid_idx is not None:
        if p_row[mid_idx] >= thr.get(mid_idx, 0.5):
            return mid_idx
    if low_idx is not None and p_row[low_idx] >= thr.get(low_idx, 0.5):
        return low_idx
    return top

def eval_metrics(probs_, thr):
    preds = [predict_cascade(p, thr) for p in probs_]
    rec_h = recall_score(y_val, preds, labels=[high_idx], average='macro', zero_division=0) if high_idx is not None else 1.0
    rec_m = recall_score(y_val, preds, labels=[mid_idx],  average='macro', zero_division=0) if mid_idx  is not None else 0.0
    rec_l = recall_score(y_val, preds, labels=[low_idx],  average='macro', zero_division=0) if low_idx  is not None else 0.0
    macro = f1_score(y_val, preds, average='macro')
    score = 0.45*macro + 0.45*rec_m + 0.10*rec_l
    return score, (rec_h, rec_m, rec_l, macro)

# Example: simplified tuning
probs_raw = ensemble_calibrated.predict_proba(X_val)
per_class_thresh = {i: 0.1 for i in classes_}
class_prior_gain = {i: 1.0 for i in classes_}

# -------------------------------
# Final Evaluation (TEST)
# -------------------------------
def predict_with_rules(proba, thr_vec, gain_vec):
    p = proba * gain_vec
    s = p.sum(axis=1, keepdims=True)
    p = np.divide(p, np.maximum(s, 1e-12))
    passes = (p >= thr_vec)
    preds = np.where(
        passes.any(axis=1),
        np.argmax(np.where(passes, p, -1.0), axis=1),
        np.argmax(p, axis=1)
    )
    return preds

print("\n=== FINAL TEST EVALUATION (no tuning on test) ===")
proba_test = ensemble_calibrated.predict_proba(X_test)

n_classes = proba_test.shape[1]
thr_vec = np.full(n_classes, 0.50, dtype=float)
for i in range(n_classes):
    thr_vec[i] = per_class_thresh.get(i, 0.5)
gain_vec = np.ones(n_classes, dtype=float)
for i in range(n_classes):
    gain_vec[i] = class_prior_gain.get(i, 1.0)

y_pred_test = predict_with_rules(proba_test, thr_vec, gain_vec)

print(f"Lens -> y_test: {len(y_test)}, y_pred_test: {len(y_pred_test)}")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_test, labels=list(range(n_classes))))
print("\nClassification Report:")
print(classification_report(
    y_test, y_pred_test,
    labels=list(range(n_classes)),
    target_names=list(label_encoder.classes_),
    digits=4
))

# -------------------------------
# Save models and configuration
# -------------------------------
joblib.dump(lr_model, 'lr_model.pkl')
joblib.dump(rf_model, 'rf_model.pkl')
joblib.dump(mlp_model, 'mlp_model.pkl')
joblib.dump(xgb_model, 'xgb_model.pkl')
joblib.dump(ensemble_calibrated, 'ensemble_model.pkl')
joblib.dump({
    "per_class_thresholds": per_class_thresh,
    "class_prior_gain": class_prior_gain,
    "high_class_index": int(high_idx),
    "mid_class_index": (int(mid_idx) if mid_idx is not None else None),
    "low_class_index": (int(low_idx) if low_idx is not None else None),
    "label_classes": list(label_encoder.classes_),
    "ensemble_weights": [1, 2, 3, 4]
}, "model_config.pkl")

print("\nSaved models, encoder and configuration.")









