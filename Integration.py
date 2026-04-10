import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from datetime import datetime
from Rules import apply_rules  
try:
    import shap
    SHAP_OK = True
except Exception:
    SHAP_OK = False


st.sidebar.header("Prediction Settings")

USE_PRIOR_GAIN = st.sidebar.checkbox(
    "Use class prior gain (from training)",
    value=True,
    help="Turn off to see pure calibrated ensemble probabilities (no class reweighting).",
)
USE_FUZZY = st.sidebar.checkbox(
    "Use fuzzy blending",
    value=True,
    help="Blend calibrated ML probabilities with fuzzy risk scores.",
)
ALPHA = st.sidebar.slider(
    "Fuzzy weight α",
    min_value=0.0, max_value=1.0, value=0.25, step=0.05,
    help="Final = (1-α)*ML + α*Fuzzy. Set 0 for ML-only, 1 for Fuzzy-only."
)
APPLY_RULES = st.sidebar.checkbox(
    "Apply clinical rule overrides",
    value=True,
    help="Turn off to inspect the raw model decision without rule caps/overrides.",
)
EXPLAIN = st.sidebar.checkbox(
    "Explain with SHAP (XGBoost)",
    value=True,
    help="Requires xgb_model.pkl and the 'shap' package; shows top features.",
)
SHOW_FUZZY_MEMBERSHIP = st.sidebar.checkbox(
    "Show fuzzy memberships table",
    value=False,
    help="Display per-feature fuzzy set memberships (Low/Mid/High).",
)

st.sidebar.markdown("---")
ABSTAIN_ENABLE = st.sidebar.checkbox(
    "Enable uncertainty-based ABSTAIN",
    value=False,
    help="If confidence is low and margin is small (or entropy high), system abstains and refers to clinician."
)
MAXP_MIN = st.sidebar.slider(
    "ABSTAIN: min max probability",
    min_value=0.40, max_value=0.90, value=0.55, step=0.01
)
MARGIN_MIN = st.sidebar.slider(
    "ABSTAIN: min margin (top1 - top2)",
    min_value=0.00, max_value=0.50, value=0.15, step=0.01
)
ENTROPY_MAX = st.sidebar.slider(
    "ABSTAIN: max entropy",
    min_value=0.50, max_value=1.50, value=1.02, step=0.01,
    help="Higher = more tolerant. ln(3)≈1.099 for 3 classes."
)
NEVER_ABSTAIN_ON_HIGH = st.sidebar.checkbox(
    "Never abstain when predicted High",
    value=True,
    help="Safety-first: if the model's top class is High, do not abstain."
)

st.title("Pregnancy Risk Prediction System")

ensemble = joblib.load("ensemble_model.pkl")           
scaler = joblib.load("scaler.pkl")
info = joblib.load("feature_info.pkl")                  
continuous = info["continuous"]
binary = info["binary"]

label_encoder = joblib.load("label_encoder.pkl")
model_config = joblib.load("model_config.pkl")
_ = joblib.load("preprocessing_metadata.pkl") if os.path.exists("preprocessing_metadata.pkl") else {}

high_idx = model_config.get("high_class_index", None)
mid_idx  = model_config.get("mid_class_index", None)
low_idx  = model_config.get("low_class_index", None)

class_prior_gain = model_config.get("class_prior_gain", {})

try:
    xgb_model = joblib.load("xgb_model.pkl")
except Exception:
    xgb_model = None

# Display mapping
risk_mapping = {i: label_encoder.inverse_transform([i])[0].title()
                for i in range(len(label_encoder.classes_))}


st.header("Enter Patient Details")
c1, c2, c3 = st.columns(3)

with c1:
    patient_name = st.text_input("Patient Name", value="")
    age = st.number_input("Age (years)", min_value=18, max_value=60, value=25)

    # Glucose unit toggle
    glucose_unit = st.selectbox("Blood Glucose Unit", ["mg/dL", "mmol/L"])
    # Reasonable ranges for either unit
    if glucose_unit == "mg/dL":
        bs_input = st.number_input("Blood Glucose (mg/dL)", min_value=1.0, max_value=600.0, value=90.0)
    else:
        bs_input = st.number_input("Blood Glucose (mmol/L)", min_value=0.1, max_value=33.0, value=5.0)

with c2:
    systolic_bp = st.number_input("Systolic BP (mmHg)", min_value=0, max_value=300, value=120)

    # Temperature unit toggle
    temp_unit = st.selectbox("Temperature Unit", ["°F", "°C"])
    if temp_unit == "°F":
        temp_input = st.number_input("Body Temperature (°F)", min_value=80.0, max_value=110.0, value=98.6)
    else:
        temp_input = st.number_input("Body Temperature (°C)", min_value=30.0, max_value=45.0, value=37.0)

with c3:
    diastolic_bp = st.number_input("Diastolic BP (mmHg)", min_value=0, max_value=200, value=80)
    heart_rate = st.number_input("Heart Rate (bpm)", min_value=20, max_value=220, value=80)


def compute_binary_flags(sbp, dbp, body_temp_c, hr, bs_mmol, pulse_pressure, map_val):
    is_hyp = int((sbp >= 140) or (dbp >= 90))
    is_febrile = int(body_temp_c >= 38.0)
    is_tach = int(hr >= 100)
    is_hypergly = int(bs_mmol >= 10.0)
    # include only if training had them (DataPreprocessing added them)
    is_pulse_wide = int(pulse_pressure >= 60)
    is_map_high = int(map_val >= 105)
    is_multi = int((is_hyp + is_febrile + is_tach + is_hypergly) >= 2)
    return {
        "is_hypertensive": is_hyp,
        "is_febrile": is_febrile,
        "is_tachycardic": is_tach,
        "is_hyperglycemic": is_hypergly,
        "is_pulse_wide": is_pulse_wide,
        "is_map_high": is_map_high,
        "is_multi_flagged": is_multi,
    }

def apply_prior_boost(p: np.ndarray, gain: dict, enabled: bool) -> np.ndarray:
    if not enabled:
        return p
    g = np.array([gain.get(i, 1.0) for i in range(len(p))], dtype=float)
    q = p * g
    s = q.sum()
    return (q / s) if s > 0 else p

def _tri(x, a, b, c):
    # triangular membership (a<=b<=c)
    if x <= a or x >= c: return 0.0
    if x == b: return 1.0
    if x < b: return (x - a) / (b - a + 1e-9)
    return (c - x) / (c - b + 1e-9)

def _trap(x, a, b, c, d):
    # trapezoidal membership (a<=b<=c<=d)
    if x <= a or x >= d: return 0.0
    if b <= x <= c: return 1.0
    if a < x < b: return (x - a) / (b - a + 1e-9)
    return (d - x) / (d - c + 1e-9)

def fuzzy_feature_memberships(age, sbp, dbp, glu_mmol, tempC, hr):
    """
    Return per-feature memberships for (low, mid, high).
    Heuristic sets chosen to align with clinical intuition.
    """
    # Age (years)
    age_low  = _trap(age,  18,  20,  30,  32)
    age_mid  = _tri(age,   30,  35,  38)
    age_high = _trap(age,  35,  38,  60,  60)

    # SBP (mmHg)
    sbp_low  = _trap(sbp,   90, 100, 120, 125)
    sbp_mid  = _tri(sbp,   118, 135, 150)
    sbp_high = _trap(sbp,  145, 150, 200, 220)

    # DBP (mmHg)
    dbp_low  = _trap(dbp,   50,  60,  80,  85)
    dbp_mid  = _tri(dbp,    80,  90, 100)
    dbp_high = _trap(dbp,  100, 110, 200, 220)

    # Glucose (mmol/L)
    glu_low  = _trap(glu_mmol, 3.5, 4.0, 5.4, 5.6)
    glu_mid  = _tri(glu_mmol, 5.1, 6.0, 7.0)
    glu_high = _trap(glu_mmol, 6.8, 7.2, 16.7, 16.7)  # 16.7 mmol/L ≈ 300 mg/dL

    # Temperature (°C)
    temp_low  = _trap(tempC, 35.5, 36.0, 37.4, 37.6)
    temp_mid  = _tri(tempC,  37.4, 37.8, 38.4)
    temp_high = _trap(tempC, 38.2, 39.0, 42.0, 42.0)

    # Heart rate (bpm)
    hr_low  = _trap(hr,  55, 60,  95,  99)
    hr_mid  = _tri(hr,   95, 102, 110)
    hr_high = _trap(hr, 110, 120, 200, 220)

    low = np.array([age_low,  sbp_low,  dbp_low,  glu_low,  temp_low,  hr_low ], dtype=float)
    mid = np.array([age_mid,  sbp_mid,  dbp_mid,  glu_mid,  temp_mid,  hr_mid ], dtype=float)
    high= np.array([age_high, sbp_high, dbp_high, glu_high, temp_high, hr_high], dtype=float)
    return low, mid, high

def fuzzy_risk_probs(age, sbp, dbp, glu_mmol, tempC, hr, weights=None):
    """
    Turn per-feature memberships into fuzzy risk probabilities (low, mid, high).
    weights: optional per-feature importance (default balanced with BP & glucose a bit higher).
    """
    low_m, mid_m, high_m = fuzzy_feature_memberships(age, sbp, dbp, glu_mmol, tempC, hr)
    if weights is None:
        # age, sbp, dbp, glucose, temp, hr
        weights = np.array([0.6, 1.0, 0.9, 1.0, 0.6, 0.6], dtype=float)
    L = float(np.dot(low_m,  weights))
    M = float(np.dot(mid_m,  weights))
    H = float(np.dot(high_m, weights))

    vec = np.array([max(L, 0.0), max(M, 0.0), max(H, 0.0)], dtype=float)
    s = vec.sum()
    return (vec / s).tolist() if s > 0 else [1/3, 1/3, 1/3], (low_m, mid_m, high_m)

def arrange_probs_by_label_order(low_p, mid_p, high_p):
    """Return prob vector aligned to label indices used by the model."""
    K = len(label_encoder.classes_)
    out = np.zeros(K, dtype=float)
    if low_idx  is not None: out[low_idx]  = low_p
    if mid_idx  is not None: out[mid_idx]  = mid_p
    if high_idx is not None: out[high_idx] = high_p
    # If any classes missing, distribute tiny epsilon to keep sum=1
    rem = 1.0 - out.sum()
    if abs(rem) > 1e-9:
        out = out + (rem / K)
    return out

def _counterfactual_tips(features):
    """Small actionable suggestions to move toward lower risk (heuristic)."""
    tips = []
    sbp, dbp = features["SystolicBP"], features["DiastolicBP"]
    glu, tempC, hr = features["BloodGlucose"], features["BodyTemp"], features["HeartRate"]

    if sbp >= 140 or dbp >= 90:
        tips.append("Lower blood pressure (target ≈ 130/85 mmHg) via rest, salt reduction, clinician advice.")
    if glu >= 7.0:
        tips.append("Reduce blood glucose toward 5.6 mmol/L with diet control and medical guidance.")
    if hr >= 100:
        tips.append("Reduce heart rate < 95 bpm (hydration, rest; check for pain/anxiety/fever).")
    if tempC >= 38.0:
        tips.append("Treat fever (seek clinical advice).")
    if not tips:
        tips.append("Maintain current healthy metrics and routine antenatal care.")
    return tips

def _recommended_action(idx):
    if idx == high_idx:
        return "Immediate clinician referral / urgent evaluation."
    if idx == mid_idx:
        return "Close follow-up, monitoring, and risk-factor control."
    return "Routine check and standard antenatal care."


if st.button("Predict Risk"):
    # --- Unit conversion based on selection (standardize to mmol/L and °C) ---
    if glucose_unit == "mg/dL":
        bs_mmol = bs_input / 18.0
    else:  # mmol/L
        bs_mmol = bs_input

    if temp_unit == "°F":
        body_temp_c = (temp_input - 32.0) * 5.0 / 9.0
    else:  # °C
        body_temp_c = temp_input

    # Engineered continuous features (must match training)
    pulse_pressure = systolic_bp - diastolic_bp
    MAP = diastolic_bp + (pulse_pressure / 3.0)

    # Binary flags
    flags = compute_binary_flags(systolic_bp, diastolic_bp, body_temp_c, heart_rate, bs_mmol, pulse_pressure, MAP)

    # Build patient row (exact training column names)
    patient = {
        "Age": age,
        "SystolicBP": systolic_bp,
        "DiastolicBP": diastolic_bp,
        "BS_mmol": bs_mmol,
        "BodyTemp": body_temp_c,
        "HeartRate": heart_rate,
        "PulsePressure": pulse_pressure,
        "MAP": MAP,
    }
    patient.update(flags)
    df = pd.DataFrame([patient])

    st.subheader("Debug: Raw input (standardized to model units before scaling)")
    st.write(df.T)

    # Validate features
    miss_cont = [c for c in continuous if c not in df.columns]
    miss_bin  = [b for b in binary if b not in df.columns]
    if miss_cont or miss_bin:
        st.error(f"Feature mismatch. Missing continuous: {miss_cont}, missing binary: {miss_bin}")
    else:
        # Scale + assemble
        cont_scaled = scaler.transform(df[continuous])
        cont_df = pd.DataFrame(cont_scaled, columns=continuous)
        bin_df = df[binary].astype(int).reset_index(drop=True)
        X = pd.concat([cont_df, bin_df], axis=1)

        st.subheader("Debug: Final input (scaled + binary) sent to model")
        st.write(X.T)
        st.write(f"Columns: {X.columns.tolist()}")
        st.write(f"Shape: {X.shape}")

        # Probabilities (calibrated ensemble)
        try:
            probs_raw = ensemble.predict_proba(X)[0]
            st.caption("Probability source: Calibrated ensemble")
        except Exception as e:
            st.error(f"Model prediction error: {e}")
            raise

        # Apply prior gain (optional)
        probs_ml = apply_prior_boost(probs_raw, class_prior_gain, USE_PRIOR_GAIN)

        # Fuzzy probabilities (Low, Mid, High) → arrange by model's label order
        (low_p, mid_p, high_p), memberships = fuzzy_risk_probs(
            age, systolic_bp, diastolic_bp, bs_mmol, body_temp_c, heart_rate
        )
        probs_fuzzy = arrange_probs_by_label_order(low_p, mid_p, high_p)

        # Show fuzzy memberships if requested
        if SHOW_FUZZY_MEMBERSHIP:
            low_m, mid_m, high_m = memberships
            mem_df = pd.DataFrame(
                {
                    "Feature": ["Age", "SystolicBP", "DiastolicBP", "Glucose(mmol/L)", "Temp(°C)", "HeartRate"],
                    "Low": np.round(low_m, 3),
                    "Mid": np.round(mid_m, 3),
                    "High": np.round(high_m, 3),
                }
            )
            st.markdown("*Fuzzy memberships (per feature)*")
            st.dataframe(mem_df, use_container_width=True)

        # Blend
        if USE_FUZZY and ALPHA > 0.0:
            probs_final = (1 - ALPHA) * probs_ml + ALPHA * probs_fuzzy
            s = probs_final.sum()
            if s > 0:
                probs_final = probs_final / s
            driver = f"ML+Fuzzy (α={ALPHA:.2f})"
        else:
            probs_final = probs_ml
            driver = "ML only"

        # Strict argmax decision on final probabilities
        model_pred = int(np.argmax(probs_final))
        confidence = float(probs_final[model_pred])

        # Uncertainty metrics
        top2 = float(np.partition(probs_final, -2)[-2]) if len(probs_final) >= 2 else 0.0
        margin = confidence - top2
        entropy = -float(np.sum(probs_final * np.log(probs_final + 1e-12)))

        # ABSTAIN decision (optional)
        abstain = False
        if ABSTAIN_ENABLE:
            if NEVER_ABSTAIN_ON_HIGH and (model_pred == high_idx):
                abstain = False
            else:
                abstain = (confidence < MAXP_MIN) and ((margin < MARGIN_MIN) or (entropy > ENTROPY_MAX))

        # Clinical rules (index-aware + reason)
        idx_map = {"high": high_idx, "mid": mid_idx, "low": low_idx}
        features_for_rules = {
            "Age": age,
            "SystolicBP": systolic_bp,
            "DiastolicBP": diastolic_bp,
            "BloodGlucose": bs_mmol,   # mmol/L
            "BodyTemp": body_temp_c,   # °C
            "HeartRate": heart_rate
        }

        if abstain:
            final_pred, reason = None, "ABSTAIN: low confidence / narrow margin / high entropy"
        else:
            if APPLY_RULES:
                try:
                    # Pass probs, confidence, margin so High-protection can work
                    final_pred, reason = apply_rules(
                        features_for_rules,
                        model_pred,
                        idx_map,
                        probs=probs_final,
                        confidence=confidence,
                        margin=margin
                    )
                except TypeError:
                    # Legacy rules signatures support
                    try:
                        final_pred = apply_rules(
                            features_for_rules, model_pred,
                            idx_high=high_idx, idx_mid=mid_idx, idx_low=low_idx
                        )
                        reason = "legacy_rules_no_reason"
                    except TypeError:
                        final_pred = apply_rules(features_for_rules, model_pred)
                        reason = "legacy_rules_no_reason"

                if final_pred != model_pred:
                    driver = f"Rule override → {driver}"
            else:
                final_pred, reason = model_pred, "rules_disabled"

     
        st.subheader("Results")

        # Show patient name if provided
        if patient_name and patient_name.strip():
            st.write(f"*Patient:* {patient_name.strip()}")
        else:
            st.write("*Patient:* (name not provided)")

        st.write("ML probabilities:",
                 {risk_mapping[i]: round(float(p), 4) for i, p in enumerate(probs_ml)})
        st.write("Fuzzy probabilities:",
                 {risk_mapping[i]: round(float(p), 4) for i, p in enumerate(probs_fuzzy)})
        st.write("Final probabilities:",
                 {risk_mapping[i]: round(float(p), 4) for i, p in enumerate(probs_final)})

        st.write(f"Uncertainty — maxP: {confidence:.2f}, margin: {margin:.2f}, entropy: {entropy:.2f}")
        st.write("Model (pre-rules):", risk_mapping[model_pred])

        if abstain:
            st.error("⚠️ ABSTAIN → Low confidence; refer to clinician.")
            final_label = "ABSTAIN"
            action = "Refer to clinician for evaluation."
            reason_text = reason
        else:
            if final_pred != model_pred:
                st.warning(f"⚠️ Clinical rules override → {risk_mapping[final_pred]}  (reason: {reason})")
            st.success(f"✅ Final Risk Level: {risk_mapping[final_pred]}")
            final_label = risk_mapping[final_pred]
            action = _recommended_action(final_pred)
            reason_text = reason

        st.info(f"Decision driver: {driver}")

        # Recommended action & counterfactual tips (only if not abstain)
        if not abstain:
            st.markdown("*Recommended action:* " + action)
            with st.expander("Counterfactual suggestions (what might reduce risk)"):
                for t in _counterfactual_tips(features_for_rules):
                    st.write(f"• {t}")
        else:
            st.markdown("*Recommended action:* " + action)

        # SHAP explainability (optional)
        with st.expander("Why? (feature importance for this case)"):
            if (not abstain) and EXPLAIN and SHAP_OK and (xgb_model is not None):
                try:
                    explainer = shap.TreeExplainer(xgb_model)
                    shap_values = explainer.shap_values(X)  # may return list (per class) or array (n, f, k)
                    feat_names = list(X.columns)
                    row = 0

                    # Extract contributions for predicted class robustly
                    contrib = None
                    if isinstance(shap_values, list) and len(shap_values) == len(label_encoder.classes_):
                        contrib = shap_values[model_pred][row]  # (n_features,)
                    elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
                        # (n_samples, n_features, n_classes)
                        contrib = shap_values[row, :, model_pred]
                    elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 2:
                        # binary-style: (n_samples, n_features) — fallback
                        contrib = shap_values[row, :]
                    if contrib is not None:
                        abs_imp = np.abs(contrib)
                        order = np.argsort(-abs_imp)[:6]  # top 6
                        imp_df = pd.DataFrame({
                            "Feature": [feat_names[i] for i in order],
                            "Contribution (abs)": [round(float(abs_imp[i]), 4) for i in order],
                            "Signed impact": [round(float(contrib[i]), 4) for i in order],
                        })
                        st.dataframe(imp_df, use_container_width=True)
                    else:
                        st.caption("Could not parse SHAP values format.")
                except Exception as e:
                    st.caption(f"SHAP explanation unavailable: {e}")
            else:
                if abstain:
                    st.caption("Abstained — feature importance suppressed.")
                elif not EXPLAIN:
                    st.caption("SHAP explanation disabled in sidebar.")
                elif not SHAP_OK:
                    st.caption("Package 'shap' not installed.")
                else:
                    st.caption("xgb_model.pkl not found.")

        # Downloadable TXT report
        report_lines = []
        report_lines.append("Pregnancy Risk Prediction Report")
        timestamp = datetime.now().isoformat(timespec='seconds')
        report_lines.append(f"Timestamp: {timestamp}")
        report_lines.append("")
        report_lines.append("Patient Details:")
        report_lines.append(f"  Name: {patient_name.strip() if patient_name and patient_name.strip() else '(not provided)'}")
        report_lines.append(f"  Age: {age} yrs")
        report_lines.append(f"  Systolic/Diastolic BP: {systolic_bp}/{diastolic_bp} mmHg")
        # include both units for clarity
        if glucose_unit == "mg/dL":
            report_lines.append(f"  Blood Glucose: {bs_mmol:.2f} mmol/L ({bs_input} mg/dL)")
        else:
            report_lines.append(f"  Blood Glucose: {bs_mmol:.2f} mmol/L ({bs_input*18:.0f} mg/dL)")
        if temp_unit == "°F":
            report_lines.append(f"  Body Temp: {body_temp_c:.2f} °C ({temp_input} °F)")
        else:
            report_lines.append(f"  Body Temp: {body_temp_c:.2f} °C ({(temp_input*9/5)+32:.1f} °F)")
        report_lines.append(f"  Heart Rate: {heart_rate} bpm")
        report_lines.append("")
        report_lines.append("Probabilities:")
        for i in range(len(label_encoder.classes_)):
            report_lines.append(f"  {risk_mapping[i]}: {float(probs_final[i]):.4f}")
        report_lines.append("")
        if abstain:
            report_lines.append("Decision: ABSTAIN (refer to clinician)")
        else:
            report_lines.append(f"Model (pre-rules): {risk_mapping[model_pred]}")
            report_lines.append(f"Final: {final_label}")
            report_lines.append(f"Reason/Rules: {reason_text}")
        report_lines.append(f"Driver: {driver}")
        report_lines.append(f"Uncertainty: maxP={confidence:.2f}, margin={margin:.2f}, entropy={entropy:.2f}")
        report_lines.append("")
        if not abstain:
            report_lines.append("Recommended action:")
            report_lines.append(f"  {action}")
            tips = _counterfactual_tips(features_for_rules)
            report_lines.append("Counterfactual tips:")
            for t in tips:
                report_lines.append(f"  • {t}")
        else:
            report_lines.append("Recommended action:")
            report_lines.append("  Refer to clinician for evaluation.")

        report_text = "\n".join(report_lines)

        # safe filename using patient name (if provided)
        safe_name = (patient_name.strip().replace(" ", "_") if patient_name and patient_name.strip() else "patient")
        filename = f"pregnancy_risk_report_{safe_name}_{timestamp.replace(':', '-')}.txt"

        st.download_button(
            label="Download TXT report",
            data=report_text.encode("utf-8"),
            file_name=filename,
            mime="text/plain",
        )

        # Metadata footer
        st.info(f"Class mapping (index -> label): {{ {', '.join([f'{i}: {risk_mapping[i]}' for i in risk_mapping])} }}")
        prior_caption = "Class prior gain used" if USE_PRIOR_GAIN else "Class prior gain disabled"
        st.caption(
            prior_caption + ": { " +
            ", ".join([f"{risk_mapping[i]}: {class_prior_gain.get(i, 1.0)}" for i in range(len(label_encoder.classes_))]) +
            " }"
        )