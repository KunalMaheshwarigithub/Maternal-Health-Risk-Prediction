# Rules.py
import numpy as np

EPS = 1e-9

def apply_rules(
    features,
    predicted_idx,
    idx_map,
    probs=None,
    confidence=None,
    margin=None,
    high_protect_threshold=0.75,
    margin_protect_threshold=0.15
):
    if isinstance(idx_map, dict):
        hi  = idx_map.get("high")
        mid = idx_map.get("mid")
        low = idx_map.get("low")
    else:
        try:
            hi, mid, low = idx_map
        except Exception:
            hi = int(idx_map)
            mid = None
            low = None

    
    def _fget(k):
        try:
            return float(features.get(k, np.nan))
        except Exception:
            return np.nan

    age   = _fget("Age")
    sbp   = _fget("SystolicBP")
    dbp   = _fget("DiastolicBP")
    glu   = _fget("BloodGlucose")   
    tempC = _fget("BodyTemp")       
    hr    = _fget("HeartRate")

   
    if np.isfinite(tempC) and tempC > 60:
        tempC = (tempC - 32.0) * 5.0 / 9.0
    if np.isfinite(glu) and glu > 30.0:
        glu = glu / 18.0  

    
    derived_conf = None
    derived_margin = None
    p_high = None
    top_label_from_probs = None
    if probs is not None:
        try:
            p = np.asarray(probs, dtype=float).ravel()
            if p.size > 0:
                top_idx = int(np.argmax(p))
                top_prob = float(p[top_idx])
                second = float(np.sort(p)[-2]) if p.size >= 2 else 0.0
                top_margin = top_prob - second
                derived_conf = top_prob
                derived_margin = top_margin
                top_label_from_probs = top_idx
                if hi is not None and 0 <= int(hi) < p.size:
                    p_high = float(p[int(hi)])
        except Exception:
            derived_conf = None
            derived_margin = None
            p_high = None

    
    if confidence is not None:
        try:
            derived_conf = float(confidence)
        except Exception:
            pass
    if margin is not None:
        try:
            derived_margin = float(margin)
        except Exception:
            pass

   
    def _is_strong_high():
        try:
            model_says_high = (int(predicted_idx) == int(hi)) or (top_label_from_probs == hi)
        except Exception:
            model_says_high = False
        if not model_says_high:
            return False
        by_conf = (derived_conf is not None) and (derived_conf + EPS >= high_protect_threshold)
        by_margin = (derived_margin is not None) and (derived_margin + EPS >= margin_protect_threshold)
        by_p_high = (p_high is not None) and (p_high + EPS >= high_protect_threshold)
        return by_conf or by_margin or by_p_high

   
    if (sbp >= 160) or (dbp >= 110) or (tempC >= 39.0) or (hr >= 120) or (glu < 2.8) or (glu >= 10.5):
        return hi, "Severe vital/biochemical criteria ⇒ High"

    
    if _is_strong_high():
        return hi, (
            f"High protected: p_high={None if p_high is None else round(p_high,3)}, "
            f"maxP={None if derived_conf is None else round(derived_conf,3)}, "
            f"margin={None if derived_margin is None else round(derived_margin,3)}"
        )

    
    if (sbp >= 140) and (dbp < 90) and (tempC < 38.0) and (hr < 100) and (5.1 <= glu < 7.5) and (age < 35):
        return (mid if mid is not None else hi), "Isolated SBP elevation with benign profile ⇒ Mid"

   
    moderates = 0
    if (sbp >= 140) or (dbp >= 90):  moderates += 1
    if 5.1 <= glu < 10.5:            moderates += 1
    if age >= 35:                    moderates += 1
    if tempC >= 38.0:                moderates += 1
    if hr >= 100:                    moderates += 1

    
    if moderates >= 3:
        return hi, f"≥3 moderate risk factors ({moderates}) ⇒ High"

 
    if moderates == 2:
        
        return (mid if mid is not None else hi), "Exactly two moderate factors; model not strongly confident ⇒ cap at Mid"

    
    if moderates == 1:
        return predicted_idx, "Single moderate factor ⇒ keep model decision"

    
    if moderates == 0:
        if (low is not None) and (predicted_idx != low):
            return low, "All vitals/labs in normal range ⇒ Low"
        return (low if low is not None else predicted_idx), "No rule override"

   
    return predicted_idx, "No rule override"
