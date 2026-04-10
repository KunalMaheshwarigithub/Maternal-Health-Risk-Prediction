Core System Architecture
The project utilizes a multi-layered approach to ensure both high accuracy and clinical safety:

Ensemble Machine Learning: Combines Logistic Regression, Random Forest, MLP, and XGBoost using a weighted soft-voting ensemble.

Fuzzy Logic: Models continuous clinical features using triangular and trapezoidal membership functions to categorize risks.

Clinical Rules Engine: Acts as a safety layer by implementing deterministic clinical guidelines and severe criteria overrides (e.g., BP ≥ 160/110).

Uncertainty Handling: Includes an “abstention” mechanism that refers low-confidence cases (maxP < 0.55, margin < 0.15, entropy > 1.02) to an expert.

Technical Implementation
Trained on the Maternal Health Risk Dataset (MHRD) with features: Age, SBP, DBP, Glucose, Temperature, Heart Rate. SMOTE-ENN addressed class imbalance.

Performance: Calibrated ensemble achieved an F1-Macro score of 0.9620.

Safety: Identified 17/18 high-risk cases (94.44% recall), ensuring no critical misses via a conservative bias.

Explainability: Provides SHAP feature analysis, rule-based explanations, and counterfactual advice.

Deployment & Use Cases
Deployed via a Streamlit interface for real-time risk assessment and actionable recommendations.

Target Applications: Hospital wards, rural healthcare centers, telemedicine platforms, public health screening, medical education.

Future Enhancements: Time-series tracking, EHR integration, federated learning for multi-hospital training.

