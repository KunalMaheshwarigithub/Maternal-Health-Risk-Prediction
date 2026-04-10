import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.combine import SMOTEENN  

def preprocess_data(file_path, test_size=0.2, random_state=42):
    df = pd.read_csv(file_path)
    df.columns = df.columns.str.strip()

    y_raw = df['RiskLevel'].astype(str).str.lower().str.strip()
    label_encoder = LabelEncoder()
    y_enc = label_encoder.fit_transform(y_raw)
    mapping = dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_)))

    if 'Glucose' in df.columns and 'BS' not in df.columns:
        df = df.rename(columns={'Glucose': 'BS'})

    bodytemp_was_fahrenheit = False
    if 'BodyTemp' in df.columns:
        if df['BodyTemp'].median() > 60:
            df['BodyTemp'] = (df['BodyTemp'] - 32) * 5.0 / 9.0
            bodytemp_was_fahrenheit = True
    else:
        df['BodyTemp'] = np.nan

    bs_was_mgdl = False
    if 'BS' in df.columns:
        if df['BS'].median() > 30:
            df['BS_mmol'] = df['BS'] / 18.0
            bs_was_mgdl = True
        else:
            df['BS_mmol'] = df['BS']
    else:
        df['BS_mmol'] = np.nan

    df['PulsePressure'] = df['SystolicBP'] - df['DiastolicBP']
    df['MAP'] = df['DiastolicBP'] + (df['PulsePressure'] / 3.0)

    df['is_hypertensive'] = ((df['SystolicBP'] >= 140) | (df['DiastolicBP'] >= 90)).astype(int)
    df['is_febrile'] = (df['BodyTemp'] >= 38.0).astype(int)
    df['is_tachycardic'] = (df['HeartRate'] >= 100).astype(int)
    df['is_hyperglycemic'] = (df['BS_mmol'] >= 10.0).astype(int)
    df['is_pulse_wide'] = (df['PulsePressure'] >= 60).astype(int)
    df['is_map_high'] = (df['MAP'] >= 105).astype(int)
    df['is_multi_flagged'] = (
        df[['is_hypertensive', 'is_febrile', 'is_tachycardic', 'is_hyperglycemic']].sum(axis=1) >= 2
    ).astype(int)

    continuous = [
        'Age', 'SystolicBP', 'DiastolicBP', 'BS_mmol', 'BodyTemp', 'HeartRate',
        'PulsePressure', 'MAP'
    ]
    binary = [
        'is_hypertensive', 'is_febrile', 'is_tachycardic', 'is_hyperglycemic',
        'is_pulse_wide', 'is_map_high',
        'is_multi_flagged'
    ]

    for c in continuous + binary:
        if c not in df.columns:
            df[c] = np.nan

    X = df[continuous + binary]
    y = y_enc

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    scaler = StandardScaler()
    X_train_cont = scaler.fit_transform(X_train[continuous])
    X_test_cont = scaler.transform(X_test[continuous])

    X_train_final = pd.concat([
        pd.DataFrame(X_train_cont, columns=continuous, index=X_train.index),
        X_train[binary].astype(int)
    ], axis=1)

    X_test_final = pd.concat([
        pd.DataFrame(X_test_cont, columns=continuous, index=X_test.index),
        X_test[binary].astype(int)
    ], axis=1)

    smoteenn = SMOTEENN(random_state=random_state)
    y_train_series = pd.Series(y_train, index=X_train.index)
    X_train_res, y_train_res = smoteenn.fit_resample(
        X_train_final.reset_index(drop=True),
        y_train_series.reset_index(drop=True)
    )

    metadata = {
        "bs_was_mgdl": bs_was_mgdl,
        "bodytemp_was_fahrenheit": bodytemp_was_fahrenheit
    }

    return (
        X_train_res,
        X_test_final.reset_index(drop=True),
        y_train_res,
        pd.Series(y_test).reset_index(drop=True),
        mapping,
        label_encoder,
        metadata,
        scaler,
        continuous,
        binary
    )
