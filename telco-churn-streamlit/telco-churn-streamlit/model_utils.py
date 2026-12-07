"""Fungsi pemodelan untuk aplikasi Telco Churn.

Model dilatih ulang dari data di folder data/ saat aplikasi pertama kali dibuka
(beberapa detik), sehingga tidak ada file model (.pkl) yang bisa rusak akibat
beda versi scikit-learn. Konfigurasi sama dengan notebook.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
RANDOM_STATE = 42

NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
ADDON_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
              "TechSupport", "StreamingTV", "StreamingMovies"]

# threshold optimal hasil optimasi F1 pada prediksi out-of-fold data latih (notebook, bagian 4.4)
THRESHOLDS = {"Logistic Regression": 0.60, "Random Forest": 0.56}
MODEL_NAMES = list(THRESHOLDS)


def load_clean(path=DATA_PATH):
    """Memuat data dan menerapkan perbaikan berbasis aturan yang sama dengan notebook."""
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    # 11 baris kosong = pelanggan baru (tenure 0) yang belum pernah ditagih -> 0
    df.loc[df["TotalCharges"].isna() & (df["tenure"] == 0), "TotalCharges"] = 0.0
    for c in ADDON_COLS:
        df[c] = df[c].replace({"No internet service": "No"})
    df["MultipleLines"] = df["MultipleLines"].replace({"No phone service": "No"})
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    df["ChurnBin"] = (df["Churn"] == "Yes").astype(int)
    return df


def _preprocessor(cat_cols):
    return ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), NUM_COLS),
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False), cat_cols)])


def _make_models(cat_cols):
    lr = Pipeline([("prep", _preprocessor(cat_cols)),
                   ("clf", LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000,
                                              random_state=RANDOM_STATE))])
    rf = Pipeline([("prep", _preprocessor(cat_cols)),
                   ("clf", RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=10,
                                                  max_features="sqrt", class_weight="balanced",
                                                  random_state=RANDOM_STATE, n_jobs=-1))])
    return {"Logistic Regression": lr, "Random Forest": rf}


def train_all():
    """Melatih kedua model pada data latih (80%) dan mengembalikan semua artefak untuk app."""
    df = load_clean()
    X = df.drop(columns=["customerID", "Churn", "ChurnBin"])
    y = df["ChurnBin"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
    cat_cols = [c for c in X.columns if c not in NUM_COLS]
    models = _make_models(cat_cols)
    for m in models.values():
        m.fit(X_train, y_train)
    return {"models": models, "X_train": X_train, "X_test": X_test,
            "y_train": y_train, "y_test": y_test,
            "columns": list(X.columns), "cat_cols": cat_cols,
            "options": {c: sorted(X[c].unique().tolist()) for c in cat_cols}}


def evaluate(model, X, y, threshold=0.5):
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {"Threshold": threshold, "Accuracy": accuracy_score(y, pred),
            "Precision": precision_score(y, pred), "Recall": recall_score(y, pred),
            "F1": f1_score(y, pred), "ROC-AUC": roc_auc_score(y, proba),
            "PR-AUC": average_precision_score(y, proba),
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}


def test_table(art):
    rows = {}
    for name in MODEL_NAMES:
        m = art["models"][name]
        rows[f"{name} (thr 0.50)"] = evaluate(m, art["X_test"], art["y_test"], 0.5)
        rows[f"{name} (thr {THRESHOLDS[name]:.2f})"] = evaluate(m, art["X_test"], art["y_test"], THRESHOLDS[name])
    return pd.DataFrame(rows).T


def predict_customer(art, row):
    """row: dict nilai fitur satu pelanggan -> (dict peluang churn tiap model, DataFrame 1 baris)."""
    X_new = pd.DataFrame([row])[art["columns"]]
    return {name: float(art["models"][name].predict_proba(X_new)[0, 1]) for name in MODEL_NAMES}, X_new


def _pretty(name):
    name = name.split("__", 1)[-1]
    return name.replace("_", " = ", 1) if "_" in name else name


def lr_contributions(art, X_new):
    """Kontribusi tiap fitur (koefisien x nilai terstandardisasi) pada skor log-odds Logistic Regression."""
    pipe = art["models"]["Logistic Regression"]
    xt = pipe.named_steps["prep"].transform(X_new)[0]
    names = pipe.named_steps["prep"].get_feature_names_out()
    contrib = pipe.named_steps["clf"].coef_[0] * xt
    s = pd.Series(contrib, index=[_pretty(n) for n in names])
    return s[s.abs() > 1e-9].sort_values()


def feature_importance(art, top=12):
    rf = art["models"]["Random Forest"]
    names = [_pretty(n) for n in rf.named_steps["prep"].get_feature_names_out()]
    return pd.Series(rf.named_steps["clf"].feature_importances_, index=names).sort_values(ascending=False).head(top)


def lr_coefficients(art):
    lr = art["models"]["Logistic Regression"]
    names = [_pretty(n) for n in lr.named_steps["prep"].get_feature_names_out()]
    return pd.Series(lr.named_steps["clf"].coef_[0], index=names).sort_values()
