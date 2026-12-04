"""Entrenamiento y exportación del modelo ML para detección de Phishing en tiempo real."""

from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

from detector_engine import FEATURE_NAMES, extract_url_features

BASE_DIR = Path(__file__).resolve().parent
RAW_DATASET_PATH = BASE_DIR / "data" / "dataset_urls_crudas.csv"


def load_training_dataset() -> tuple[pd.DataFrame, np.ndarray]:
    """Carga el conjunto balanceado de URLs y extrae las 18 características léxicas."""
    if not RAW_DATASET_PATH.exists():
        raise FileNotFoundError(f"No se encontró el archivo de datos: {RAW_DATASET_PATH}")

    df_raw = pd.read_csv(RAW_DATASET_PATH)
    rows = [extract_url_features(str(u)) for u in df_raw["url"]]
    X = pd.DataFrame(rows, columns=FEATURE_NAMES)
    y = df_raw["label"].to_numpy(dtype=int)
    return X, y


def train_and_export(output_dir: str | None = None) -> None:
    target_dir = Path(output_dir) if output_dir else (BASE_DIR / "models")
    os.makedirs(target_dir, exist_ok=True)

    X, y = load_training_dataset()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    candidates = {
        "Decision Tree": DecisionTreeClassifier(max_depth=10, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, max_depth=14, min_samples_leaf=8, random_state=42, n_jobs=-1
        ),
        "Red Neuronal MLP": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("mlp", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42)),
            ]
        ),
        "HistGradientBoosting (ML)": HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.05,
            max_depth=5,
            max_leaf_nodes=24,
            min_samples_leaf=30,
            l2_regularization=3.0,
            random_state=42,
        ),
    }
    if XGBClassifier is not None:
        candidates["XGBoost Classifier"] = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.07,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            min_child_weight=3,
            random_state=42,
            eval_metric="logloss",
        )

    metrics_list = []
    best_name = ""
    best_auc = -1.0
    best_model = None

    for name, clf in candidates.items():
        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_te)
        probs = clf.predict_proba(X_te)[:, 1]
        acc = float(accuracy_score(y_te, preds))
        prec = float(precision_score(y_te, preds))
        rec = float(recall_score(y_te, preds))
        f1 = float(f1_score(y_te, preds))
        auc = float(roc_auc_score(y_te, probs))
        cm = confusion_matrix(y_te, preds).tolist()
        metrics_list.append(
            {
                "model": name,
                "accuracy": round(acc * 100, 2),
                "precision": round(prec * 100, 2),
                "recall": round(rec * 100, 2),
                "f1": round(f1 * 100, 2),
                "auc": round(auc * 100, 2),
                "confusion_matrix": cm,
            }
        )
        print(f"  {name:28s} | Acc={acc*100:.2f}% | AUC={auc*100:.2f}% | F1={f1*100:.2f}%")
        if auc > best_auc:
            best_auc = auc
            best_name = name
            best_model = clf

    bundle = {
        "model": best_model,
        "model_name": best_name,
        "feature_names": FEATURE_NAMES,
        "metrics": metrics_list,
        "dataset_size": int(len(X)),
    }
    model_path = target_dir / "phishing_detector_model.joblib"
    joblib.dump(bundle, model_path, compress=3)

    meta_path = target_dir / "model_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_name": best_name,
                "feature_names": FEATURE_NAMES,
                "metrics": metrics_list,
                "dataset_size": int(len(X)),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"Modelo exportado ({best_name}) -> {model_path}")


if __name__ == "__main__":
    train_and_export()
