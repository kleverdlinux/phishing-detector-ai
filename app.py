"""Aplicación web FastAPI para detección de Phishing en tiempo real."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel

from detector_engine import (
    FEATURE_LABELS_ES,
    FEATURE_NAMES,
    explain_url_signals,
    extract_url_features,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "phishing_detector_model.joblib"
META_PATH = BASE_DIR / "models" / "model_metadata.json"
INDEX_HTML_PATH = BASE_DIR / "templates" / "index.html"

model_bundle: dict[str, Any] = {}


def load_model_bundle() -> dict[str, Any]:
    if not MODEL_PATH.exists():
        from train_export_model import train_and_export

        train_and_export(str(BASE_DIR / "models"))
    return joblib.load(MODEL_PATH)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global model_bundle
    model_bundle = load_model_bundle()
    yield


app = FastAPI(
    title="PhishGuard AI — Detector ML de Sitios Web Phishing",
    version="1.0.0",
    lifespan=lifespan,
)


class AnalyzeRequest(BaseModel):
    url: str


@app.get("/", response_class=HTMLResponse)
def home() -> HTMLResponse:
    if not INDEX_HTML_PATH.exists():
        raise HTTPException(status_code=500, detail="Plantilla HTML no encontrada.")
    return HTMLResponse(INDEX_HTML_PATH.read_text(encoding="utf-8"))


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="#22d3ee" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 3l8 4v5c0 5.25-3.5 9.75-8 11-4.5-1.25-8-5.75-8-11V7l8-4z"/>'
        '<path d="M9 12l2 2 4-4"/></svg>'
    )
    return Response(content=svg, media_type="image/svg+xml")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "ok": True,
        "model_loaded": bool(model_bundle.get("model")),
        "model_name": model_bundle.get("model_name", "desconocido"),
        "dataset_size": model_bundle.get("dataset_size", 0),
    }


def _normalize_metrics(raw_metrics: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized = []
    for m in raw_metrics:
        normalized.append(
            {
                "model": m.get("model") or m.get("Modelo") or "Modelo ML",
                "accuracy": float(m.get("accuracy") or m.get("Acc. Test (%)") or 0),
                "precision": float(m.get("precision") or m.get("Precision (%)") or 0),
                "recall": float(m.get("recall") or m.get("Recall (%)") or 0),
                "f1": float(m.get("f1") or m.get("F1-Score (%)") or 0),
                "auc": float(m.get("auc") or m.get("ROC-AUC (%)") or 0),
            }
        )
    return normalized


@app.get("/api/metrics")
def metrics() -> dict[str, Any]:
    if model_bundle.get("metrics"):
        return {
            "model_name": model_bundle.get("model_name"),
            "dataset_size": model_bundle.get("dataset_size"),
            "feature_count": len(FEATURE_NAMES),
            "metrics": _normalize_metrics(model_bundle.get("metrics", [])),
        }
    if META_PATH.exists():
        raw_meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        raw_meta["metrics"] = _normalize_metrics(raw_meta.get("metrics", []))
        return raw_meta
    return {"metrics": []}


@app.post("/api/analyze")
def analyze_url(req: AnalyzeRequest) -> dict[str, Any]:
    raw_url = req.url.strip()
    if not raw_url:
        raise HTTPException(status_code=400, detail="Ingresa una URL válida para analizar.")

    feats = extract_url_features(raw_url)
    ordered = pd.DataFrame([[feats[k] for k in FEATURE_NAMES]], columns=FEATURE_NAMES)
    clf = model_bundle["model"]
    prob_phishing = float(clf.predict_proba(ordered)[0][1])
    is_phishing = prob_phishing >= 0.5

    if prob_phishing >= 0.75:
        risk_level = "ALTO"
    elif prob_phishing >= 0.45:
        risk_level = "MEDIO"
    else:
        risk_level = "BAJO"

    feature_rows = [
        {
            "key": k,
            "label": FEATURE_LABELS_ES.get(k, k),
            "value": feats[k],
        }
        for k in FEATURE_NAMES
    ]

    return {
        "url": raw_url,
        "is_phishing": is_phishing,
        "verdict": "ALERTA DE PHISHING" if is_phishing else "SITIO LEGÍTIMO",
        "risk_level": risk_level,
        "phishing_probability": round(prob_phishing * 100, 2),
        "legitimate_probability": round((1.0 - prob_phishing) * 100, 2),
        "model_name": model_bundle.get("model_name", "HistGradientBoosting"),
        "alerts": explain_url_signals(raw_url, feats),
        "features": feats,
        "feature_rows": feature_rows,
    }


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)
