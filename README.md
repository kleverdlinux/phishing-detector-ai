# PhishGuard AI — Detector ML de Sitios Web Phishing

Proyecto de Machine Learning aplicado a ciberseguridad para detectar sitios web **Phishing** en tiempo real a partir del análisis léxico y estructural de URLs (18 variables), con entrenamiento interactivo en **Google Colab** (`Plotly` + `Gradio`) y despliegue web en **Render** con **FastAPI**.

## Estructura del Proyecto
- `notebooks/Detector_Phishing_XGBoost_Colab.ipynb`: Cuaderno completo en español para Google Colab con EDA Plotly interactivo, entrenamiento comparativo de 5 modelos (*Decision Tree, Random Forest, MLP, HistGradientBoosting y XGBoost*), exportación de modelo y demo en vivo con Gradio.
- `detector_engine.py`: Extractor léxico en tiempo real (< 1 ms) de 18 variables de ciberseguridad (entropía de Shannon, tokens sospechosos, IP directa, subdominios, acortadores, TLD riesgoso).
- `train_export_model.py`: Script de entrenamiento y exportación hacia `models/phishing_detector_model.joblib` y `models/model_metadata.json`.
- `app.py` + `templates/index.html`: Servidor **FastAPI** y dashboard web interactivo con gráficos **Plotly.js**.
- `render.yaml`: Manifiesto listo para despliegue en Render Free Web Service.

## Despliegue en Render
1. Sube este repositorio a GitHub.
2. En Render: **New + → Web Service** (o Blueprint usando `render.yaml`).
3. Build Command: `pip install -r requirements.txt`
4. Start Command: `uvicorn app:app --host 0.0.0.0 --port $PORT`
