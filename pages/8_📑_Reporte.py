"""Página 8 — Reporte ejecutivo y exportación de modelos y datasets."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import io
import datetime
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.evaluator import evaluate_classifier, experiments_to_dataframe

st.set_page_config(page_title="Reporte — CustomerIQ", layout="wide")

st.title("📑 Reporte Ejecutivo")

if st.session_state.get("df_raw") is None:
    st.warning("No hay datos cargados. Comienza en la página **1 — Cargar Datos**.")
    st.stop()

models = st.session_state.get("models_trained", {})
has_partition = st.session_state.get("X_train") is not None
has_models = bool(models)

# ---------------------------------------------------------------------------
# Resumen ejecutivo
# ---------------------------------------------------------------------------
st.markdown("## Resumen Ejecutivo")

file_name = st.session_state.get("file_name", "—")
df_raw = st.session_state.df_raw
df_clean = st.session_state.df_clean

st.markdown(f"""
**Fecha del análisis:** {datetime.datetime.now().strftime("%d/%m/%Y %H:%M")}
**Dataset analizado:** `{file_name}`
""")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Registros originales", f"{df_raw.shape[0]:,}")
col2.metric("Variables originales", df_raw.shape[1])

if df_clean is not None:
    col3.metric("Registros tras limpieza", f"{df_clean.shape[0]:,}")
    col4.metric("Filas eliminadas", f"{df_raw.shape[0] - df_clean.shape[0]:,}")
else:
    col3.metric("Limpieza", "No aplicada")
    col4.metric("—", "—")

if has_partition:
    st.markdown("### Partición")
    p1, p2, p3 = st.columns(3)
    p1.metric("Train", f"{len(st.session_state.X_train):,}")
    p2.metric("Validación", f"{len(st.session_state.X_val):,}")
    p3.metric("Test", f"{len(st.session_state.X_test):,}")
    st.markdown(f"**Variable objetivo:** `{st.session_state.get('target_col', '—')}`")
    st.markdown(f"**Features:** `{len(st.session_state.get('feature_cols', []))}` columnas")

if has_models and has_partition:
    st.markdown("### Rendimiento de modelos (conjunto de test)")
    X_test = st.session_state.X_test
    y_test = st.session_state.y_test

    rows = []
    for name, model in models.items():
        mets = evaluate_classifier(model, X_test, y_test)
        rows.append({"Modelo": name, **mets})
    results_df = pd.DataFrame(rows)
    st.dataframe(results_df, use_container_width=True, hide_index=True)

    metric_cols = [c for c in ["f1", "accuracy", "auc"] if c in results_df.columns]
    if metric_cols:
        best_idx = results_df[metric_cols[0]].idxmax()
        best_name = results_df.loc[best_idx, "Modelo"]
        best_f1 = results_df.loc[best_idx, metric_cols[0]]
        st.success(f"**Mejor modelo:** {best_name} (F1 = {best_f1:.4f} en test)")

# Clustering
if st.session_state.get("clustering_results"):
    st.markdown("### Segmentación")
    for algo, res in st.session_state.clustering_results.items():
        algo_name = "K-Means" if algo == "kmeans" else "Clustering Jerárquico"
        n_cl = res.get("k") or res.get("n_clusters")
        sil = res.get("silhouette", 0)
        st.markdown(f"- **{algo_name}**: {n_cl} clústeres — Silhouette Score: {sil:.4f}")

# ---------------------------------------------------------------------------
# Generación del reporte HTML
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown("## Descargas")


def _generate_html_report() -> str:
    """Construye un informe HTML con los resultados del análisis."""
    now = datetime.datetime.now().strftime("%d/%m/%Y %H:%M")
    file_name = st.session_state.get("file_name", "—")
    target = st.session_state.get("target_col", "—")
    n_raw = st.session_state.df_raw.shape[0] if st.session_state.df_raw is not None else "—"
    n_clean = (
        st.session_state.df_clean.shape[0]
        if st.session_state.df_clean is not None
        else "N/A"
    )

    model_rows = ""
    if has_models and has_partition:
        for name, model in models.items():
            mets = evaluate_classifier(model, st.session_state.X_test, st.session_state.y_test)
            auc_str = f"{mets['auc']:.4f}" if mets["auc"] is not None else "N/A"
            model_rows += (
                f"<tr><td>{name}</td>"
                f"<td>{mets['accuracy']:.4f}</td>"
                f"<td>{mets['f1']:.4f}</td>"
                f"<td>{mets['precision']:.4f}</td>"
                f"<td>{mets['recall']:.4f}</td>"
                f"<td>{auc_str}</td></tr>"
            )

    clustering_rows = ""
    for algo, res in st.session_state.get("clustering_results", {}).items():
        algo_name = "K-Means" if algo == "kmeans" else "Clustering Jerárquico"
        n_cl = res.get("k") or res.get("n_clusters")
        sil = res.get("silhouette", 0)
        clustering_rows += f"<tr><td>{algo_name}</td><td>{n_cl}</td><td>{sil:.4f}</td></tr>"

    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<title>Reporte CustomerIQ — {file_name}</title>
<style>
  body {{ font-family: Arial, sans-serif; max-width: 900px; margin: auto; padding: 30px; color: #333; }}
  h1 {{ color: #1a1a2e; }} h2 {{ color: #16213e; border-bottom: 2px solid #0f3460; padding-bottom: 5px; }}
  table {{ border-collapse: collapse; width: 100%; margin-bottom: 20px; }}
  th {{ background: #0f3460; color: white; padding: 10px; text-align: left; }}
  td {{ border: 1px solid #ddd; padding: 8px; }}
  tr:nth-child(even) {{ background: #f9f9f9; }}
  .kpi {{ display: inline-block; background: #e8f4f8; border-radius: 8px; padding: 15px 25px; margin: 5px; text-align: center; }}
  .kpi-val {{ font-size: 2em; font-weight: bold; color: #0f3460; }}
  footer {{ margin-top: 40px; font-size: 0.8em; color: #999; text-align: center; }}
</style>
</head>
<body>
<h1>🧠 CustomerIQ — Reporte de Análisis de Clientes</h1>
<p><strong>Fecha:</strong> {now} &nbsp;|&nbsp; <strong>Dataset:</strong> {file_name}</p>

<h2>1. Resumen del Dataset</h2>
<div>
  <div class="kpi"><div class="kpi-val">{n_raw:,}</div>Registros originales</div>
  <div class="kpi"><div class="kpi-val">{n_clean}</div>Registros tras limpieza</div>
  <div class="kpi"><div class="kpi-val">{target}</div>Variable objetivo</div>
</div>

<h2>2. Rendimiento de Clasificación (Test)</h2>
{"<table><tr><th>Modelo</th><th>Accuracy</th><th>F1</th><th>Precision</th><th>Recall</th><th>AUC</th></tr>" + model_rows + "</table>" if model_rows else "<p>No se entrenaron modelos.</p>"}

<h2>3. Segmentación</h2>
{"<table><tr><th>Algoritmo</th><th>Clústeres</th><th>Silhouette Score</th></tr>" + clustering_rows + "</table>" if clustering_rows else "<p>No se ejecutó segmentación.</p>"}

<footer>Generado automáticamente por CustomerIQ &mdash; Sistema de Análisis de Clientes con ML</footer>
</body>
</html>"""
    return html


col_dl1, col_dl2, col_dl3 = st.columns(3)

with col_dl1:
    html_report = _generate_html_report()
    st.download_button(
        "📄 Descargar reporte HTML",
        data=html_report.encode("utf-8"),
        file_name=f"reporte_customeriq_{datetime.datetime.now().strftime('%Y%m%d_%H%M')}.html",
        mime="text/html",
        use_container_width=True,
    )

with col_dl2:
    if has_partition and st.session_state.df_clean is not None:
        csv_data = st.session_state.df_clean.to_csv(index=False).encode("utf-8")
        st.download_button(
            "📊 Descargar dataset procesado (CSV)",
            data=csv_data,
            file_name="dataset_procesado.csv",
            mime="text/csv",
            use_container_width=True,
        )
    else:
        st.button("📊 Dataset procesado", disabled=True, use_container_width=True,
                  help="Primero aplica limpieza y partición.")

with col_dl3:
    trained_non_baseline = {k: v for k, v in models.items() if k != "Baseline"}
    if trained_non_baseline:
        model_choice = st.selectbox("Modelo a exportar", list(trained_non_baseline.keys()))
        model_obj = trained_non_baseline[model_choice]
        buf = io.BytesIO()
        joblib.dump(model_obj, buf)
        buf.seek(0)
        st.download_button(
            "🤖 Descargar modelo (.pkl)",
            data=buf.read(),
            file_name=f"{model_choice.replace(' ', '_').lower()}.pkl",
            mime="application/octet-stream",
            use_container_width=True,
        )
    else:
        st.button("🤖 Modelo (.pkl)", disabled=True, use_container_width=True,
                  help="Primero entrena un modelo en la página 6.")

# Exportar experimentos
st.markdown("### Historial de experimentos")
exp_df = experiments_to_dataframe()
if exp_df is not None:
    st.dataframe(exp_df, use_container_width=True)
    st.download_button(
        "📋 Descargar historial de experimentos (CSV)",
        data=exp_df.to_csv(index=False).encode("utf-8"),
        file_name="historial_experimentos.csv",
        mime="text/csv",
    )
else:
    st.info("No hay experimentos registrados aún.")
