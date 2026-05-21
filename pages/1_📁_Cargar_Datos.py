"""Página 1 — Carga de datos desde archivos CSV, XLSX, JSON o TSV."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st

from src.data_loader import load_file
from src.data_profiler import profile_dataset

st.set_page_config(page_title="Cargar Datos — CustomerIQ", layout="wide")

st.title("📁 Cargar Datos")
st.markdown(
    "Sube tu dataset de clientes en cualquier formato tabular. "
    "El sistema detectará automáticamente el separador y la codificación."
)

# ---------------------------------------------------------------------------
# File uploader
# ---------------------------------------------------------------------------
uploaded = st.file_uploader(
    "Selecciona un archivo",
    type=["csv", "xlsx", "xls", "json", "tsv"],
    help="Formatos soportados: CSV, Excel (.xlsx/.xls), JSON y TSV.",
)

if uploaded is not None:
    with st.spinner("Cargando archivo..."):
        try:
            df, metadata = load_file(uploaded)
        except ValueError as e:
            st.error(f"Error al cargar el archivo: {e}")
            st.stop()

    # Guardar en session_state
    st.session_state.df_raw = df
    st.session_state.file_name = uploaded.name
    # Resetear estados derivados al cargar nuevo archivo
    st.session_state.df_clean = None
    st.session_state.X_train = None
    st.session_state.X_val = None
    st.session_state.X_test = None
    st.session_state.y_train = None
    st.session_state.y_val = None
    st.session_state.y_test = None
    st.session_state.models_trained = {}
    st.session_state.experiments_log = []
    st.session_state.clustering_results = {}
    st.session_state.profile = profile_dataset(df)

    st.success(f"Archivo cargado exitosamente: **{uploaded.name}**")

    # ---------------------------------------------------------------------------
    # Metadata
    # ---------------------------------------------------------------------------
    st.markdown("### Resumen del dataset")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Filas", f"{metadata['n_rows']:,}")
    m2.metric("Columnas", metadata["n_cols"])
    m3.metric("Memoria", f"{metadata['memory_mb']} MB")
    m4.metric("Tipos únicos", len(set(metadata["dtypes"].values())))

    # Tipos por columna
    with st.expander("Tipos de datos por columna", expanded=False):
        import pandas as pd
        dtypes_df = pd.DataFrame(
            list(metadata["dtypes"].items()), columns=["Columna", "Tipo (pandas)"]
        )
        st.dataframe(dtypes_df, use_container_width=True, hide_index=True)

    # ---------------------------------------------------------------------------
    # Vista previa
    # ---------------------------------------------------------------------------
    st.markdown("### Vista previa")
    n_preview = st.slider("Número de filas a mostrar", min_value=5, max_value=100, value=20)
    st.dataframe(df.head(n_preview), use_container_width=True)

    st.info("Puedes continuar a la página **2 — Exploración** para analizar el dataset en detalle.")

elif st.session_state.df_raw is not None:
    # Ya hay datos cargados — mostrar info del dataset actual
    df = st.session_state.df_raw
    st.info(
        f"Dataset activo: **{st.session_state.file_name}** — "
        f"{df.shape[0]:,} filas × {df.shape[1]} columnas. "
        "Sube un nuevo archivo para reemplazarlo."
    )
    st.dataframe(df.head(20), use_container_width=True)
else:
    st.warning("Sube un archivo para comenzar el análisis.")
