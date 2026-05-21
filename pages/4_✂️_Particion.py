"""Página 4 — Partición train/val/test, encoding, escalado y baseline."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import streamlit as st

from src.classification import train_baseline
from src.evaluator import evaluate_classifier, log_experiment
from src.preprocessor import (
    encode_categoricals,
    prepare_features_target,
    scale_features,
    split_data,
)

st.set_page_config(page_title="Partición — CustomerIQ", layout="wide")

st.title("✂️ Partición de Datos")

# Guardia de estado
if st.session_state.get("df_raw") is None:
    st.warning("Primero debes cargar un dataset en la página **1 — Cargar Datos**.")
    st.stop()

df_source: pd.DataFrame = (
    st.session_state.df_clean
    if st.session_state.df_clean is not None
    else st.session_state.df_raw
)

if st.session_state.df_clean is None:
    st.warning(
        "No se ha aplicado limpieza. Se usará el dataset original. "
        "Se recomienda pasar primero por la página **3 — Limpieza**."
    )

# ---------------------------------------------------------------------------
# Selección de variables
# ---------------------------------------------------------------------------
st.markdown("## Configuración de variables")

all_cols = df_source.columns.tolist()
profile = st.session_state.get("profile")
suggestions = profile["suggested_target"] if profile else []

target_col = st.selectbox(
    "Variable objetivo (y)",
    options=all_cols,
    index=all_cols.index(suggestions[0]) if suggestions and suggestions[0] in all_cols else 0,
    help="Columna que el modelo aprenderá a predecir.",
)

feature_options = [c for c in all_cols if c != target_col]
feature_cols = st.multiselect(
    "Features (X)",
    options=feature_options,
    default=feature_options,
    help="Columnas a usar como variables predictoras.",
)

if not feature_cols:
    st.error("Debes seleccionar al menos una feature.")
    st.stop()

# ---------------------------------------------------------------------------
# Proporciones
# ---------------------------------------------------------------------------
st.markdown("## Proporciones del split")

col1, col2, col3 = st.columns(3)
with col1:
    train_pct = st.slider("Train (%)", 50, 85, 70, step=5)
with col2:
    val_pct = st.slider("Validación (%)", 5, 30, 15, step=5)
with col3:
    test_pct = 100 - train_pct - val_pct
    st.metric("Test (%)", test_pct)

if test_pct <= 0:
    st.error("Las proporciones no son válidas. Ajusta Train y Validación.")
    st.stop()

stratify = st.checkbox(
    "Estratificar partición",
    value=True,
    help="Mantiene la proporción de clases en cada subconjunto (recomendado para clasificación).",
)

# ---------------------------------------------------------------------------
# Preprocesamiento
# ---------------------------------------------------------------------------
st.markdown("## Preprocesamiento")
col_enc, col_scl = st.columns(2)
with col_enc:
    encoding_method = st.selectbox(
        "Encoding categórico",
        ["auto", "onehot", "label"],
        help="auto: One-Hot si < 10 categorías, Label si >= 10.",
    )
with col_scl:
    scaling_method = st.selectbox(
        "Escalado numérico",
        ["standard", "minmax", "robust"],
        format_func=lambda x: {
            "standard": "StandardScaler (Z-score)",
            "minmax": "MinMaxScaler (0-1)",
            "robust": "RobustScaler (mediana/IQR)",
        }[x],
    )

# ---------------------------------------------------------------------------
# Sección educativa: Data Leakage
# ---------------------------------------------------------------------------
with st.expander("¿Qué es el Data Leakage y cómo se previene aquí?"):
    st.markdown("""
**Data Leakage** ocurre cuando información del conjunto de **prueba** "contamina" el
proceso de entrenamiento, generando modelos que parecen más precisos de lo que realmente son.

Ejemplos comunes:
- Calcular la **media** de toda la tabla para imputar nulos (incluye los datos de test).
- Ajustar el **escalador** con todos los datos y luego dividir.

**Cómo lo previene este pipeline:**
1. La **partición** se realiza *antes* de cualquier transformación estadística.
2. El **escalador** (`StandardScaler`, `MinMaxScaler`, etc.) se ajusta **solo** con `X_train`
   y luego se aplica (`transform`) a `X_val` y `X_test`.
3. El **encoding** se aplica de forma estática (One-Hot / Label) sin aprender estadísticas del conjunto.

Esto garantiza que las métricas de validación y test reflejen el rendimiento real del modelo
ante datos nunca vistos durante el entrenamiento.
""")

# ---------------------------------------------------------------------------
# Aplicar partición
# ---------------------------------------------------------------------------
st.markdown("---")
if st.button("Aplicar partición y entrenar baseline", type="primary", use_container_width=True):
    with st.spinner("Procesando..."):
        try:
            X, y = prepare_features_target(df_source, target_col, feature_cols)

            # Encoding antes de split (no estadístico, sin leakage)
            X_enc, enc_info = encode_categoricals(
                X, method=encoding_method, exclude_cols=[]
            )

            # Codificar target si es categórico
            from sklearn.preprocessing import LabelEncoder
            le_target = None
            if not pd.api.types.is_numeric_dtype(y):
                le_target = LabelEncoder()
                y = pd.Series(le_target.fit_transform(y.astype(str)), index=y.index)

            # Split
            X_train, X_val, X_test, y_train, y_val, y_test = split_data(
                X_enc, y,
                train_size=train_pct / 100,
                val_size=val_pct / 100,
                test_size=test_pct / 100,
                stratify=stratify,
            )

            # Scaling — fit SOLO en train
            X_train_s, X_val_s, X_test_s, scaler = scale_features(
                X_train, X_val, X_test, method=scaling_method
            )

            # Guardar en session_state
            st.session_state.X_train = X_train_s
            st.session_state.X_val = X_val_s
            st.session_state.X_test = X_test_s
            st.session_state.y_train = y_train
            st.session_state.y_val = y_val
            st.session_state.y_test = y_test
            st.session_state.feature_cols = list(X_train_s.columns)
            st.session_state.target_col = target_col
            st.session_state.scaler = scaler
            st.session_state.encoding_info = enc_info
            st.session_state.le_target = le_target

            # Baseline
            baseline = train_baseline(X_train_s, y_train)
            st.session_state.models_trained["Baseline"] = baseline
            bl_metrics_train = evaluate_classifier(baseline, X_train_s, y_train)
            bl_metrics_test = evaluate_classifier(baseline, X_test_s, y_test)
            log_experiment("Baseline", {"strategy": "most_frequent"}, bl_metrics_test, split="test")

        except Exception as e:
            st.error(f"Error durante la partición: {e}")
            st.stop()

    st.success("Partición y baseline completados.")

    # Resumen de tamaños
    st.markdown("### Tamaños de los conjuntos")
    s1, s2, s3 = st.columns(3)
    s1.metric("Train", f"{len(X_train_s):,} muestras")
    s2.metric("Validación", f"{len(X_val_s):,} muestras")
    s3.metric("Test", f"{len(X_test_s):,} muestras")

    # Baseline
    st.markdown("### Rendimiento del Baseline (DummyClassifier)")
    st.caption(
        "El baseline predice siempre la clase más frecuente. "
        "Cualquier modelo útil debe superar estas métricas."
    )
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Accuracy (test)", f"{bl_metrics_test['accuracy']:.3f}")
    b2.metric("F1 (test)", f"{bl_metrics_test['f1']:.3f}")
    b3.metric("Precision (test)", f"{bl_metrics_test['precision']:.3f}")
    b4.metric("Recall (test)", f"{bl_metrics_test['recall']:.3f}")

    st.info(
        f"Features finales tras encoding: **{len(st.session_state.feature_cols)}** columnas. "
        "Continúa en la página **5 — Segmentación** o **6 — Clasificación**."
    )

elif st.session_state.X_train is not None:
    st.info(
        "Partición ya aplicada. Modifica los parámetros y vuelve a hacer clic para recalcular."
    )
    s1, s2, s3 = st.columns(3)
    s1.metric("Train", f"{len(st.session_state.X_train):,}")
    s2.metric("Validación", f"{len(st.session_state.X_val):,}")
    s3.metric("Test", f"{len(st.session_state.X_test):,}")
