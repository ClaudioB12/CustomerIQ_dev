<<<<<<< HEAD
# CustomerIQ — Sistema Interactivo de Análisis de Clientes con ML

Aplicación web interactiva construida con **Streamlit** para análisis completo de datasets de clientes: exploración, limpieza, segmentación (clustering) y clasificación supervisada, con interpretación orientada a gerencia.

## Características principales

- **Genérico**: funciona con cualquier dataset CSV/XLSX/JSON/TSV
- **Segmentación**: K-Means + Clustering Jerárquico con evaluación por índice Silhouette
- **Clasificación**: Árbol de Decisión + Random Forest con Accuracy, F1, AUC y curva ROC
- **Anti data leakage**: escalado y encoding ajustados sólo sobre entrenamiento
- **Historial de experimentos** exportable a CSV
- **Predicción individual y por lote**
- **Reporte ejecutivo** descargable (HTML) + exportación de modelo (.pkl)

## Instalación

```bash
# 1. Clonar repositorio
git clone <url-del-repo>
cd CustomerIQ

# 2. Crear entorno virtual
python -m venv .venv

# Windows
.venv\Scripts\activate
# Linux/Mac
source .venv/bin/activate

# 3. Instalar dependencias
pip install -r requirements.txt
```

## Ejecución

```bash
streamlit run app.py
```

Abrir en el navegador: `http://localhost:8501`

## Flujo recomendado

| Paso | Página | Descripción |
|------|--------|-------------|
| 1 | Cargar Datos | Subir CSV, Excel, JSON o TSV |
| 2 | Exploración | EDA automático: distribuciones, correlaciones, nulos |
| 3 | Limpieza | Imputación, outliers y duplicados |
| 4 | Partición | Train/Val/Test + encoding + escalado + baseline |
| 5 | Segmentación | K-Means y clustering jerárquico |
| 6 | Clasificación | Árbol de Decisión y Random Forest |
| 7 | Comparación | ROC, matrices de confusión, interpretación gerencial |
| 8 | Reporte | Resumen ejecutivo y descargas |

## Estructura del proyecto

```
CustomerIQ/
├── app.py                  # Página principal y session_state global
├── requirements.txt
├── README.md
├── .gitignore
├── pages/                  # Páginas Streamlit multipágina
│   ├── 1_📁_Cargar_Datos.py
│   ├── 2_🔍_Exploracion.py
│   ├── 3_🧹_Limpieza.py
│   ├── 4_✂️_Particion.py
│   ├── 5_🎯_Segmentacion.py
│   ├── 6_🤖_Clasificacion.py
│   ├── 7_📊_Comparacion.py
│   └── 8_📑_Reporte.py
├── src/                    # Lógica de negocio (independiente de Streamlit)
│   ├── data_loader.py
│   ├── data_profiler.py
│   ├── cleaner.py
│   ├── preprocessor.py
│   ├── clustering.py
│   ├── classification.py
│   ├── evaluator.py
│   └── visualizer.py
├── models/                 # Modelos entrenados (.pkl) — generado en runtime
├── data/
│   ├── uploads/            # Archivos subidos temporalmente
│   └── processed/          # Datasets procesados
└── reports/                # Reportes HTML generados
```

## Stack tecnológico

- **Python** 3.10+
- **Streamlit** 1.35 — framework UI multipágina
- **scikit-learn** 1.5 — ML (clustering, clasificación, preprocesado)
- **pandas / numpy** — manipulación de datos
- **plotly** — visualizaciones interactivas
- **scipy** — dendrogramas
- **joblib** — persistencia de modelos
- **openpyxl** — soporte Excel

## Dataset de ejemplo

Puedes usar el dataset **Mall Customers** (disponible en Kaggle) para probar la aplicación. Cualquier dataset tabular con al menos una columna numérica y una columna objetivo binaria o multiclase funciona.
=======
# CustomerIQ_dev
>>>>>>> 481697796888cb3234f81f9b8f226067c856c4c6
