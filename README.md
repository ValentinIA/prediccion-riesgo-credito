# Predicción de riesgo de crédito

Proyecto de *machine learning* para predecir si un solicitante **incumplirá el pago de un préstamo**. Cubre todo el ciclo: control de calidad de datos, análisis exploratorio, transformación, preselección de variables, comparación de seis algoritmos y empaquetado del modelo final en un `Pipeline` de scikit-learn serializado y listo para usar.

## Resultados

La métrica principal es el **ROC AUC**. Los seis modelos están empaquetados como `Pipeline` de scikit-learn (limpieza → `ColumnTransformer` → clasificador) y se entrenan sobre la misma partición (80 % entrenamiento / 20 % test, estratificada, `random_state=42`). El AUC de validación cruzada es la media de un *StratifiedKFold* de 5 particiones sobre el entrenamiento.

Métricas de `modelos/metricas.json` (5.699 solicitudes de test, umbral 0,5):

| Modelo | Notebook | AUC CV | AUC test | Exactitud | Precisión | Recall | F1 |
|---|---|---|---|---|---|---|---|
| **XGBoost** | `09` | **0,939** | **0,946** | 0,93 | 0,94 | 0,73 | 0,82 |
| Gradient boosting por histogramas | `10` | 0,936 | 0,943 | 0,93 | 0,94 | 0,71 | 0,81 |
| Random Forest | `08` | 0,925 | 0,933 | 0,93 | 0,94 | 0,71 | 0,81 |
| Árbol de decisión (poda `ccp_alpha=0.0015`) | `07` | 0,866 | 0,873 | 0,91 | 0,90 | 0,68 | 0,78 |
| KNN (k=5) | `06` | 0,861 | 0,869 | 0,89 | 0,84 | 0,63 | 0,72 |
| Regresión logística (L2, C=1) | `05` | 0,859 | 0,863 | 0,85 | 0,74 | 0,49 | 0,59 |

Precisión, recall y F1 se refieren a la clase positiva (impago).

El modelo por defecto de la API es **XGBoost**, el de mayor AUC. La regresión logística se mantiene como alternativa interpretable: queda unos 8 puntos de AUC por debajo de los modelos de boosting, lo que indica relaciones no lineales o interacciones que un modelo lineal no captura.

## Datos

[Credit Risk Dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset) (Kaggle). Según su descripción, simula datos de un buró de crédito. Tiene 32.581 registros y 12 columnas, que en el proyecto se renombran al español:

| Original | En el proyecto | Descripción |
|---|---|---|
| `person_age` | `edad` | Edad del solicitante |
| `person_income` | `ingreso` | Ingreso anual |
| `person_home_ownership` | `propiedad_vivienda` | Régimen de vivienda (`RENT`, `MORTGAGE`, `OWN`, `OTHER`) |
| `person_emp_length` | `duracion_empleo` | Años de antigüedad laboral |
| `loan_intent` | `intencion_prestamo` | Finalidad del préstamo |
| `loan_grade` | `calificacion_prestamo` | Calificación del préstamo (A–G) |
| `loan_amnt` | `monto_prestamo` | Importe solicitado |
| `loan_int_rate` | `tasa_interes` | Tipo de interés |
| `loan_percent_income` | `porcentaje_ingreso` | Importe del préstamo sobre el ingreso |
| `cb_person_default_on_file` | `incumplimiento_historial` | Impago previo registrado (Y/N) |
| `cb_person_cred_hist_length` | `duracion_credito` | Años de historial crediticio |
| `loan_status` | `estado_prestamo` | **Variable objetivo**: 1 = impago, 0 = cumple |

La clase positiva (impago) representa alrededor del **22 %** de los registros. No se aplica balanceo de clases.

## Flujo de trabajo

| Notebook | Contenido |
|---|---|
| `01_Importacion_Calidad_Datos` | Renombrado, tipos, 165 duplicados eliminados, nulos (`duracion_empleo`: 887, `tasa_interes`: 3.095) y valores atípicos (edad > 100, antigüedad laboral > 60 años) |
| `02_EDA` | Frecuencias, estadísticos y distribuciones. Se descartan las 106 filas con `propiedad_vivienda = OTHER` y se aplica `log1p` a `ingreso` |
| `03_Tranformació` | *One-hot* (vivienda, finalidad), codificación ordinal de la calificación (G → A), codificación binaria del historial y escalado MinMax |
| `04_Preseleccion_Variables` | Información mutua, correlaciones fuertes, RFECV con XGBoost e importancia por permutación. Partición 80/20 estratificada |
| `05` – `10` | Regresión logística, KNN, árbol de decisión, Random Forest, XGBoost y gradient boosting por histogramas, con búsqueda de hiperparámetros y validación cruzada |
| `11_Pipeline` | Limpieza reproducible (`scripts/limpieza_datos.py`) y `Pipeline` con `ColumnTransformer` + regresión logística, serializado con `joblib`. Generalizado a los seis modelos en `scripts/pipelines.py` y `scripts/entrenar_modelos.py` |
| `12_Test` | Evaluación del pipeline cargado desde disco: informe de clasificación, matriz de confusión y AUC por validación cruzada |

### Variables del modelo final

| Variable | Tratamiento |
|---|---|
| `ingreso` | `log1p` + MinMax |
| `tasa_interes`, `porcentaje_ingreso`, `duracion_empleo` | MinMax |
| `propiedad_vivienda` | *One-hot* con `OWN` y `RENT` (`MORTGAGE` y `OTHER` como referencia) |
| `intencion_prestamo` | *One-hot* con `DEBTCONSOLIDATION`, `HOMEIMPROVEMENT`, `MEDICAL` y `VENTURE` (`EDUCATION` y `PERSONAL` como referencia) |

Variables descartadas en la preselección:

| Variable | Motivo |
|---|---|
| `edad`,`intencion_prestamo_EDUCATION`, `intencion_prestamo_PERSONAL` | Información mutua con el objetivo ≈ 0 |
| `calificacion_prestamo`, `propiedad_vivienda_MORTGAGE` | Correlaciones fuertes |
| `incumplimiento_historial`,`monto_prestamo`,`duracion_credito` | Descartada por Recursive Feature Elimination |

## Estructura del repositorio

```
.
├── notebooks/              # Los 12 notebooks, en orden de ejecución
├── scripts/
│   ├── limpieza_datos.py   # Función de limpieza reutilizada en el pipeline
│   ├── pipelines.py        # Preprocesado común + los seis modelos con sus hiperparámetros
│   └── entrenar_modelos.py # Entrena, evalúa y serializa los seis pipelines
├── modelos/                # Un .joblib por modelo + metricas.json
├── api/
│   ├── main.py             # API FastAPI
│   ├── esquemas.py         # Esquemas de entrada y salida (Pydantic)
│   └── requirements.txt    # Dependencias del despliegue
├── tests/test_api.py
├── Dockerfile
├── datos/                  # No se versiona (ver .gitignore)
│   ├── originales/         # credit_risk_dataset.csv
│   ├── procesados/
│   └── entrenamiento/
├── environment.yml
└── README.md
```

## Cómo reproducirlo

**1. Crear el entorno con conda**

```bash
git clone https://github.com/<tu-usuario>/prediccion-riesgo-credito.git
cd prediccion-riesgo-credito
conda env create -f environment.yml
conda activate prediccion-riesgo-credito
python -m ipykernel install --user --name prediccion-riesgo-credito
```

**2. Descargar el dataset** desde [Kaggle](https://www.kaggle.com/datasets/laotse/credit-risk-dataset) y dejar `credit_risk_dataset.csv` en `datos/originales/`. Con la CLI de Kaggle:

```bash
kaggle datasets download -d laotse/credit-risk-dataset -p datos/originales --unzip
```

**3. Crear las carpetas de trabajo.** `datos/` no se versiona y los notebooks no crean carpetas al guardar.

```bash
# Linux / macOS
mkdir -p datos/originales datos/procesados datos/entrenamiento modelos
```

```powershell
# Windows (PowerShell)
mkdir datos/originales, datos/procesados, datos/entrenamiento, modelos
```

**4. Ejecutar los notebooks** desde `notebooks/` con el kernel `prediccion-riesgo-credito`.

**5. Reentrenar los seis pipelines** (desde la raíz del repositorio; regenera `modelos/`):

```bash
python -m scripts.entrenar_modelos
```

## API (FastAPI)

La API está desplegada en **https://prediccion-riesgo-credito-api.onrender.com** ([documentación interactiva](https://prediccion-riesgo-credito-api.onrender.com/docs)) desde su propio repositorio, [prediccion-riesgo-credito-API](https://github.com/ValentinIA/prediccion-riesgo-credito-API), que contiene solo la API y los modelos entrenados. El código de `api/` de este repositorio es el mismo, para probarla en local. La primera petición puede tardar alrededor de un minuto: el plan gratuito de Render suspende el servicio tras 15 minutos sin uso.

```bash
pip install -r api/requirements.txt
uvicorn api.main:app --reload
```

La documentación interactiva queda en `http://localhost:8000/docs`. Explicación completa de la API, con ejemplos: [`docs/API.md`](docs/API.md).

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/salud` | Estado y número de modelos cargados |
| `GET` | `/modelos` | Modelos disponibles con sus métricas, ordenados por AUC |
| `POST` | `/predecir` | Predicción con XGBoost; otro modelo con `?modelo=random_forest`, `knn`, etc. |
| `POST` | `/predecir/todos` | Predicción de los seis modelos para compararlos |

Cuerpo de la petición (`monto_prestamo` o `porcentaje_ingreso`; si solo llega el importe, la API calcula el porcentaje):

```json
{
  "ingreso": 45000,
  "propiedad_vivienda": "RENT",
  "duracion_empleo": 3,
  "intencion_prestamo": "EDUCATION",
  "tasa_interes": 12.5,
  "monto_prestamo": 10000
}
```

Respuesta de `/predecir`:

```json
{
  "modelo": "xgboost",
  "nombre": "XGBoost",
  "probabilidad_impago": 0.0568,
  "prediccion": 0,
  "etiqueta": "Cumple",
  "umbral": 0.5
}
```

Variables de entorno opcionales: `CORS_ORIGINS` (orígenes permitidos separados por comas, por defecto `*`; en producción conviene poner el dominio del portfolio), `MODELO_POR_DEFECTO` y `UMBRAL`.

**Despliegue con Docker** (Render, Railway, Fly.io, Hugging Face Spaces…; el contenedor usa la variable `PORT` que inyecta la plataforma):

```bash
docker build -t riesgo-credito-api .
docker run -p 8000:8000 -e CORS_ORIGINS=https://tu-portfolio.com riesgo-credito-api
```

**Tests:**

```bash
pip install pytest httpx
python -m pytest tests
```
