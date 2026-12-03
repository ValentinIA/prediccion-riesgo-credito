"""API de predicción de riesgo de crédito.

Arranque local (desde la raíz del repositorio):
    uvicorn api.main:app --reload
"""
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.esquemas import Comparacion, InfoModelo, Prediccion, Solicitud

RUTA_MODELOS = Path(os.getenv('RUTA_MODELOS', Path(__file__).resolve().parent.parent / 'modelos'))
MODELO_POR_DEFECTO = os.getenv('MODELO_POR_DEFECTO', 'xgboost')
UMBRAL = float(os.getenv('UMBRAL', 0.5))

# Mismo orden de columnas que en el entrenamiento (scripts/pipelines.py)
COLUMNAS_ENTRADA = ['ingreso', 'propiedad_vivienda', 'duracion_empleo', 'intencion_prestamo',
                    'tasa_interes', 'porcentaje_ingreso']

estado = {'modelos': {}, 'metricas': {}}


@asynccontextmanager
async def lifespan(app: FastAPI):
    metricas = json.loads((RUTA_MODELOS / 'metricas.json').read_text(encoding='utf-8'))['modelos']
    estado['metricas'] = metricas
    estado['modelos'] = {clave: joblib.load(RUTA_MODELOS / m['fichero']) for clave, m in metricas.items()}
    yield
    estado['modelos'].clear()


app = FastAPI(
    title='API de riesgo de crédito',
    description='Probabilidad de impago de un préstamo con seis modelos de machine learning '
                '(regresión logística, KNN, árbol de decisión, Random Forest, XGBoost y '
                'gradient boosting por histogramas).',
    version='1.0.0',
    lifespan=lifespan,
)

origenes = [o.strip() for o in os.getenv('CORS_ORIGINS', '*').split(',') if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origenes,
    allow_methods=['GET', 'POST'],
    allow_headers=['*'],
)


def _a_dataframe(solicitud: Solicitud) -> pd.DataFrame:
    datos = solicitud.model_dump(mode='json')
    return pd.DataFrame([{col: datos[col] for col in COLUMNAS_ENTRADA}])


def _predecir(clave: str, X: pd.DataFrame) -> Prediccion:
    prob = float(estado['modelos'][clave].predict_proba(X)[0, 1])
    pred = int(prob >= UMBRAL)
    return Prediccion(
        modelo=clave,
        nombre=estado['metricas'][clave]['nombre'],
        probabilidad_impago=round(prob, 4),
        prediccion=pred,
        etiqueta='Impago' if pred else 'Cumple',
        umbral=UMBRAL,
    )


@app.get('/', tags=['general'])
def raiz():
    return {'mensaje': 'API de riesgo de crédito', 'documentacion': '/docs',
            'modelos': list(estado['modelos']), 'modelo_por_defecto': MODELO_POR_DEFECTO}


@app.get('/salud', tags=['general'])
def salud():
    return {'estado': 'ok', 'modelos_cargados': len(estado['modelos'])}


@app.get('/modelos', response_model=list[InfoModelo], tags=['modelos'])
def listar_modelos():
    """Modelos disponibles con sus métricas sobre el conjunto de test, ordenados por AUC."""
    filas = [InfoModelo(clave=clave, **{k: m[k] for k in InfoModelo.model_fields if k != 'clave'})
             for clave, m in estado['metricas'].items()]
    return sorted(filas, key=lambda f: -f.auc_test)


@app.post('/predecir', response_model=Prediccion, tags=['prediccion'])
def predecir(solicitud: Solicitud, modelo: str | None = None):
    """Predicción con un modelo (por defecto, el mejor: XGBoost). Elige otro con `?modelo=clave`."""
    clave = modelo or MODELO_POR_DEFECTO
    if clave not in estado['modelos']:
        raise HTTPException(404, f"Modelo '{clave}' no disponible. Opciones: {list(estado['modelos'])}")
    return _predecir(clave, _a_dataframe(solicitud))


@app.post('/predecir/todos', response_model=Comparacion, tags=['prediccion'])
def predecir_todos(solicitud: Solicitud):
    """Predicción de los seis modelos para comparar sus respuestas."""
    X = _a_dataframe(solicitud)
    return Comparacion(
        porcentaje_ingreso=solicitud.porcentaje_ingreso,
        predicciones=[_predecir(clave, X) for clave in estado['modelos']],
    )
