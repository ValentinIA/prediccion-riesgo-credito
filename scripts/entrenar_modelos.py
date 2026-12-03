"""Entrena, evalúa y serializa los pipelines de los seis modelos.

Uso (desde la raíz del repositorio):
    python -m scripts.entrenar_modelos

Genera en `modelos/` un .joblib por modelo y `metricas.json` con el AUC de
validación cruzada, el AUC de test y el informe de clasificación (umbral 0,5).
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from scripts.limpieza_datos import limpieza_datos
from scripts.pipelines import COLUMNAS_ENTRADA, MODELOS, RANDOM_STATE, crear_pipelines

RAIZ = Path(__file__).resolve().parent.parent
RUTA_DATOS = RAIZ / 'datos' / 'originales' / 'credit_risk_dataset.csv'
RUTA_MODELOS = RAIZ / 'modelos'


def cargar_datos():
    df = limpieza_datos(pd.read_csv(RUTA_DATOS))
    X = df[COLUMNAS_ENTRADA]
    y = df['estado_prestamo']
    # Misma partición que los notebooks 11 y 12
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)


def main():
    RUTA_MODELOS.mkdir(exist_ok=True)
    X_train, X_test, y_train, y_test = cargar_datos()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    metricas = {}
    for clave, pipeline in crear_pipelines().items():
        nombre, fichero = MODELOS[clave]
        print(f'Entrenando {nombre}...', flush=True)

        auc_cv = cross_val_score(pipeline, X_train, y_train, cv=skf, scoring='roc_auc', n_jobs=-1)
        pipeline.fit(X_train, y_train)

        prob = pipeline.predict_proba(X_test)[:, 1]
        pred = (prob >= 0.5).astype(int)

        metricas[clave] = {
            'nombre': nombre,
            'fichero': fichero,
            'auc_cv': round(float(auc_cv.mean()), 4),
            'auc_cv_std': round(float(auc_cv.std()), 4),
            'auc_test': round(float(roc_auc_score(y_test, prob)), 4),
            'accuracy': round(float(accuracy_score(y_test, pred)), 4),
            'precision': round(float(precision_score(y_test, pred)), 4),
            'recall': round(float(recall_score(y_test, pred)), 4),
            'f1': round(float(f1_score(y_test, pred)), 4),
            'matriz_confusion': confusion_matrix(y_test, pred).tolist(),
        }
        joblib.dump(pipeline, RUTA_MODELOS / fichero, compress=3)
        m = metricas[clave]
        print(f"  AUC CV {m['auc_cv']:.4f} ± {m['auc_cv_std']:.4f} | AUC test {m['auc_test']:.4f}")

    salida = {
        'generado': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'versiones': {'scikit-learn': sklearn.__version__, 'xgboost': xgboost.__version__},
        'n_train': len(X_train),
        'n_test': len(X_test),
        'umbral': 0.5,
        'modelos': metricas,
    }
    (RUTA_MODELOS / 'metricas.json').write_text(json.dumps(salida, indent=2, ensure_ascii=False), encoding='utf-8')
    print('\nResumen (ordenado por AUC test):')
    for clave, m in sorted(metricas.items(), key=lambda kv: -kv[1]['auc_test']):
        print(f"  {m['nombre']:<35} CV {m['auc_cv']:.4f}  test {m['auc_test']:.4f}")


if __name__ == '__main__':
    main()
