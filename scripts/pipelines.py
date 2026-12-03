"""Definición de los pipelines de los seis modelos del proyecto.

Todos comparten el mismo preprocesado (el del notebook 11) y reciben como
entrada las columnas que devuelve `limpieza_datos`, sin transformar.
Los hiperparámetros son los finales elegidos en los notebooks 05-10.
"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

RANDOM_STATE = 42

# Columnas de entrada que espera cualquier pipeline
COLUMNAS_ENTRADA = [
    'ingreso',
    'propiedad_vivienda',
    'duracion_empleo',
    'intencion_prestamo',
    'tasa_interes',
    'porcentaje_ingreso',
]

CATEGORIAS = {
    'propiedad_vivienda': ['RENT', 'MORTGAGE', 'OWN', 'OTHER'],
    'intencion_prestamo': ['EDUCATION', 'MEDICAL', 'VENTURE', 'PERSONAL',
                           'DEBTCONSOLIDATION', 'HOMEIMPROVEMENT'],
}


def crear_preprocesado():
    """ColumnTransformer del notebook 11 (variables preseleccionadas en el 04)."""
    ohe = OneHotEncoder(
        # Solo se codifican las categorías que sobrevivieron a la preselección;
        # el resto (MORTGAGE, OTHER, EDUCATION, PERSONAL) queda como referencia.
        categories=[
            ['OWN', 'RENT'],
            ['DEBTCONSOLIDATION', 'HOMEIMPROVEMENT', 'MEDICAL', 'VENTURE'],
        ],
        sparse_output=False,
        handle_unknown='ignore',
    )

    ingreso_pipe = Pipeline([
        ('log', FunctionTransformer(np.log1p, feature_names_out='one-to-one')),
        ('scaler', MinMaxScaler()),
    ])

    return ColumnTransformer(
        transformers=[
            ('ohe', ohe, ['propiedad_vivienda', 'intencion_prestamo']),
            ('log_ingreso', ingreso_pipe, ['ingreso']),
            ('scaler', MinMaxScaler(),
             ['tasa_interes', 'porcentaje_ingreso', 'duracion_empleo']),
        ],
        remainder='drop',
    )


def _modelos():
    """Clasificadores con los hiperparámetros finales de cada notebook."""
    return {
        # 05_Regresion_Logistica
        'regresion_logistica': LogisticRegression(
            max_iter=1000, solver='saga', penalty='l2', C=1.0, random_state=RANDOM_STATE),
        # 06_KNN
        'knn': KNeighborsClassifier(n_neighbors=5),
        # 07_Arbol_de_decision
        'arbol_decision': DecisionTreeClassifier(ccp_alpha=0.0015, random_state=RANDOM_STATE),
        # 08_Random_forest
        'random_forest': RandomForestClassifier(
            n_estimators=100, max_depth=None, min_samples_leaf=4,
            random_state=RANDOM_STATE, n_jobs=-1),
        # 09_XGboost
        'xgboost': XGBClassifier(
            subsample=0.8, reg_lambda=5, reg_alpha=1, n_estimators=300, max_depth=7,
            learning_rate=0.05, colsample_bytree=0.8, eval_metric='auc',
            random_state=RANDOM_STATE, n_jobs=-1),
        # 10_LightGBM (gradient boosting por histogramas, mejor combinación del RandomizedSearchCV)
        'hist_gradient_boosting': HistGradientBoostingClassifier(
            min_samples_leaf=50, max_leaf_nodes=31, max_iter=200, learning_rate=0.1,
            l2_regularization=10.0, random_state=RANDOM_STATE),
    }


# Nombre legible y fichero de cada modelo
MODELOS = {
    'regresion_logistica': ('Regresión logística', 'Regresion_Logistica.joblib'),
    'knn': ('KNN (k=5)', 'KNN.joblib'),
    'arbol_decision': ('Árbol de decisión', 'Arbol_Decision.joblib'),
    'random_forest': ('Random Forest', 'Random_Forest.joblib'),
    'xgboost': ('XGBoost', 'XGBoost.joblib'),
    'hist_gradient_boosting': ('Gradient boosting por histogramas', 'HistGradientBoosting.joblib'),
}


def crear_pipelines():
    """Devuelve {clave: Pipeline(preprocesado + modelo)} para los seis modelos."""
    return {
        clave: Pipeline([
            ('transformacion', crear_preprocesado()),
            ('modelo', modelo),
        ])
        for clave, modelo in _modelos().items()
    }
