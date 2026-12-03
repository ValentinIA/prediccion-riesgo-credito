import pytest
from fastapi.testclient import TestClient

from api.main import app

SOLICITUD = {
    'ingreso': 45000,
    'propiedad_vivienda': 'RENT',
    'duracion_empleo': 3,
    'intencion_prestamo': 'EDUCATION',
    'tasa_interes': 12.5,
    'monto_prestamo': 10000,
}


@pytest.fixture(scope='module')
def cliente():
    with TestClient(app) as c:
        yield c


def test_salud(cliente):
    r = cliente.get('/salud')
    assert r.status_code == 200
    assert r.json()['modelos_cargados'] == 6


def test_modelos_ordenados_por_auc(cliente):
    modelos = cliente.get('/modelos').json()
    assert len(modelos) == 6
    aucs = [m['auc_test'] for m in modelos]
    assert aucs == sorted(aucs, reverse=True)


def test_predecir_por_defecto(cliente):
    r = cliente.post('/predecir', json=SOLICITUD)
    assert r.status_code == 200
    cuerpo = r.json()
    assert cuerpo['modelo'] == 'xgboost'
    assert 0 <= cuerpo['probabilidad_impago'] <= 1
    assert cuerpo['prediccion'] in (0, 1)


@pytest.mark.parametrize('modelo', ['regresion_logistica', 'knn', 'arbol_decision',
                                    'random_forest', 'xgboost', 'hist_gradient_boosting'])
def test_predecir_cada_modelo(cliente, modelo):
    r = cliente.post(f'/predecir?modelo={modelo}', json=SOLICITUD)
    assert r.status_code == 200
    assert r.json()['modelo'] == modelo


def test_predecir_todos(cliente):
    r = cliente.post('/predecir/todos', json=SOLICITUD)
    assert r.status_code == 200
    cuerpo = r.json()
    assert cuerpo['porcentaje_ingreso'] == 0.22
    assert len(cuerpo['predicciones']) == 6


def test_alto_riesgo_vs_bajo_riesgo(cliente):
    bajo = {**SOLICITUD, 'ingreso': 150000, 'propiedad_vivienda': 'MORTGAGE',
            'tasa_interes': 6, 'monto_prestamo': 5000}
    alto = {**SOLICITUD, 'ingreso': 15000, 'tasa_interes': 22, 'monto_prestamo': 9000}
    p_bajo = cliente.post('/predecir', json=bajo).json()['probabilidad_impago']
    p_alto = cliente.post('/predecir', json=alto).json()['probabilidad_impago']
    assert p_alto > p_bajo


def test_modelo_inexistente(cliente):
    assert cliente.post('/predecir?modelo=foo', json=SOLICITUD).status_code == 404


def test_falta_monto_y_porcentaje(cliente):
    datos = {k: v for k, v in SOLICITUD.items() if k != 'monto_prestamo'}
    assert cliente.post('/predecir', json=datos).status_code == 422


def test_categoria_invalida(cliente):
    assert cliente.post('/predecir', json={**SOLICITUD, 'propiedad_vivienda': 'CASTILLO'}).status_code == 422
