# Documentación de la API de riesgo de crédito

La API recibe los datos de una persona que pide un préstamo y devuelve **la probabilidad de que no lo devuelva** (impago), calculada con los modelos de *machine learning* del proyecto.

Es el puente entre los modelos entrenados (ficheros `.joblib` en `modelos/`) y cualquier aplicación que quiera usarlos, como el portfolio en Streamlit. La aplicación no necesita saber nada de scikit-learn: envía unos datos y recibe una respuesta.

```mermaid
flowchart LR
    A["Portfolio<br>(Streamlit)"] -- "petición HTTP con los datos<br>del solicitante (JSON)" --> B["API<br>(FastAPI)"]
    B -- "probabilidad de impago<br>(JSON)" --> A
    B --> C["6 modelos .joblib<br>cargados en memoria"]
```

---

## 1. Conceptos básicos

| Concepto | Qué significa aquí |
|---|---|
| **API** | Un programa que escucha peticiones en una dirección web y responde con datos, no con páginas. |
| **Ruta** (*endpoint*) | Cada dirección concreta de la API, como `/predecir` o `/modelos`. Cada una hace una cosa. |
| **GET** | Tipo de petición para **consultar** información. No se envían datos. Se puede abrir en el navegador. |
| **POST** | Tipo de petición para **enviar** datos y que la API haga algo con ellos (aquí: predecir). |
| **JSON** | El formato de texto en el que viajan los datos, de ida y de vuelta: `{"clave": valor}`. |
| **Código de estado** | Número que acompaña a cada respuesta: `200` = bien, `404` = no existe, `422` = datos incorrectos. |
| **Parámetro de consulta** | Opción que va en la URL después de `?`, como `/predecir?modelo=knn`. |

---

## 2. Arrancarla en local

Desde la raíz del repositorio, con el entorno activado:

```bash
conda activate prediccion-riesgo-credito
uvicorn api.main:app --reload
```

- `api.main` es el fichero `api/main.py` y `app` es la aplicación FastAPI que hay dentro.
- `--reload` reinicia el servidor solo cuando cambias el código (útil al desarrollar).
- Al arrancar, la API carga los seis modelos en memoria **una sola vez**. Después, cada predicción tarda milisegundos.

Queda disponible en **http://127.0.0.1:8000**.

### La página `/docs`

Abre **http://127.0.0.1:8000/docs** en el navegador. FastAPI genera ahí, automáticamente, una página con todas las rutas. Para probar una:

1. Despliega la ruta (por ejemplo `POST /predecir`).
2. Pulsa **Try it out**.
3. Edita el JSON de ejemplo que aparece y pulsa **Execute**.
4. Abajo verás la respuesta y el comando `curl` equivalente.

Es la forma más fácil de entender la API: jugar con ella.

---

## 3. Rutas

| Método | Ruta | Para qué sirve |
|---|---|---|
| `GET` | `/` | Información general: lista de modelos y modelo por defecto |
| `GET` | `/salud` | Comprobar que la API está viva y cuántos modelos tiene cargados |
| `GET` | `/modelos` | Los seis modelos con sus métricas, del mejor al peor |
| `POST` | `/predecir` | Predicción con **un** modelo (XGBoost si no se indica otro) |
| `POST` | `/predecir/todos` | Predicción con **los seis** modelos a la vez, para compararlos |

### `GET /` — información general

```bash
curl http://127.0.0.1:8000/
```

```json
{
  "mensaje": "API de riesgo de crédito",
  "documentacion": "/docs",
  "modelos": ["regresion_logistica", "knn", "arbol_decision", "random_forest", "xgboost", "hist_gradient_boosting"],
  "modelo_por_defecto": "xgboost"
}
```

Los valores de `modelos` son las **claves** que se usan para elegir modelo en `/predecir?modelo=...`.

### `GET /salud` — ¿está funcionando?

```bash
curl http://127.0.0.1:8000/salud
```

```json
{"estado": "ok", "modelos_cargados": 6}
```

Sirve para que el portfolio compruebe si la API responde antes de enseñar el formulario.

### `GET /modelos` — métricas de cada modelo

```bash
curl http://127.0.0.1:8000/modelos
```

```json
[
  {
    "clave": "xgboost",
    "nombre": "XGBoost",
    "auc_cv": 0.9392,
    "auc_test": 0.9463,
    "accuracy": 0.9317,
    "precision": 0.9444,
    "recall": 0.7284,
    "f1": 0.8225
  },
  ...
]
```

Las métricas se leen de `modelos/metricas.json`, que genera el script de entrenamiento. Están calculadas sobre el 20 % de datos que los modelos no vieron al entrenar:

| Métrica | Pregunta que responde |
|---|---|
| `auc_test` | ¿Qué tal ordena el modelo a los clientes de más a menos riesgo? 1 = perfecto, 0,5 = al azar. Es la métrica principal. |
| `auc_cv` | Lo mismo, medido con validación cruzada sobre el entrenamiento. Si se parece a `auc_test`, el modelo es estable. |
| `accuracy` | De todas las predicciones, ¿cuántas acierta? |
| `precision` | De los que el modelo marca como impago, ¿cuántos lo son de verdad? |
| `recall` | De los impagos reales, ¿cuántos detecta el modelo? |
| `f1` | Equilibrio entre `precision` y `recall`. |

### `POST /predecir` — predicción con un modelo

Hay que enviar los datos del solicitante en el cuerpo de la petición, en JSON:

```bash
curl -X POST http://127.0.0.1:8000/predecir \
  -H "Content-Type: application/json" \
  -d '{
    "ingreso": 45000,
    "propiedad_vivienda": "RENT",
    "duracion_empleo": 3,
    "intencion_prestamo": "EDUCATION",
    "tasa_interes": 12.5,
    "monto_prestamo": 10000
  }'
```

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

**Cómo leerlo:** según XGBoost, esta persona tiene un **5,7 %** de probabilidad de no devolver el préstamo. Como es menor que el umbral (50 %), la predicción es `0` → **Cumple**.

Para usar otro modelo, añade `?modelo=` con su clave:

```bash
curl -X POST "http://127.0.0.1:8000/predecir?modelo=random_forest" \
  -H "Content-Type: application/json" \
  -d '{"ingreso": 45000, "propiedad_vivienda": "RENT", "duracion_empleo": 3, "intencion_prestamo": "EDUCATION", "tasa_interes": 12.5, "monto_prestamo": 10000}'
```

```json
{"modelo": "random_forest", "nombre": "Random Forest", "probabilidad_impago": 0.089, "prediccion": 0, "etiqueta": "Cumple", "umbral": 0.5}
```

Un perfil de alto riesgo (ingreso bajo, interés alto, préstamo del 60 % del ingreso):

```json
{"ingreso": 15000, "propiedad_vivienda": "RENT", "duracion_empleo": 1, "intencion_prestamo": "MEDICAL", "tasa_interes": 22, "monto_prestamo": 9000}
```

```json
{"modelo": "xgboost", "nombre": "XGBoost", "probabilidad_impago": 0.9994, "prediccion": 1, "etiqueta": "Impago", "umbral": 0.5}
```

### `POST /predecir/todos` — comparar los seis modelos

Mismo cuerpo que `/predecir`. Devuelve una predicción por modelo:

```json
{
  "porcentaje_ingreso": 0.22,
  "predicciones": [
    {"modelo": "regresion_logistica", "nombre": "Regresión logística", "probabilidad_impago": 0.3408, "prediccion": 0, "etiqueta": "Cumple", "umbral": 0.5},
    {"modelo": "knn", "nombre": "KNN (k=5)", "probabilidad_impago": 0.0, "prediccion": 0, "etiqueta": "Cumple", "umbral": 0.5},
    {"modelo": "arbol_decision", "nombre": "Árbol de decisión", "probabilidad_impago": 0.0592, "prediccion": 0, "etiqueta": "Cumple", "umbral": 0.5},
    {"modelo": "random_forest", "nombre": "Random Forest", "probabilidad_impago": 0.089, "prediccion": 0, "etiqueta": "Cumple", "umbral": 0.5},
    {"modelo": "xgboost", "nombre": "XGBoost", "probabilidad_impago": 0.0568, "prediccion": 0, "etiqueta": "Cumple", "umbral": 0.5},
    {"modelo": "hist_gradient_boosting", "nombre": "Gradient boosting por histogramas", "probabilidad_impago": 0.0719, "prediccion": 0, "etiqueta": "Cumple", "umbral": 0.5}
  ]
}
```

`porcentaje_ingreso` es el valor que la API ha calculado (10.000 / 45.000 ≈ 0,22), para que se vea qué recibieron los modelos.

Fíjate en que los modelos **no dan la misma probabilidad**: la regresión logística dice 34 % y XGBoost 5,7 %. Es normal, cada algoritmo aprende de forma distinta. El KNN da probabilidades "a saltos" (0, 0,2, 0,4…) porque mira a los 5 vecinos más parecidos y cuenta cuántos fueron impago.

---

## 4. Datos de entrada

| Campo | Tipo | Obligatorio | Valores permitidos | Qué es |
|---|---|---|---|---|
| `ingreso` | número | sí | mayor que 0 | Ingreso anual del solicitante |
| `propiedad_vivienda` | texto | sí | `RENT`, `MORTGAGE`, `OWN`, `OTHER` | Alquiler, hipoteca, propia u otra |
| `duracion_empleo` | número | sí | de 0 a menos de 60 | Años trabajando en el empleo actual |
| `intencion_prestamo` | texto | sí | `EDUCATION`, `MEDICAL`, `VENTURE`, `PERSONAL`, `DEBTCONSOLIDATION`, `HOMEIMPROVEMENT` | Para qué es el préstamo: estudios, gastos médicos, negocio, personal, reunificar deudas, reformas |
| `tasa_interes` | número | sí | mayor que 0, hasta 100 | Tipo de interés del préstamo, en % (12.5 = 12,5 %) |
| `monto_prestamo` | número | uno de los dos | mayor que 0 | Importe que se pide |
| `porcentaje_ingreso` | número | uno de los dos | de 0 a 1 | Importe / ingreso anual (0.22 = el préstamo es el 22 % del ingreso) |

**Sobre `monto_prestamo` y `porcentaje_ingreso`:** los modelos usan el porcentaje, no el importe. Lo normal es que un formulario pida el importe, así que la API acepta cualquiera de los dos:

- Si envías `monto_prestamo`, la API calcula `porcentaje_ingreso = monto_prestamo / ingreso`, redondeado a 2 decimales como en el dataset original.
- Si envías `porcentaje_ingreso`, se usa tal cual.
- Si no envías ninguno, la API responde con error `422`.

Los textos de `propiedad_vivienda` e `intencion_prestamo` van **en inglés y en mayúsculas**, porque son los valores que había en los datos de entrenamiento. El portfolio puede mostrar etiquetas en español y traducirlas antes de enviarlas.

## 5. Datos de salida

| Campo | Qué es |
|---|---|
| `modelo` | Clave del modelo usado |
| `nombre` | Nombre legible del modelo |
| `probabilidad_impago` | Probabilidad de impago, de 0 a 1 (0.0568 = 5,68 %). **Es el dato importante.** |
| `prediccion` | `1` si la probabilidad es mayor o igual que el umbral (impago), `0` si no (cumple) |
| `etiqueta` | `"Impago"` o `"Cumple"`, lo mismo que `prediccion` en texto |
| `umbral` | Punto de corte usado para decidir: 0.5 por defecto |

> **Probabilidad frente a predicción.** La predicción es solo la probabilidad pasada por el umbral. Con umbral 0,5, alguien con un 49 % de riesgo sale "Cumple" y alguien con un 51 % sale "Impago", aunque los dos sean casi igual de arriesgados. Por eso en una demo conviene enseñar sobre todo la probabilidad.

---

## 6. Errores

| Código | Cuándo pasa | Ejemplo de respuesta |
|---|---|---|
| `404` | El modelo pedido en `?modelo=` no existe | `{"detail": "Modelo 'foo' no disponible. Opciones: ['regresion_logistica', 'knn', ...]"}` |
| `422` | Falta un campo obligatorio, un número está fuera de rango o un texto no es uno de los permitidos | ver abajo |

Ejemplo de `422` al enviar `"propiedad_vivienda": "CASA"`:

```json
{
  "detail": [{
    "type": "enum",
    "loc": ["body", "propiedad_vivienda"],
    "msg": "Input should be 'RENT', 'MORTGAGE', 'OWN' or 'OTHER'",
    "input": "CASA"
  }]
}
```

`loc` dice **qué campo** falla y `msg` **por qué**. Estos mensajes los genera FastAPI automáticamente a partir de las reglas de `api/esquemas.py`.

---

## 7. Qué pasa por dentro de una predicción

```mermaid
sequenceDiagram
    participant C as Cliente
    participant V as Validación (Pydantic)
    participant P as Pipeline (.joblib)
    C->>V: JSON con los datos
    V-->>C: 422 si algo no cuadra
    V->>V: calcula porcentaje_ingreso si falta
    V->>P: tabla de 1 fila (DataFrame)
    P->>P: one-hot, log(ingreso), escalado MinMax
    P->>P: el modelo calcula la probabilidad
    P-->>C: probabilidad + predicción (JSON)
```

1. **Validación.** `api/esquemas.py` define con Pydantic qué campos hay, de qué tipo y en qué rango. Si algo falla, la petición no llega a los modelos.
2. **Tabla de una fila.** Los datos se convierten en un `DataFrame` de pandas con las mismas columnas que se usaron al entrenar.
3. **Pipeline.** Cada `.joblib` no es solo el modelo: es un `Pipeline` de scikit-learn que incluye **el preprocesado y el modelo juntos**. Por eso la API envía los datos "en crudo" (`"RENT"`, `45000`…) y el pipeline aplica por sí mismo:
   - *one-hot* a vivienda y finalidad del préstamo,
   - `log1p` y escalado al ingreso,
   - escalado MinMax al resto de números,

   con los mismos parámetros aprendidos en el entrenamiento. Esto evita el error más típico al desplegar modelos: transformar los datos de forma distinta en producción que en el entrenamiento.
4. **Probabilidad.** El modelo devuelve la probabilidad de impago, la API la compara con el umbral y responde.

---

## 8. Llamarla desde Python

Con `requests`:

```python
import requests

datos = {
    "ingreso": 45000,
    "propiedad_vivienda": "RENT",
    "duracion_empleo": 3,
    "intencion_prestamo": "EDUCATION",
    "tasa_interes": 12.5,
    "monto_prestamo": 10000,
}

r = requests.post("http://127.0.0.1:8000/predecir", json=datos, timeout=10)
r.raise_for_status()          # lanza un error si el código no es 2xx
resultado = r.json()
print(f"{resultado['nombre']}: {resultado['probabilidad_impago']:.1%} de riesgo")
# XGBoost: 5.7% de riesgo
```

Sin dependencias externas, solo con la librería estándar (`urllib`):

```python
import json
from urllib.request import Request, urlopen

peticion = Request(
    "http://127.0.0.1:8000/predecir/todos",
    data=json.dumps(datos).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urlopen(peticion, timeout=10) as respuesta:
    resultado = json.load(respuesta)

for p in resultado["predicciones"]:
    print(f"{p['nombre']:<35} {p['probabilidad_impago']:.1%}")
```

---

## 9. Configuración

Se cambia con variables de entorno, sin tocar el código:

| Variable | Por defecto | Para qué |
|---|---|---|
| `CORS_ORIGINS` | `*` (cualquiera) | Qué webs pueden llamar a la API desde el navegador. En producción: `https://valentin-portfolio.streamlit.app` |
| `MODELO_POR_DEFECTO` | `xgboost` | Modelo que usa `/predecir` si no se indica `?modelo=` |
| `UMBRAL` | `0.5` | Probabilidad a partir de la cual se predice impago |
| `RUTA_MODELOS` | `modelos/` | Carpeta de los `.joblib` y `metricas.json` |

> **CORS** es una protección de los navegadores: una web solo puede llamar a una API de otro dominio si la API lo permite. Streamlit llama a la API desde el servidor de Python, no desde el navegador, así que no le afecta. Aun así conviene restringirlo en producción.

---

## 10. Ficheros

| Fichero | Contenido |
|---|---|
| `api/main.py` | La aplicación: carga de modelos al arrancar y las cinco rutas |
| `api/esquemas.py` | Qué datos entran y salen, y sus reglas de validación |
| `api/requirements.txt` | Dependencias para desplegarla, con las versiones exactas del entrenamiento |
| `modelos/*.joblib` | Los seis pipelines entrenados |
| `modelos/metricas.json` | Métricas de cada modelo, que sirve `/modelos` |
| `scripts/pipelines.py` | Cómo se construye cada pipeline (preprocesado + hiperparámetros) |
| `scripts/entrenar_modelos.py` | Reentrena los seis modelos y regenera `modelos/` |
| `tests/test_api.py` | Tests automáticos (`python -m pytest tests`) |
| `Dockerfile` | Receta para empaquetar la API y desplegarla en un servidor |

> Las versiones de `scikit-learn` y `xgboost` en `api/requirements.txt` **deben coincidir** con las usadas al entrenar. Un `.joblib` guardado con una versión puede fallar, o dar resultados distintos, si se carga con otra.

---

## 11. Limitaciones

- El dataset es **simulado** (Kaggle, datos de un buró de crédito ficticio). La API es una demostración técnica: no debe usarse para decidir préstamos reales.
- Solo usa 6 variables. Un sistema real tendría en cuenta muchas más, como el historial de pagos o las deudas actuales.
- El umbral de 0,5 no está optimizado. En un caso real se elegiría según el coste de equivocarse en cada sentido: conceder un préstamo que no se devuelve, o rechazar a un buen cliente.
