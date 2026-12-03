from enum import Enum

from pydantic import BaseModel, Field, model_validator


class PropiedadVivienda(str, Enum):
    RENT = 'RENT'
    MORTGAGE = 'MORTGAGE'
    OWN = 'OWN'
    OTHER = 'OTHER'


class IntencionPrestamo(str, Enum):
    EDUCATION = 'EDUCATION'
    MEDICAL = 'MEDICAL'
    VENTURE = 'VENTURE'
    PERSONAL = 'PERSONAL'
    DEBTCONSOLIDATION = 'DEBTCONSOLIDATION'
    HOMEIMPROVEMENT = 'HOMEIMPROVEMENT'


class Solicitud(BaseModel):
    """Datos de una solicitud de préstamo."""

    ingreso: float = Field(..., gt=0, description='Ingreso anual del solicitante')
    propiedad_vivienda: PropiedadVivienda
    duracion_empleo: float = Field(..., ge=0, lt=60, description='Años de antigüedad laboral')
    intencion_prestamo: IntencionPrestamo
    tasa_interes: float = Field(..., gt=0, le=100, description='Tipo de interés del préstamo (%)')
    monto_prestamo: float | None = Field(
        None, gt=0, description='Importe solicitado. Se usa para calcular porcentaje_ingreso si no se envía')
    porcentaje_ingreso: float | None = Field(
        None, ge=0, le=1, description='Importe del préstamo / ingreso anual (0-1)')

    @model_validator(mode='after')
    def calcular_porcentaje(self):
        if self.porcentaje_ingreso is None:
            if self.monto_prestamo is None:
                raise ValueError('Hay que enviar monto_prestamo o porcentaje_ingreso')
            # En el dataset original esta variable viene redondeada a 2 decimales
            self.porcentaje_ingreso = round(self.monto_prestamo / self.ingreso, 2)
        return self

    model_config = {
        'json_schema_extra': {
            'examples': [{
                'ingreso': 45000,
                'propiedad_vivienda': 'RENT',
                'duracion_empleo': 3,
                'intencion_prestamo': 'EDUCATION',
                'tasa_interes': 12.5,
                'monto_prestamo': 10000,
            }]
        }
    }


class Prediccion(BaseModel):
    modelo: str
    nombre: str
    probabilidad_impago: float
    prediccion: int = Field(..., description='1 = impago, 0 = cumple')
    etiqueta: str
    umbral: float


class Comparacion(BaseModel):
    porcentaje_ingreso: float
    predicciones: list[Prediccion]


class InfoModelo(BaseModel):
    clave: str
    nombre: str
    auc_cv: float
    auc_test: float
    accuracy: float
    precision: float
    recall: float
    f1: float
