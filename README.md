# ucv_sistemas_lab13
# Laboratorio 13 - Perceptrón Multicapa (MLP)

## 1. Descripción del proyecto

Implementación de una red neuronal multicapa (MLP) utilizando Python y Scikit-Learn para predecir el abandono de clientes (Customer Churn).

El proyecto utiliza el dataset Telco Customer Churn de IBM y aplica técnicas de procesamiento de datos, entrenamiento, evaluación y pruebas automatizadas.

## 2. Tecnologías utilizadas

- Python 3.12
- Pandas 2.2.3
- Scikit-Learn 1.5.2
- Pytest 8.3.3
- Pytest-Cov 5.0.0
- Git y GitHub
- GitHub Actions

## 3. Estructura del proyecto

```text
ucv_sistemas_lab13/
├── data/
│   ├── customer_churn.csv
│   └── resultados_comparacion_mlp.csv
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── model.py
│   ├── evaluate.py
│   ├── main.py
│   └── compare_models.py
├── tests/
│   └── test_model.py
├── .github/
│   └── workflows/
│       └── ci.yml
├── pytest.ini
├── requirements.txt
├── README.md
└── .gitignore
```

## 4. Instalación

Clonar el repositorio:

```bash
git clone https://github.com/Jim-x2/ucv_sistemas_lab13.git
```

Ingresar al proyecto:

```bash
cd ucv_sistemas_lab13
```

Crear entorno virtual:

```bash
python -m venv venv
```

Activar entorno virtual en Windows Git Bash:

```bash
source venv/Scripts/activate
```

Instalar dependencias:

```bash
pip install -r requirements.txt
```

## 5. Ejecución del modelo

Ejecutar el entrenamiento:

```bash
python -m src.main
```

Ejecutar la comparación de arquitecturas:

```bash
python -m src.compare_models
```

## 6. Arquitecturas evaluadas

Se entrenaron tres arquitecturas:

- MLP (8,)
- MLP (16, 8)
- MLP (32, 16, 8)

## 7. Resultados experimentales

| Arquitectura | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| (8,) | 79.43% | 63.83% | 52.23% | 57.45% |
| (16, 8) | 77.06% | 58.50% | 47.24% | 52.27% |
| (32, 16, 8) | 75.97% | 55.47% | 48.84% | 51.94% |

La arquitectura (8,) obtuvo el mejor Accuracy y F1-score, además del menor tiempo de entrenamiento.

## 8. Pruebas unitarias

Para ejecutar las pruebas:

```bash
pytest -v
```

Resultado obtenido:

1 passed

## 9. Integración continua

Se configuró GitHub Actions para ejecutar automáticamente las pruebas unitarias cuando se realizan cambios en el repositorio.

Estado de las ejecuciones:
- Python CI #1: Success.
- Python CI #2: Success.

## 10. Conclusión

Se implementó y evaluó una red neuronal multicapa para la predicción del abandono de clientes.

La arquitectura (8,) presentó el mejor rendimiento general entre las tres configuraciones evaluadas, alcanzando un Accuracy de 79.43% y un F1-score de 57.45%.

El laboratorio permitió aplicar técnicas de aprendizaje automático e integrar prácticas de ingeniería de software mediante Git, GitHub, Pytest y GitHub Actions.
