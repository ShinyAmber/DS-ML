# 🎬 Predicción de la recaudación cinematográfica mediante Machine Learning

## 1. Descripción del proyecto

Este proyecto desarrolla un modelo de **Machine Learning supervisado capaz de predecir la recaudación (`revenue`) de una película** a partir de sus características conocidas antes de su estreno.

El objetivo es estudiar qué factores pueden influir en el rendimiento económico de una película y comprobar hasta qué punto es posible estimar su recaudación mediante diferentes algoritmos de regresión.

## 2. Objetivos

- Obtener y preparar datos cinematográficos para su análisis.
- Realizar un proceso de limpieza y análisis exploratorio (miniEDA).
- Identificar las variables relevantes para la predicción.
- Aplicar técnicas de Feature Engineering.
- Entrenar y comparar diferentes modelos de regresión.
- Optimizar los mejores modelos mediante GridSearchCV.
- Evaluar el rendimiento del modelo final con datos no utilizados durante el entrenamiento.
- Interpretar los resultados y analizar sus posibles aplicaciones en el ámbito cinematográfico.

## 3. Dataset

Para el desarrollo del proyecto se utiliza un dataset de películas de **TMDB (The Movie Database)**.

El conjunto de datos contiene información cinematográfica como:

- Presupuesto (`budget`).
- Recaudación (`revenue`).
- Duración (`runtime`).
- Géneros cinematográficos (`genres`).
- Popularidad (`popularity`).
- Valoración media (`vote_average`).
- Número de votos (`vote_count`).
- Fecha de estreno (`release_date`).

Se ha trabajado con películas estrenadas entre **1960 y 2025**, aplicando posteriormente diferentes filtros para garantizar una mayor fiabilidad de los datos utilizados en el entrenamiento.

### Variable objetivo

La variable que se pretende predecir es `revenue`, correspondiente a la recaudación de la película.

## 4. Proceso de trabajo

El proyecto se divide en tres fases principales:

### 01. Obtención de datos (`01_Fuentes.ipynb`)

- Obtención del dataset de TMDB.
- Exploración inicial de las fuentes.
- Preparación de los datos para su posterior procesamiento.

### 02. Limpieza y análisis exploratorio (`02_LimpiezaEDA.ipynb`)

Se realiza un proceso de limpieza para mejorar la calidad de los datos:

- Eliminación de columnas innecesarias.
- Selección de películas con recaudaciones conocidas y positivas.
- Tratamiento de valores nulos.
- Identificación de presupuestos desconocidos.
- Conversión y extracción del año de estreno.
- Codificación de los géneros mediante variables binarias (One-Hot Encoding).
- Análisis de distribuciones, relaciones entre variables y correlaciones.

El resultado es un dataset procesado preparado para la fase de modelado.

### 03. Entrenamiento y evaluación (`03_Entrenamiento_Evaluacion.ipynb`)

En esta fase se desarrolla el modelo predictivo.

**Feature Engineering:**

- Transformación logarítmica de `revenue` para reducir su asimetría.
- Transformación logarítmica del presupuesto (`budget`).
- Creación de indicadores para identificar presupuestos y duraciones desconocidos.
- Selección de variables numéricas y categóricas.

**Separación de datos:**

Se utiliza una división temporal para simular una situación real de predicción:

- Entrenamiento: películas de 1960 a 2012.
- Test: películas de 2013 a 2025.

De esta forma, el modelo aprende con películas del pasado y se evalúa con películas de años posteriores.

**Modelos entrenados:**

Se comparan los siguientes algoritmos:

1. Linear Regression.
2. Ridge Regression.
3. Lasso Regression.
4. Random Forest Regressor.
5. Gradient Boosting Regressor.
6. LightGBM.

También se establece un modelo Baseline basado en la media, que sirve como referencia para comprobar si los modelos entrenados aportan una mejora real.

**Optimización:**

Se utiliza Cross Validation temporal de 5 particiones para comparar los modelos y GridSearchCV para optimizar los hiperparámetros de los mejores candidatos.

## 5. Resultados

Tras comparar los modelos y optimizar los principales candidatos, el modelo seleccionado es **Random Forest Regressor**.

Sus hiperparámetros finales son:

| Hiperparámetro | Valor |
|---|---:|
| n_estimators | 600 |
| max_depth | 10 |

### Métricas de evaluación

Resultados obtenidos sobre el conjunto de test:

| Métrica | Resultado |
|---|---:|
| MAE (escala logarítmica) | 1.692 |
| RMSE (escala logarítmica) | 2.258 |
| R² | 0.603 |
| MAE (USD) | 35.281.166,98 |
| Error mediano (USD) | 1.764.384,44 |

El modelo obtiene un R² de 0.603, lo que indica que explica aproximadamente el 60,3 % de la variabilidad de la variable objetivo en el conjunto de test.

La evaluación también permite comprobar que el modelo mejora considerablemente respecto al Baseline.

### Interpretación

Los resultados muestran que es posible realizar estimaciones razonables de la recaudación cinematográfica utilizando características de las películas.

No obstante, la recaudación depende de numerosos factores externos que no están incluidos en el dataset, como las campañas de marketing, la distribución, la competencia en cartelera o las circunstancias del mercado.

Por tanto, el modelo debe entenderse como una herramienta de estimación y apoyo a la toma de decisiones, no como una predicción exacta.

## 6. Posibles aplicaciones de negocio

Un modelo de estas características podría resultar útil para:

- Realizar estimaciones preliminares de recaudación.
- Apoyar decisiones relacionadas con la inversión cinematográfica.
- Comparar el potencial comercial de diferentes proyectos.
- Identificar características asociadas a mayores ingresos.
- Facilitar análisis exploratorios para productoras y distribuidoras.

## 7. Estructura del repositorio

```text
DS-ML/
│
├── data/
│   ├── raw/
│   │   └── TMDB_movie_dataset_v11.csv (no incluido en GitHub: demasiado pesado para el repositorio)
│   │
│   ├── processed/
│   │   └── tmdb_limpio.csv
│   │
│   ├── train/
│   │   └── train.csv
│   │
│   └── test/
│       └── test.csv
│
├── notebooks/
│   ├── 01_Fuentes.ipynb
│   ├── 02_LimpiezaEDA.ipynb
│   └── 03_Entrenamiento_Evaluacion.ipynb
│
├── src/
│   ├── data_processing.py
│   ├── training.py
│   └── evaluation.py
│
├── models/
│   ├── final_model.pkl
│   └── trained_model_1.pkl … trained_model_7.pkl
│
├── docs/
│   ├── memoria.md
│   ├── Presentación - Machine Learning.pdf
│   └── imágenes de la memoria (image.png, image-1.png, …, image-5.png)
│
├── requirements.txt
│
└── README.md
```

Cada `trained_model_N.pkl` es uno de los modelos candidatos guardados durante la comparación en `training.py` (`trained_model_1.pkl` corresponde al baseline y los demás a los 6 algoritmos). `final_model.pkl` es el modelo elegido, reentrenado con todos los datos (train + test).

## 8. Instalación y ejecución

### Requisitos

- Python 3.10 o superior.
- Jupyter Notebook.
- Librerías de análisis de datos y Machine Learning.

### Instalación

Clonar el repositorio:

```bash
git clone https://github.com/ShinyAmber/DS-ML.git
```

Acceder a la carpeta del proyecto:

```bash
cd DS-ML
```

Instalar las dependencias:

```bash
pip install -r requirements.txt
```

Se recomienda ejecutar los notebooks siguiendo el orden indicado:

1. `01_Fuentes.ipynb`
2. `02_LimpiezaEDA.ipynb`
3. `03_Entrenamiento_Evaluacion.ipynb`

## 9. Limitaciones y futuras mejoras

Aunque los resultados obtenidos son satisfactorios, existen diferentes aspectos que podrían mejorarse en futuras iteraciones:

- Incorporar información sobre marketing y distribución.
- Añadir datos sobre productoras, directores y reparto.
- Incorporar información sobre competencia y fechas de estreno.
- Ampliar y actualizar el conjunto de datos.
- Investigar técnicas adicionales de Feature Engineering.
- Explorar otros algoritmos y estrategias de optimización.
- Evaluar el modelo con nuevos datos para comprobar su capacidad de generalización.

Una posible línea de desarrollo sería incorporar nuevas fuentes de información que permitan aproximarse mejor a las condiciones reales del mercado cinematográfico.

---

Gracias por leer este README! :)
