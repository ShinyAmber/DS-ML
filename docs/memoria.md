# Memoria - Proyecto Machine Learning

## **1. Problema de negacio**

En este proyecto, vamos a crear un modelo de Machine Learning capaz de predecir la recaudación de una pelicula en base a su información disponible sobre su produccion y sus características princiaples.

La recaudación de una pelicula depende de varios factores, como son el presupuesto, la duración, los generos, etc...

Este proyecto tiene como objetivo entrenar un modelo que prediga la recaudación usando variables que pueden conocerse antes del estreno.

## ** 2. Datos y fuentes **


Los datos son extraidos gracias a un dataset de peliculas de TMDB descargado desde Kaggle.
Este dataset no se puede subir al git debido a su alto peso, pero se puede obtener desde este enlace: <a href="https://www.kaggle.com/datasets/asaniczka/tmdb-movies-dataset-2023-930k-movies/data">https://www.kaggle.com/datasets/asaniczka/tmdb-movies-dataset-2023-930k-movies/data</a>

Los datos los guardamos en la carpeta /data/raw, con el nombre 'TMDB_movie_dataset_v11.csv'

Antes de hacer la limpieza, nos quedamos con las variables de:

- Id y titulo de la peli
- Valoracion media
- Numero de votos
- Estado de la pelicula
- Fecha de estreno
- Recaudación (`revenue`) **(Target)**
- Duracion (`runtime`)
- Presupuesto (`budget`)
- Popularidad
- Generos

Como hemos indicado antes, **nuestra variable objetivo es `revenue`**.

## **3. Limpieza y preparación de los datos**

La limpieza la realizamos en `02_LimpiezaEDA.ipynb`

Los pasos han sido:

1.- Acotar quitando columnas innecesarias para nuestros modelos (id, links, etc...)
2.- Quedarnos con solo las peliculas ya estrenadas
3.- Eliminar las peliculas no validas (recaudacion 0) y convertir a NaN las que tienen presupuesto desconocido
4.- Acotar de 1960 a 2025
5.- Definir como NaN las peliculas de duración 0 o mas de 250 minutos
6.- Creacion de columnas de "año" y separar generos por columnas

## **4. MiniEDA**

En el mismo notebook (`02_LimpiezaEDA`), hacemos el miniEDA correspondiente para conocer bien nuestras variables target y features

En estas podemos var la represtación de la recaudación:
![alt text](image.png)

<br>

Y enn esta, vemos la relación entre el presupuesto y la recaudación:
![alt text](image-1.png)

> Esta grafica nos indica que hay una relación bastante clara entre: a mas presupuesto, mas recaudacion (aunque tambien tenemos outliers muy diversos)

<br>

Con esta grafica vemos la relación entre recaudación y genero:
![alt text](image-2.png)

La de recaudacion media por año:
![alt text](image-3.png)

Y por ultimo, vemos la que mas nos importará a la hora de hacer los modelos: la correlación entre variables:
![alt text](image-4.png)

## **5.- Preparación de variables y "feature engineering"**


En el notebook `03_Entrenamiento_Evaluacion.ipynb` aplicamos un umbral de 1000 USD como minimo para la recaudación y construímos las siguientes features:

`log_revenue, log_budget,budget_missing, runtime_mssing, runtime` y `year`

## **6.- Estrategia usada para entrenar y validar**


Para hacer el entrenamiento y el test, hemos dividido los datos de esta forma:

- Entrenamiento: Peliculas de **1960** a **2012**
- Test: Peliculas restantes de **2013** a **2025**

Los modelos que vamos a probar son 6 supervisados, ademas del Baseline:

Regresion Lineal, Ridge, Lasso, Random Forest Regressor, Gradient Boosting Regressor, LightGBM Regressor.

Todos estos modelos se integran en un Pipeline, incorporando el preprocesamiento y el estimador, para realizar la imputación y escalado en cada validación, reduciendo la fuga de datos.

## **7.- Ajuste y selección del. modelo**

Para hacer la crossvalidation temporal, usamos un GridSearchCV y así podemos ajustar correctamente sus hiperprarmetros.

Despues de realizar la crossvalidation, el modelo elegido debido a su menor RMSE es el **Random Forest**

Al terminar esta evaluación sobre el test, entrenamos el pipeline con todos los dato y lo guardamos en `models/final_model.pkl`

## **8.- Evaluacion y resultados**

El modelo reduce el RMSE en escala logarítmica frente al baseline y obtiene un R2 de 0,603. En términos generales, explica alrededor del 60,3 % de la variabilidad observada en el target transformado dentro del conjunto de test.

También se calcula el error tras volver a dólares mediante la función exponencial:

MAE: 35.281.166,98 USD.
Error absoluto mediano: 1.764.384,44 USD.
RMSE: 138.115.018,28 USD.

Estas cifras en dólares muestran que los errores pueden ser muy elevados, especialmente por la influencia de películas con recaudaciones muy dispares (outliers de manual).

Este modelo mejora el resultado del baseline, pero el error sigue siendo importante para decisiones financieras, por lo que su uso deberá estar mas enfocado a una estimación preliminar, no exacta.

## **9.- Interpretabilidad**
---
Se utiliza **permutation importance** sobre test para medir el empeoramiento del rendimiento cuando se desordena una variable, cuando mas empeora el RMSE, mas contribuye esa variable a la hora de predecir.

![alt text](image-5.png)

## **10.- Conclusión**
---
La verdad, al hacer este proyecto me he encontrado con muchas dificultades, ya que todos estos conceptos los he ido viendo a un ritmo bastante rapido para mi, y, al estar en una epoca personal no muy agradable, me ha resultado mas costoso.

Lo bueno: que he conseguido demostrar como se construye un modelo de regresión supervisada, en este caso, sobre películas.

El que obtiene mejores resultados ha sido el Random Forest, ya que ha alcanzado un r2 de 0,603 en escala logaritmica sobre test.

Igualmente, la cantidad de error, como he dicho antes, sugiere que el modelo se use mas como herramienta de apoyo.

Para mejoras futuras me centría en enriquecer la cantidad de features usables y mejorar sobretodo la calidad de los datos.