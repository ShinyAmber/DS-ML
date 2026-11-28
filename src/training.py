import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys
import joblib
from pathlib import Path

from sklearn.model_selection import cross_validate, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from lightgbm import LGBMRegressor
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyRegressor

# Importamos también data_processing (igual que en el notebook)
RUTA_PROYECTO = Path(__file__).resolve().parent.parent
sys.path.append(str(RUTA_PROYECTO))
from src.data_processing import *

# En el notebook las rutas son "../data/..." porque se ejecuta desde notebooks/. Aqui no.
RUTA_PROCESSED = RUTA_PROYECTO / "data" / "processed" / "tmdb_limpio.csv"
RUTA_TRAIN = RUTA_PROYECTO / "data" / "train" / "train.csv"
RUTA_TEST = RUTA_PROYECTO / "data" / "test" / "test.csv"
CARPETA_MODELOS = RUTA_PROYECTO / "models"

# Ojo: en TMDB hay recaudaciones "imposibles" (98, 200, 600 dolares...) que son
# datos mal rellenados, no peliculas reales. Meten muchisimo ruido en el log,
# asi que quitamos las que estan por debajo de este umbral (se puede cambiar).
UMBRAL_USD = 1000


def main():
    # Carga del data set
    df = pd.read_csv(RUTA_PROCESSED, low_memory=False)

    print(df.shape)
    print(df.dtypes)
    print(df.isna().sum())

    # Ya que nuestro target es revenue y estan los datos bastantes sesgaditos,
    # vamos a aplicarle un log al revenue.
    antes = len(df)
    df = df[df["revenue"] >= UMBRAL_USD].reset_index(drop=True)
    print(f"Peliculas eliminadas por revenue < {UMBRAL_USD}: {antes - len(df)}")

    assert (df["revenue"] > 0).all()   # para que el log nunca de -inf
    df["log_revenue"] = np.log(df["revenue"])

    # Ahora vamos a hacer el "feature engineering", que en nuestro caso
    # es algo parecido como con revenue, pero en este caso con budget.
    # Los presupuestos minusculos (< UMBRAL_USD) tambien son datos falsos: los tratamos como desconocidos.
    df["log_budget"] = np.where(df["budget"] >= UMBRAL_USD, np.log(df["budget"]), np.nan)

    # Marcamos cuando el dato no existe. Si no, al rellenar con la mediana el modelo
    # no sabe distinguir "presupuesto mediano" de "presupuesto desconocido".
    df["budget_missing"] = df["log_budget"].isna().astype(int)
    df["runtime_missing"] = df["runtime"].isna().astype(int)

    # Primero las features numericas
    columnas_numericas = ["log_budget", "runtime", "year"]

    # y ahora, las features categoricas
    columnas_categoricas = [columna for columna in df.columns if columna.startswith("genre_")]

    # Y los indicadores de dato desconocido (tambien son 0/1, igual que los generos)
    columnas_categoricas += ["budget_missing", "runtime_missing"]

    X = df[columnas_numericas + columnas_categoricas].copy()

    # Y el target
    y = df["log_revenue"].copy()

    print(X.head())

    # Primero vamos a volver a visualizar las cantidades de pelis para poder cortar.
    df["year"].value_counts().sort_index().plot(kind="bar", figsize=(12, 4))
    plt.title("Número de películas por año")
    plt.xlabel("Año")
    plt.ylabel("Número de películas")
    plt.show()

    # Ahora si, comenzamos con las máscaras para poder hacer la separación
    anios = np.sort(X["year"].unique())

    corte_anios = anios[int(len(anios) * 0.8)]  # El 0.8 para que se cumpla el 80% de los años

    mask_train = X["year"] <= corte_anios
    mask_test = X["year"] > corte_anios

    X_train = X.loc[mask_train].copy()
    X_test = X.loc[mask_test].copy()

    y_train = y.loc[mask_train].copy()
    y_test = y.loc[mask_test].copy()

    # Comprobamos que se han cogido bien los datos
    print("Año de corte:", corte_anios)
    print("Train:", X_train.shape)
    print("Test:", X_test.shape)
    print("Años train:", X_train["year"].min(), "-", X_train["year"].max())
    print("Años test:", X_test["year"].min(), "-", X_test["year"].max())

    # Guardamos los datasets de train y test (los que pide el enunciado) 
    df_train = X_train.copy()
    df_train["log_revenue"] = y_train
    RUTA_TRAIN.parent.mkdir(parents=True, exist_ok=True)
    df_train.to_csv(RUTA_TRAIN, index=False)

    df_test = X_test.copy()
    df_test["log_revenue"] = y_test
    RUTA_TEST.parent.mkdir(parents=True, exist_ok=True)
    df_test.to_csv(RUTA_TEST, index=False)

    print("Guardado:", RUTA_TRAIN)
    print("Guardado:", RUTA_TEST)

    # Baseline
    prediccion_media = np.full(len(y_test), y_train.mean())

    print("MAE (log):", round(mean_absolute_error(y_test, prediccion_media), 3))
    print("RMSE (log):", round(np.sqrt(mean_squared_error(y_test, prediccion_media)), 3))
    print("R2:", round(r2_score(y_test, prediccion_media), 3))

    # Pipeline
    def crear_pipeline(modelo):
        numericas = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

        preparacion = ColumnTransformer([
            ("numericas", numericas, columnas_numericas),
            ("categoricas", "passthrough", columnas_categoricas)
        ])

        return Pipeline([
            ("preparacion", preparacion),
            ("modelo", modelo)
        ])

    # Comparacion de modelos
    # No es que prediga muy bien que digamos, vamos a probar otros!
    # Vamos a ponerle entre 300 y 500 estimadores.
    # Metemos tambien el baseline (la media) para compararlo en las mismas condiciones.
    modelos = {
        "Baseline (media)": crear_pipeline(DummyRegressor(strategy="mean")),
        "Lineal": crear_pipeline(LinearRegression()),
        "Ridge": crear_pipeline(Ridge()),
        "Lasso": crear_pipeline(Lasso()),
        "Random Forest": crear_pipeline(RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=42)),
        "Gradient Boosting": crear_pipeline(GradientBoostingRegressor(n_estimators=300, random_state=42)),
        "LightGBM": crear_pipeline(LGBMRegressor(n_estimators=500, learning_rate=0.05, n_jobs=1, verbose=-1, random_state=42))
    }

    # Tremenda crossvalidation temporal
    def crear_crossvalidation_temporal(X_train, n_split=5):
        anios = np.sort(X_train["year"].unique())

        bloques = np.array_split(anios, n_split + 1)

        splits = []

        for i in range(1, len(bloques)):
            anios_train = np.concatenate(bloques[:i])
            anios_val = bloques[i]

            index_train = np.where(X_train["year"].isin(anios_train))[0]
            index_val = np.where(X_train["year"].isin(anios_val))[0]

            if len(index_train) > 0 and len(index_val) > 0:
                splits.append((index_train, index_val))

        return splits

    crossvalidation_temporal = crear_crossvalidation_temporal(X_train, n_split=5)
    print("Numero de folds:", len(crossvalidation_temporal))

    filas = []

    for nombre, pipeline in modelos.items():
        resultado = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=crossvalidation_temporal,
            scoring={
                "rmse": "neg_root_mean_squared_error",
                "mae": "neg_mean_absolute_error"
            },
            n_jobs=-1
        )

        filas.append({
            "Modelo": nombre,
            "RMSE medio": -resultado["test_rmse"].mean(),
            "RMSE std": resultado["test_rmse"].std(),
            "MAE medio": -resultado["test_mae"].mean(),
            "MAE std": resultado["test_mae"].std()
        })

    crossvalidation = (pd.DataFrame(filas).sort_values("RMSE medio").reset_index(drop=True))

    print(crossvalidation)

    # Vamos a ver quien gana (sin contar el baseline, que solo es para comparar)
    ranking = crossvalidation[crossvalidation["Modelo"] != "Baseline (media)"].reset_index(drop=True)

    mejor = ranking.iloc[0]["Modelo"]
    print("Modelo ganador en el cross validation:", mejor)

    # GridSearchCV 
    # Ahora toca ver los mejores hiperparametros, para ello vamos a usar el GridSearchCV
    # Primero vamos a definir el grid (el Lineal no tiene hiperparametros que ajustar)
    grids = {
        "Ridge": {"modelo__alpha": [0.1, 1, 10, 100, 1000]},
        "Lasso": {"modelo__alpha": [0.001, 0.01, 0.1, 1, 10]},
        "Random Forest": {"modelo__n_estimators": [300, 600], "modelo__max_depth": [None, 10, 20]},
        "Gradient Boosting": {"modelo__n_estimators": [200, 500], "modelo__learning_rate": [0.05, 0.1, 0.2]},
        "LightGBM": {"modelo__n_estimators": [300, 500, 1000], "modelo__learning_rate": [0.02, 0.05, 0.1]},
    }

    # Ajustamos los 2 mejores modelos que tengan grid (los de arriba estan muy cerca,
    # y asi no nos quedamos solo con el que ganó "por defecto")
    candidatos = [m for m in ranking["Modelo"] if m in grids][:2]

    busquedas = {}

    for nombre in candidatos:
        b = GridSearchCV(
            clone(modelos[nombre]),
            grids[nombre],
            cv=crossvalidation_temporal,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1
        )
        b.fit(X_train, y_train)
        busquedas[nombre] = b

        print(nombre)
        print("  Mejores hiperparametros:", b.best_params_)
        print("  RMSE del cross validation:", round(-b.best_score_, 3))

    # Nos quedamos con el de mejor RMSE (best_score_ es negativo, por eso max)
    mejor = max(busquedas, key=lambda n: busquedas[n].best_score_)
    busqueda = busquedas[mejor]
    mejor_modelo = busqueda.best_estimator_

    print("Modelo elegido:", mejor)

    # Guardamos los modelos entrenados (lo que pide el enunciado) 
    CARPETA_MODELOS.mkdir(parents=True, exist_ok=True)

    for n, (nombre, pipeline) in enumerate(modelos.items(), start=1):
        # Los que pasaron por gridsearch usamos su mejor estimador;
        # el resto los ajustamos con los parametros con los que se definieron.
        modelo_entrenado = (
            busquedas[nombre].best_estimator_ if nombre in busquedas
            else clone(pipeline).fit(X_train, y_train)
        )
        joblib.dump(modelo_entrenado, CARPETA_MODELOS / f"trained_model_{n}.pkl")
        print(f"Guardado: models/trained_model_{n}.pkl  ({nombre})")

    # ----- Modelo final -----
    # Listo, entrenado. Entrenamos el modelo final con todos los datos (train + test).
    X_todo = pd.concat([X_train, X_test])
    y_todo = pd.concat([y_train, y_test])

    pipeline_final = clone(mejor_modelo)
    pipeline_final.fit(X_todo, y_todo)

    joblib.dump(pipeline_final, CARPETA_MODELOS / "final_model.pkl")
    print("Guardado: models/final_model.pkl")


if __name__ == "__main__":
    main()
