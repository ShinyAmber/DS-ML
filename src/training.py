import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from lightgbm import LGBMRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor


SEED = 42


TARGET = "log_revenue"


CARPETA_DATA = Path("../data")
CARPETA_MODELOS = Path("../models")


def preparar_datos(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop(columns=["id", "title", "status"]).copy()

    df["log_revenue"] = np.log(df["revenue"])
    df["log_budget"] = np.log(df["budget"])

    df["log_vote_count"] = np.log(df["vote_count"] + 1)

    return df.drop(columns=["revenue"])


def dividir_datos(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = SEED,
    guardar: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    df_train = pd.concat([X_train, y_train], axis=1)
    df_test = pd.concat([X_test, y_test], axis=1)

    if guardar:
        (CARPETA_DATA / "train").mkdir(parents=True, exist_ok=True)
        (CARPETA_DATA / "test").mkdir(parents=True, exist_ok=True)
        df_train.to_csv(CARPETA_DATA / "train" / "train.csv", index=False)
        df_test.to_csv(CARPETA_DATA / "test" / "test.csv", index=False)

    return df_train, df_test


def construir_pipeline(modelo) -> Pipeline:
    return Pipeline(
        [
            ("imputador", SimpleImputer(strategy="median")),
            ("escalador", StandardScaler()),
            ("modelo", modelo),
        ]
    )


def modelos_base() -> dict[str, Pipeline]:
    estimadores = {
        "Regresión lineal": LinearRegression(),
        "Ridge": Ridge(),
        "Lasso": Lasso(max_iter=10_000),
        "Árbol de decisión": DecisionTreeRegressor(random_state=SEED),
        "Bosque aleatorio": RandomForestRegressor(random_state=SEED, n_jobs=-1),
        "Boosting gradual": GradientBoostingRegressor(random_state=SEED),
        "LightGBM": LGBMRegressor(random_state=SEED, n_jobs=-1, verbose=-1),
    }
    return {nombre: construir_pipeline(est) for nombre, est in estimadores.items()}


def entrenar(pipeline: Pipeline, X, y) -> Pipeline:
    pipeline.fit(X, y)
    return pipeline


def buscar_hiperparametros(
    pipeline: Pipeline,
    hiperparametros: dict,
    X,
    y,
    cv: int = 5,
) -> GridSearchCV:
    buscador = GridSearchCV(
        estimator=pipeline,
        param_grid=hiperparametros,
        scoring="r2",
        cv=cv,
        n_jobs=-1,
    )
    buscador.fit(X, y)
    return buscador


def guardar_modelo(modelo, nombre: str, carpeta: Path = CARPETA_MODELOS) -> Path:
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta = carpeta / f"{nombre}.pkl"
    with open(ruta, "wb") as archivo:
        pickle.dump(modelo, archivo)
    print(f"Modelo guardado en: {ruta}")
    return ruta


def cargar_modelo(nombre: str, carpeta: Path = CARPETA_MODELOS):
    with open(carpeta / f"{nombre}.pkl", "rb") as archivo:
        return pickle.load(archivo)
