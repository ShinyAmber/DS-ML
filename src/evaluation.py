import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from pathlib import Path

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, median_absolute_error
from sklearn.inspection import permutation_importance

RUTA_PROYECTO = Path(__file__).resolve().parent.parent
RUTA_TRAIN = RUTA_PROYECTO / "data" / "train" / "train.csv"
RUTA_TEST = RUTA_PROYECTO / "data" / "test" / "test.csv"
RUTA_MODELO_FINAL = RUTA_PROYECTO / "models" / "final_model.pkl"


def main():
    # En el notebook todo esto ya estaba en memoria; aquí lo cargamos de donde
    # lo dejó guardado training.py.
    mejor_modelo = joblib.load(RUTA_MODELO_FINAL)

    df_test = pd.read_csv(RUTA_TEST, low_memory=False)
    df_train = pd.read_csv(RUTA_TRAIN, low_memory=False)

    # El target lo guardamos dentro del csv; lo separamos para dejar X e y
    y_test = df_test["log_revenue"]
    X_test = df_test.drop(columns=["log_revenue"])

    # Solo necesitamos la media del train para comparar con el baseline
    y_train = df_train["log_revenue"]

    #   Métricas en test (en escala log, que es donde entrena el modelo)  
    prediccion_test = mejor_modelo.predict(X_test)

    mae_log = mean_absolute_error(y_test, prediccion_test)
    rmse_log = np.sqrt(mean_squared_error(y_test, prediccion_test))

    print("MAE (log):", round(mae_log, 3))
    print("RMSE (log):", round(rmse_log, 3))
    print("R2:", round(r2_score(y_test, prediccion_test), 3))

    # Y el baseline en test, para ver cuanto mejora el modelo
    prediccion_media = np.full(len(y_test), y_train.mean())
    rmse_base = np.sqrt(mean_squared_error(y_test, prediccion_media))
    print("RMSE (log) del baseline:", round(rmse_base, 3))

    #   Volvemos a la escala original  
    # (solo de referencia: exp() de una prediccion en log
    # se parece mas a una mediana que a una media, y el RMSE en dolares lo dominan los taquillazos)
    revenue_real = np.exp(y_test)
    revenue_predicho = np.exp(prediccion_test)

    print("MAE en USD:",
          round(mean_absolute_error(
              revenue_real, revenue_predicho
          ), 2))

    print("Error mediano en USD:",
          round(median_absolute_error(
              revenue_real, revenue_predicho
          ), 2))

    print("RMSE en USD:",
          round(np.sqrt(mean_squared_error(
              revenue_real, revenue_predicho
          )), 2))

    #   Real vs predicho  
    # Comparemos entre valores reales y los predichos (en escala log, que es donde entrena el modelo)
    plt.figure(figsize=(8, 6))

    plt.scatter(y_test, prediccion_test, alpha=0.3)

    limites = [min(y_test.min(), prediccion_test.min()),
               max(y_test.max(), prediccion_test.max())]
    plt.plot(limites, limites, linestyle="--", color="red", label="Prediccion perfecta")

    plt.xlabel("log(Recaudación) real")
    plt.ylabel("log(Recaudación) predicha")
    plt.title("Recaudación real vs predicha")
    plt.legend()
    plt.tight_layout()
    plt.show()

    # ¿Que tal pelicula por año?
    # Ahora vamos a comprobar si el modelo funciona para peliculas de años siguientes
    resumen = pd.DataFrame({
        "year": X_test["year"].values,
        "real": y_test.values,
        "prediccion": prediccion_test
    })

    resumen_anual = resumen.groupby("year").apply(
        lambda g: pd.Series({
            "num_peliculas": len(g),
            "R2": r2_score(g["real"], g["prediccion"])
        }), include_groups=False
    )

    print(resumen_anual)

    #   ¿Qué variables usa el modelo?  
    # Importancia por permutacion: cuanto empeora el error si desordenamos una columna
    importancia = permutation_importance(
        mejor_modelo, X_test, y_test,
        scoring="neg_root_mean_squared_error",
        n_repeats=5, random_state=42, n_jobs=1
    )

    imp = (pd.Series(importancia.importances_mean, index=X_test.columns)
             .sort_values(ascending=False)
             .head(10))

    imp.sort_values().plot(kind="barh", figsize=(8, 4))
    plt.title("Top 10 variables mas importantes")
    plt.xlabel("Aumento del RMSE (log) al desordenar la variable")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
