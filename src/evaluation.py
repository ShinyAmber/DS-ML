import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score


def metricas(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    error = y_pred - y_true
    return {
        "MAE (log)": float(np.mean(np.abs(error))),
        "RMSE (log)": float(np.sqrt(np.mean(error**2))),
        "R2 (log)": float(r2_score(y_true, y_pred)),
    }


def metricas_usd(y_true_log, y_pred_log) -> dict:
    reales = np.exp(np.asarray(y_true_log, dtype=float))
    predichas = np.exp(np.asarray(y_pred_log, dtype=float))
    error = predichas - reales
    error_relativo = np.abs(error / reales)
    return {
        "MAE (USD)": float(np.mean(np.abs(error))),
        "RMSE (USD)": float(np.sqrt(np.mean(error**2))),
        "MAPE (USD)": float(np.median(error_relativo)) * 100,
        "Acierto ±50% (USD)": float((error_relativo <= 0.5).mean()) * 100,
    }


def tabla_metricas(y_test, predicciones: dict) -> pd.DataFrame:
    filas = []
    for nombre, y_pred in predicciones.items():
        m = metricas(y_test, y_pred)
        m_usd = metricas_usd(y_test, y_pred)
        filas.append(
            {
                "Modelo": nombre,
                "MAE (log)": m["MAE (log)"],
                "RMSE (log)": m["RMSE (log)"],
                "R2 (log)": m["R2 (log)"],
                "MAPE mediana (USD)": m_usd["MAPE (USD)"],
                "Acierto ±50% (USD)": m_usd["Acierto ±50% (USD)"],
            }
        )
    tabla = pd.DataFrame(filas)
    return tabla.sort_values("R2 (log)", ascending=False).reset_index(drop=True)


def grafico_pred_vs_real(y_true_log, y_pred_log, nombre: str = "Modelo"):
    reales = np.exp(np.asarray(y_true_log, dtype=float))
    predichas = np.exp(np.asarray(y_pred_log, dtype=float))

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(reales, predichas, alpha=0.3, s=8)
    limite = max(reales.max(), predichas.max())
    ax.plot([1, limite], [1, limite], "r--", label="y = x (predicción perfecta)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Recaudación real (USD)")
    ax.set_ylabel("Recaudación predicha (USD)")
    ax.set_title(f"{nombre}: predicho vs real")
    ax.legend()
    plt.tight_layout()
    plt.show()


def grafico_residuos(y_true_log, y_pred_log, nombre: str = "Modelo"):
    y_true = np.asarray(y_true_log, dtype=float)
    y_pred = np.asarray(y_pred_log, dtype=float)
    residuos = y_pred - y_true

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(y_pred, residuos, alpha=0.3, s=8)
    ax.axhline(0, color="red", linestyle="--")
    ax.set_xlabel("Predicción (log USD)")
    ax.set_ylabel("Residuo (log USD)")
    ax.set_title(f"{nombre}: residuos")
    plt.tight_layout()
    plt.show()


def importancia_features(pipeline, nombre: str = "Modelo", top: int = 15) -> pd.Series:
    modelo = pipeline.named_steps["modelo"]
    nombres = list(pipeline.feature_names_in_)

    if hasattr(modelo, "feature_importances_"):
        valores = np.abs(np.asarray(modelo.feature_importances_, dtype=float))
    else:
        valores = np.abs(np.asarray(modelo.coef_, dtype=float))

    importancias = (
        pd.Series(valores, index=nombres).sort_values(ascending=False).head(top)
    )

    fig, ax = plt.subplots(figsize=(8, max(4, top * 0.4)))
    importancias.plot.barh(ax=ax)
    ax.invert_yaxis()
    ax.set_xlabel("Importancia")
    ax.set_title(f"{nombre}: variables más importantes")
    plt.tight_layout()
    plt.show()
    return importancias
