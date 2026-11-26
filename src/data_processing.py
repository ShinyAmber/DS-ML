import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.preprocessing import MultiLabelBinarizer

def separa_columnas(df, nombre_a_separar ,nombre_columnas):
    datos_extraidos = df[nombre_a_separar].str.split(", ")

    mlb = MultiLabelBinarizer()
    separados = pd.DataFrame(
    mlb.fit_transform(datos_extraidos),
    columns=[f"{nombre_a_separar[:-1]}_{g}" for g in mlb.classes_],
    index=df.index
    )
    df_resultado = pd.concat([df, separados], axis=1)

    return df_resultado

def guardar_csv(df):
    df.to_csv("../data/processed/tmdb_limpio.csv", index=False)

def print_logs(df, columna_log: str):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    df[columna_log].hist(ax=ax1, bins=50)
    ax1.set_title(columna_log)
    np.log(df[columna_log]).hist(ax=ax2, bins=50)
    ax2.set_title(f"log({columna_log})")
    plt.show()

def print_scatter(df, columna1, columna2):
    sns.scatterplot(data=df, x=np.log(df[columna1]), y=np.log(df[columna2]), alpha=0.3)
    plt.xlabel(f"log({columna1})")
    plt.ylabel(f"log({columna2})")
    plt.title(f"{columna1} vs {columna2}")
    plt.show()

def print_boxplot_sobre(df, columna1:str, datos_escogidos, columna2:str, nombre_datos:str):
    sns.boxplot(data=df[df[columna1].isin(datos_escogidos)], x=columna1, y=np.log(df[columna2]))
    plt.xticks(rotation=30)
    plt.ylabel(f"log({columna2})")
    plt.title(f"{columna2} segun {nombre_datos}")
    plt.show()

def retira_columnas(df,nombres_columnas):
    df_acotoda = df[nombres_columnas].copy()
    return df_acotoda

def selector_estado(df, columna, estado):
    df_nueva = df[df[columna] == estado].copy()
    return df_nueva

def acotar_minimo(df, columna1:str, columna2:str, cantidad):
    df_nueva = df[(df[columna1] >= cantidad) & (df[columna2] >= cantidad)].copy()
    return df_nueva

def rango_fechas(df, columna:str, p_ano:int, u_ano:int):
    df[columna] = pd.to_datetime(df[columna], errors="coerce")

    condicion1 = df[columna].dt.year >= p_ano
    condicion2 = df[columna].dt.year <= u_ano

    return df.loc[condicion1 & condicion2, :]

