import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.base import clone

def posiciones_walk_forward(df, features, primer_año, ultimo_año, modelo=None):
    """Devuelve la posición diaria (1 dentro, 0 fuera) reentrenando cada año.
    'modelo' es un clasificador de scikit-learn (por defecto, regresión logística)."""
    X = df[features]
    y = df["target"]
    posiciones = []
    
    if modelo is None:
        modelo = LogisticRegression()

    for año in range(primer_año, ultimo_año + 1):
        X_tr = X.loc[:f"{año-1}-12-31"]
        y_tr = y.loc[:f"{año-1}-12-31"]
        X_te = X.loc[f"{año}-01-01":f"{año}-12-31"]
        
        model = clone(modelo)
        model.fit(X_tr, y_tr)

        umbral = np.median(model.predict_proba(X_tr)[:, 1])
        proba = model.predict_proba(X_te)[:, 1]

        pos = pd.Series((proba > umbral).astype(int), index=X_te.index)
        posiciones.append(pos)

    return pd.concat(posiciones)

def retorno_estrategia(df, posicion, coste_op=0.0):
    """Retorno diario de la estrategia: posición de hoy por retorno de mañana, menos costes."""
    retorno = (df["return_next"] * posicion)
    cambios = posicion.diff().abs().fillna(0)
    coste = cambios * coste_op
    retorno_neto = retorno - coste
    return retorno_neto.dropna()

def metricas(retorno):
    """Valor final de 1 €, volatilidad diaria y caída máxima de una serie de retornos."""
    curva = (1 + retorno).cumprod()
    max_drawdown = (curva / curva.cummax() - 1).min()
    return {
        "valor_final": curva.iloc[-1],
        "volatilidad": retorno.std(),
        "caida_maxima": max_drawdown,
    }

def referencia_desplazada(df, posicion, coste_op=0.0, n=1000, semilla=42):
    """Valores finales de n estrategias con la posición del modelo desplazada en el tiempo."""
    rng = np.random.default_rng(semilla)
    finales = []

    for _ in range(n):
        k = rng.integers(50, len(posicion) - 50)
        pos_roll = pd.Series(np.roll(posicion.values, k), index=posicion.index)

        r = retorno_estrategia(df, pos_roll, coste_op)
        finales.append(metricas(r)["valor_final"])

    return finales

def referencia_aleatoria(df, posicion, coste_op=0.0, n=1000, semilla=42):
    """Valores finales de n estrategias con posición aleatoria y la misma proporción de días dentro."""
    finales_azar = []
    rng = np.random.default_rng(semilla)
    proporcion = posicion.mean()

    for _ in range(n):
        pos_azar = (rng.random(len(posicion)) < proporcion).astype(int)
        pos_azar = pd.Series(pos_azar, index=posicion.index)
        
        r = retorno_estrategia(df, pos_azar, coste_op)
        finales_azar.append(metricas(r)["valor_final"])
    
    return finales_azar

def curvas_aleatorias(df, posicion, coste_op=0.0, n=1000, semilla=42):
    """Curvas de valor de n estrategias con posición aleatoria (misma proporción de días dentro)."""
    rng = np.random.default_rng(semilla)
    proporcion = posicion.mean()
    curvas = []

    for _ in range(n):
        pos_azar = (rng.random(len(posicion)) < proporcion).astype(int)
        pos_azar = pd.Series(pos_azar, index=posicion.index)

        r = retorno_estrategia(df, pos_azar, coste_op)
        curvas.append((1 + r).cumprod().values)

    return np.array(curvas)