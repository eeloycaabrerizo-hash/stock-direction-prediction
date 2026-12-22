import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

def posiciones_walk_forward(df, features, primer_año, ultimo_año):
    """Devuelve la posición diaria (1 dentro, 0 fuera) reentrenando cada año."""
    X = df[features]
    y = df["target"]
    posiciones = []

    for año in range(primer_año, ultimo_año + 1):
        X_tr = X.loc[:f"{año-1}-12-31"]
        y_tr = y.loc[:f"{año-1}-12-31"]
        X_te = X.loc[f"{año}-01-01":f"{año}-12-31"]

        model = LogisticRegression()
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