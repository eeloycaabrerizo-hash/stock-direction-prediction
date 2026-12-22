import pandas as pd

FEATURES = ["ret_lag1", "ret_5d", "vol_10d"]

def crear_variables(df):
    """Añade el retorno diario, el objetivo (sube mañana) y las características."""
    df = df.copy()

    df["return"] = df["Close"].pct_change()
    df["return_next"] = df["return"].shift(-1)
    df["target"] = (df["return"].shift(-1) > 0).astype(int)
    df["ret_lag1"] = df["return"].shift(1)
    df["ret_5d"] = df["Close"].pct_change(5)
    df["vol_10d"] = df["return"].rolling(10).std()
    df = df.iloc[:-1].dropna()

    return df