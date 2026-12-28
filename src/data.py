import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

def descargar_datos(ticker, inicio, fin=None):
    """Descarga de Yahoo Finance los precios diarios de un activo, ajustados
    por dividendos y splits. La fecha fin no se incluye. Lanza un ValueError
    si no se descarga ningún dato."""

    df = yf.download(ticker, start=inicio, end=fin, multi_level_index=False, auto_adjust=True)
    if df.empty:
        raise ValueError(f"No se han descargado datos para {ticker}")
    return df


def cargar_datos(ticker, inicio, fin, carpeta=None):
    """Devuelve los precios diarios de un activo. La primera vez los descarga
    y los guarda en un CSV; las siguientes los lee de ese archivo, para que
    los resultados se puedan reproducir en este equipo. Para volver a
    descargarlos, basta con borrar el CSV."""

    if carpeta is None:
        carpeta = Path(__file__).resolve().parents[1] / "data"
    ruta = Path(carpeta) / f"{ticker}_{inicio}_{fin}.csv"
    if ruta.exists():
        return pd.read_csv(ruta, index_col=0, parse_dates=True)
    df = descargar_datos(ticker, inicio, fin)
    ruta.parent.mkdir(exist_ok=True)
    df.to_csv(ruta)
    return df