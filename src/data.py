import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt

def descargar_datos(ticker, inicio, fin=None):
    """Descarga precios diarios de un activo desde Yahoo Finance. Añadimos una fecha 
    fin para que los resultados sean reproducibles."""

    df = yf.download(ticker, start=inicio, multi_level_index=False, end=fin, auto_adjust=True)
    if df.empty:
        raise ValueError(f"No se han descargado datos para {ticker}")
    return df