
import pandas as pd


def load_dataset(path):
    """
    Carga el conjunto de datos de clientes desde un archivo CSV.
    """
    return pd.read_csv(path)
