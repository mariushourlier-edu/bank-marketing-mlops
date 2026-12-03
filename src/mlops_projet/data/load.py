from pathlib import Path 

import pandas as pd 

from mlops_projet.data.schema import validate_bank_data

# racine du dépôt : 3 dossiers au-dessus de ce fichier
DATA_PATH = Path(__file__).resolve().parents[3] / "data" / "bank-full.csv"

def load_bank_data(path=DATA_PATH, validate=True):
    """ charge le jeu Bank Marketing (séprateur;)."""
    df = pd.read_csv(path, sep=";", skipinitialspace=True)
    # permet de supprimer les espaces autour des noms de colonnes
    df.columns = df.columns.str.strip()
    # supprime les espaces au début et à la fin des valeurs textuelles
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip()
    if validate:
        df = validate_bank_data(df)
    return df
