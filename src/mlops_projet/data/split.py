import os
import pandas as pd  # pour annoter les types renvoyées
from sklearn.model_selection import train_test_split  # coupe X et y au hasard, en deux

from mlops_projet.data.load import (
    DATA_PATH,
    load_bank_data,  # séance 2 : la fonction qui lit bank-full.csv
)
from mlops_projet.features.build import (  # séance 2 : les features (X) et cible (y)
    build_features,
    build_target,
)

SEED = 42  # graine : le même découpage à chaque lancement
TEST_SIZE = 0.2  # 20 % du fichier pour le test
VAL_SIZE = 0.25  # 25 % du reste (80 %) = 20 % du fichier pour la validation


def charger_et_decouper() -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series
]:
    """60 % train (apprendre), 20 % validation (choisir), 20 % test (annoncer)."""
    df = load_bank_data(DATA_PATH, validate=True)  # charge les 45 211 clients
    X = build_features(df)  # les 19 colonnes d'entrée
    y = build_target(df)  # la cible : 1 si le client a souscrit, 0 sinon
    # 1er découpage : tout le fichier → 80 % (temp) + 20 % (test)
    # stratify = la cible du jeu découpé : même part de « oui » dans chaque morceau
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )
    # 2e découpage : temp (80 %) → train (60 % du fichier) + validation (20 %)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=VAL_SIZE, random_state=SEED, stratify=y_temp
    )
    return X_train, X_val, X_test, y_train, y_val, y_test  # dans cet ordre


def main():
    print(len(charger_et_decouper()[0]))
    print(len(charger_et_decouper()[1]))
    print(len(charger_et_decouper()[2]))
    print(charger_et_decouper()[3].mean())
    print(charger_et_decouper()[4].mean())
    print(charger_et_decouper()[5].mean())


if __name__ == "__main__":
    main()
