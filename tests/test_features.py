import pandas as pd

from mlops_projet.data.load import load_bank_data
from mlops_projet.features.build import build_features, build_target

from mlops_projet.data.load import DATA_PATH

pytestmark = pytest.mark.skipif(not DATA_PATH.exists(), reason="pas de data/ sur GitHub")



def test_pas_de_fuite():
    features = build_features(load_bank_data())
    assert "duration" not in features.columns
    assert "y" not in features.columns


def test_nouvelles_features():
    features = build_features(load_bank_data())
    assert set(features["deja_contacte"]) == {0, 1}
    assert set(features["solde_negatif"]) == {0, 1}
    assert set(features["tranche_age"]) == {"18-29", "30-45", "46-60", "61+"}
    assert set(features["solde_eleve"]) == {0, 1}


def test_cible():
    cible = build_target(load_bank_data())
    assert round(cible.mean(), 3) == 0.117


def test_meme_calcul_entrainement_et_prediction():
    df = load_bank_data()
    # à l'entraînement : tout le fichier
    entrainement = build_features(df).iloc[[0]].reset_index(drop=True)
    # en production : UN nouveau client, sans duration ni y
    client = df.iloc[0].drop(["duration", "y"]).to_dict()
    prediction = build_features(pd.DataFrame([client]))
    pd.testing.assert_frame_equal(entrainement, prediction)


def test_solde_eleve():
    df = pd.DataFrame(
        {
            "age": [25, 40, 60],
            "balance": [500, 7500, -200],
            "pdays": [-1, 10, -1],
            "campaign": [1, 2, 1],
            "previous": [0, 1, 0],
        }
    )

    result = build_features(df)

    assert result["solde_eleve"].tolist() == [0, 1, 0]
