"""Test unitaire simple de l'Atelier 3 : vérification de la préparation."""
import pandas as pd

from model_pipeline import SELECTED_FEATURES, prepare_data


def test_prepare_data(tmp_path):
    # Données fictives : ce test n'utilise aucune donnée réelle de patient.
    rows = []
    for i in range(40):
        row = {name: (i % 4) + 1 for name in SELECTED_FEATURES}
        for name in ["age", "gender", "race", "medical_specialty", "max_glu_serum",
                     "A1Cresult", "insulin", "metformin", "glipizide", "glyburide",
                     "change", "diabetesMed", "diag_1_group", "diag_2_group", "diag_3_group"]:
            row[name] = "categorie_A" if i % 2 else "categorie_B"
        row["readmitted"] = "<30" if i % 4 == 0 else "NO"
        rows.append(row)
    csv_file = tmp_path / "fictitious.csv"
    pd.DataFrame(rows).to_csv(csv_file, index=False)
    X_train, X_test, y_train, y_test, preprocessor = prepare_data(csv_file)
    assert X_train.shape[0] == 32
    assert X_test.shape[0] == 8
    assert len(y_train) == 32 and len(y_test) == 8
    assert X_train.shape[1] == X_test.shape[1]
    assert hasattr(preprocessor, "transform")
