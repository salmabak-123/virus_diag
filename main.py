from pathlib import Path

from pipeline.builder import VirusModelBuilder
from pipeline.trainer import TrainingDirector
from pipeline.evaluator import Evaluator

CSV = Path(__file__).parent / "data" / "patient_data.csv"

PATIENT_MALADE = {"age": 58, "temperature": 39.1, "frequence_cardiaque": 102,
                  "saturation_o2": 91.5, "globules_blancs": 13.2, "crp": 62.0,
                  "toux": 1, "perte_odorat": 1, "maux_de_tete": 1}
PATIENT_SAIN = {"age": 29, "temperature": 36.8, "frequence_cardiaque": 72,
                "saturation_o2": 98.0, "globules_blancs": 6.5, "crp": 3.0,
                "toux": 0, "perte_odorat": 0, "maux_de_tete": 0}


def main():
    director = TrainingDirector(VirusModelBuilder())
    recettes = {"Régression logistique": director.make_logistic,
                "Réseau de neurones": director.make_neural,
                "Random Forest": director.make_forest}

    systemes = {}
    for nom, make in recettes.items():
        systemes[nom] = make(CSV).train()
        print(Evaluator.report(nom, systemes[nom].evaluate()))

    print("\n--- Diagnostics ---")
    for etiquette, patient in (("Patient malade", PATIENT_MALADE),
                               ("Patient sain", PATIENT_SAIN)):
        for nom, s in systemes.items():
            print(f"{etiquette:15s} | {nom:22s} -> {s.diagnose(patient)}")


if __name__ == "__main__":
    main()