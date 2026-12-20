# virus_diag

Diagnostic **Infecté / Sain** à partir de données patients, en architecture POO
(NumPy uniquement, sans scikit-learn).

## Installation et exécution

```bash
pip install numpy
python main.py
```

`main.py` entraîne et évalue trois modèles (régression logistique, réseau de
neurones, Random Forest), puis diagnostique deux patients exemples.

## Architecture

```
virus_diag/
├── data/
│   └── patient_data.csv
├── core/
│   ├── dataset.py              # chargement CSV, split, MinMaxScaler
│   ├── model.py                # classe abstraite BaseModel
│   ├── logistic_regression.py
│   ├── neural_network.py
│   ├── random_forest.py
│   └── optimizer.py            # SGD, Adam
├── pipeline/
│   ├── builder.py              # VirusModelBuilder + VirusDiagnosisSystem
│   ├── trainer.py              # Trainer + TrainingDirector
│   ├── evaluator.py
│   └── predictor.py            # ClinicalPredictor
├── utils/
│   └── metrics.py
└── main.py
```

## Design pattern : Builder

La construction du pipeline IA est confiée à un **Builder** :

| Rôle | Classe |
|---|---|
| Builder | `VirusModelBuilder` |
| Produit | `VirusDiagnosisSystem` |
| Director | `TrainingDirector` (dans `trainer.py`) |

```python
system = (
    VirusModelBuilder()
        .load_dataset("data/patient_data.csv")
        .with_default_preprocessing()
        .choose_model("logistic_regression")   # ou neural_network, random_forest
        .configure_optimizer("adam")
        .build()
)
system.train()
print(system.evaluate())
print(system.diagnose(patient))
```

Avantages : faible couplage entre les étapes, étapes testables séparément,
code lisible, ajout facile d'un nouveau modèle ou optimiseur.

## Résultats (jeu de test)

| Modèle | Accuracy | F1 |
|---|---|---|
| Régression logistique | 0.932 | 0.929 |
| Réseau de neurones | 0.881 | 0.868 |
| Random Forest | 0.915 | 0.909 |