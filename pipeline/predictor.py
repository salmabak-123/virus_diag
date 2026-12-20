"""ClinicalPredictor : utilise un modèle DÉJÀ ENTRAÎNÉ pour diagnostiquer."""
import numpy as np
from core.model import BaseModel


class ClinicalPredictor:
    def __init__(self, model: BaseModel, scaler, feature_names, seuil=0.5):
        self.model = model          # n'importe quel modèle ayant predict()
        self.scaler = scaler
        self.feature_names = feature_names
        self.seuil = seuil

    def _vecteur(self, patient_data):
        if isinstance(patient_data, dict):
            patient_data = [patient_data[f] for f in self.feature_names]
        return self.scaler.transform(np.asarray(patient_data, dtype=float))

    def predict_proba(self, patient_data):
        return self.model.predict(self._vecteur(patient_data))

    def diagnose(self, patient_data):
        """'Infecté' si prédiction >= 0.5, 'Sain' sinon."""
        return "Infecté" if self.predict_proba(patient_data) >= self.seuil else "Sain"
