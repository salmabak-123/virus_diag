from core.dataset import Dataset, MinMaxScaler
from core.logistic_regression import LogisticRegression
from core.neural_network import NeuralNetwork
from core.random_forest import RandomForest
from core.optimizer import Adam, SGD
from pipeline.trainer import Trainer
from pipeline.evaluator import Evaluator
from pipeline.predictor import ClinicalPredictor


class VirusDiagnosisSystem:
    """Product : système complet, prêt à entraîner / évaluer / diagnostiquer."""

    def __init__(self, dataset, scaler, model, optimizer, split,
                 epochs, batch_size):
        self.dataset, self.scaler = dataset, scaler
        self.model, self.optimizer = model, optimizer
        self.X_tr, self.X_te, self.y_tr, self.y_te = split
        self.epochs, self.batch_size = epochs, batch_size
        self.predictor = None
        self.history = []

    def train(self):
        if hasattr(self.model, "fit"):               # RandomForest
            self.model.fit(self.X_tr, self.y_tr)
        else:                                        # LogReg, NeuralNetwork
            trainer = Trainer(self.optimizer, epochs=self.epochs,
                              batch_size=self.batch_size)
            trainer.train(self.model, self.X_tr, self.y_tr)
            self.history = trainer.history
        self.predictor = ClinicalPredictor(self.model, self.scaler,
                                           self.dataset.feature_names)
        return self

    def evaluate(self):
        return Evaluator().evaluate(self.model, self.X_te, self.y_te)

    def diagnose(self, patient):
        if self.predictor is None:
            raise RuntimeError("Appelle train() avant diagnose().")
        return self.predictor.diagnose(patient)


class VirusModelBuilder:
    """Builder : construit le système étape par étape."""

    MODELES = {
        "logistic_regression": lambda d: LogisticRegression(d),
        "neural_network": lambda d: NeuralNetwork(d, hidden=(16, 8)),
        "random_forest": lambda d: RandomForest(d),
    }
    OPTIMIZERS = {"adam": Adam, "sgd": SGD}

    def __init__(self):
        self.reset()

    def reset(self):
        self._dataset = self._scaler = self._model = self._optimizer = None
        self._split = None
        self._epochs, self._batch_size = 150, 32
        return self

    def load_dataset(self, csv_path):
        self._dataset = Dataset(csv_path).load()
        self._split = self._dataset.split()
        return self

    def with_default_preprocessing(self):
        self._need(self._split, "load_dataset()")
        X_tr, X_te, y_tr, y_te = self._split
        self._scaler = MinMaxScaler().fit(X_tr)          # fit sur le train seulement
        self._split = (self._scaler.transform(X_tr),
                       self._scaler.transform(X_te), y_tr, y_te)
        return self

    def choose_model(self, name):
        self._need(self._split, "load_dataset()")
        if name not in self.MODELES:
            raise ValueError(f"Modèle inconnu : {name} ({list(self.MODELES)})")
        self._model = self.MODELES[name](self._split[0].shape[1])
        return self

    def configure_optimizer(self, name, **kwargs):
        if name not in self.OPTIMIZERS:
            raise ValueError(f"Optimizer inconnu : {name} ({list(self.OPTIMIZERS)})")
        self._optimizer = self.OPTIMIZERS[name](**kwargs)
        return self

    def with_training_params(self, epochs=150, batch_size=32):
        self._epochs, self._batch_size = epochs, batch_size
        return self

    def build(self):
        self._need(self._dataset, "load_dataset()")
        self._need(self._scaler, "with_default_preprocessing()")
        self._need(self._model, "choose_model()")
        if not hasattr(self._model, "fit"):          # la forêt n'a pas besoin d'optimizer
            self._need(self._optimizer, "configure_optimizer()")
        system = VirusDiagnosisSystem(self._dataset, self._scaler, self._model,
                                      self._optimizer, self._split,
                                      self._epochs, self._batch_size)
        self.reset()                                 # builder réutilisable
        return system

    @staticmethod
    def _need(value, step):
        if value is None:
            raise RuntimeError(f"Étape manquante : appelle {step} d'abord.")