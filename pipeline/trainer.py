"""Entraîne le modèle : boucle d'apprentissage par mini-batchs."""
import numpy as np


class Trainer:
    def __init__(self, optimizer, epochs=150, batch_size=32, seed=0, verbose=0):
        self.optimizer = optimizer
        self.epochs, self.batch_size = epochs, batch_size
        self.rng = np.random.default_rng(seed)
        self.verbose = verbose
        self.history = []

    def train(self, model, X, y):
        n = len(y)
        for epoch in range(1, self.epochs + 1):
            ordre = self.rng.permutation(n)
            for debut in range(0, n, self.batch_size):
                idx = ordre[debut:debut + self.batch_size]
                grads = model.compute_gradients(X[idx], y[idx])
                self.optimizer.step(model.params, grads)
            perte = model.loss(X, y)
            self.history.append(perte)
            if self.verbose and epoch % self.verbose == 0:
                print(f"  epoch {epoch:4d}  perte = {perte:.4f}")
        return model

class TrainingDirector:
    """Director : kay3ref l'recettes (l'ordre des étapes) w kay-st3ml l'Builder."""

    def __init__(self, builder):
        self.builder = builder

    def make_logistic(self, csv_path):
        return (self.builder.load_dataset(csv_path)
                .with_default_preprocessing()
                .choose_model("logistic_regression")
                .configure_optimizer("adam", lr=0.01)
                .with_training_params(epochs=150, batch_size=32)
                .build())

    def make_neural(self, csv_path):
        return (self.builder.load_dataset(csv_path)
                .with_default_preprocessing()
                .choose_model("neural_network")
                .configure_optimizer("adam", lr=0.01)
                .with_training_params(epochs=150, batch_size=32)
                .build())

    def make_forest(self, csv_path):
        return (self.builder.load_dataset(csv_path)
                .with_default_preprocessing()
                .choose_model("random_forest")
                .build())