"""fasopulse_training — données d'entraînement (T1) et entraînement (T2) FasoPulse.

T1 est **pur Python** : importer ce paquet n'importe jamais torch ni transformers.
L'entraînement (T2) vivra dans ``fasopulse_training.train``, chargé uniquement
par la commande ``train``/``curve`` quand l'extra ``[train]`` est installé.
"""
from .data import (
    LABELS,
    Example,
    ExampleSet,
    class_weights,
    describe,
    load_examples,
    split_train_val,
    subsample_articles,
)

__version__ = "0.1.0"

__all__ = [
    "LABELS",
    "Example",
    "ExampleSet",
    "class_weights",
    "describe",
    "load_examples",
    "split_train_val",
    "subsample_articles",
]
