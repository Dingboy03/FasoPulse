"""fasopulse_inference — prédicteur et API d'inférence de FasoPulse.

Exports « purs » (aucun HTTP, aucune dépendance au-delà de
``fasopulse-common``) : ``Prediction``, ``Predictor``, ``FakePredictor``,
``HFPredictor``, ``load_predictor``, ``read_run_json``, ``analyze``,
``EmptyAnalysisError``. L'API HTTP (``api.py``, qui exige fastapi) se charge
explicitement : ``from fasopulse_inference.api import create_app``.
"""
from .predictor import (
    LABELS,
    RUN_JSON,
    FakePredictor,
    HFPredictor,
    Prediction,
    Predictor,
    load_predictor,
    read_run_json,
)
from .service import EmptyAnalysisError, analyze

__version__ = "0.1.0"

__all__ = [
    "LABELS",
    "RUN_JSON",
    "EmptyAnalysisError",
    "FakePredictor",
    "HFPredictor",
    "Prediction",
    "Predictor",
    "analyze",
    "load_predictor",
    "read_run_json",
]
