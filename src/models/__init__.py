from .xgboost_model import XGBoostModel
from .lightgbm_model import LightGBMModel
from .lstm_model import LSTMModel

MODEL_REGISTRY = {
    "xgboost":  XGBoostModel,
    "lightgbm": LightGBMModel,
    "lstm":     LSTMModel,
}

def get_model(name: str, **kwargs):
    """Instantiate a model by name from the registry."""
    name = name.lower()
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Available: {list(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](**kwargs)
