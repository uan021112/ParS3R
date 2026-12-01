"""Independent inference for the 16-D ParS3R Giant checkpoint."""

from .inference import ScenePrediction, predict_scene
from .model import load_model

__all__ = ["ScenePrediction", "load_model", "predict_scene"]
