"""
PhaGenius: AI-Designed Phage Cocktails for Drug-Resistant Infections.

This package provides tools for:
- Downloading and processing phage and bacterial genomic data
- Extracting features for machine learning
- Predicting phage-bacteria interactions
- Optimizing phage cocktail compositions
"""

from . import config
from . import utils
from . import phage_features
from . import bacteria_features
from . import interactions
from . import feature_engineering
from . import data_acquisition
from . import inphared_parser
from . import interaction_manager
from . import pipeline
from . import quality_control
from . import models
from . import training
from . import prediction
from . import cocktail_optimization
from . import visualization
from . import cli

__version__ = "0.1.0"

__all__ = [
    "config",
    "utils",
    "phage_features",
    "bacteria_features",
    "interactions",
    "feature_engineering",
    "data_acquisition",
    "inphared_parser",
    "interaction_manager",
    "pipeline",
    "quality_control",
    "models",
    "training",
    "prediction",
    "cocktail_optimization",
    "visualization",
    "cli",
]
