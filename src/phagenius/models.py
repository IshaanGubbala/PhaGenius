"""
Model architecture module for PhaGenius.

This module provides ML models for predicting phage-bacteria interactions:

1. XGBoost Classifier (primary model)
   - Gradient boosted trees optimized for tabular data
   - Handles class imbalance with scale_pos_weight
   - Built-in feature importance

2. Random Forest Classifier (baseline)
   - Ensemble of decision trees
   - Good for comparison and interpretability

3. Neural Network (optional)
   - Multi-layer perceptron for complex patterns
   - Requires more data to perform well

4. Ensemble Methods
   - Voting classifier combining multiple models
   - Stacking for improved predictions

The models are designed for binary classification:
- Positive (1): Phage infects/lyses the bacteria
- Negative (0): No infection/lysis observed
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    VotingClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.base import BaseEstimator, ClassifierMixin

# XGBoost import with fallback
try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    xgb = None

logger = logging.getLogger(__name__)


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class ModelConfig:
    """Configuration for model training."""

    # Model selection
    model_type: Literal["xgboost", "random_forest", "gradient_boosting", "mlp", "ensemble"] = "xgboost"

    # Class imbalance handling
    handle_imbalance: bool = True
    class_weight: Literal["balanced", "balanced_subsample", None] = "balanced"

    # XGBoost parameters
    xgb_n_estimators: int = 200
    xgb_max_depth: int = 6
    xgb_learning_rate: float = 0.1
    xgb_subsample: float = 0.8
    xgb_colsample_bytree: float = 0.8
    xgb_min_child_weight: int = 1
    xgb_gamma: float = 0.0
    xgb_reg_alpha: float = 0.0
    xgb_reg_lambda: float = 1.0

    # Random Forest parameters
    rf_n_estimators: int = 200
    rf_max_depth: int | None = 10
    rf_min_samples_split: int = 5
    rf_min_samples_leaf: int = 2
    rf_max_features: Literal["sqrt", "log2"] | float = "sqrt"

    # MLP parameters
    mlp_hidden_layers: tuple = (128, 64, 32)
    mlp_activation: str = "relu"
    mlp_learning_rate_init: float = 0.001
    mlp_max_iter: int = 500
    mlp_early_stopping: bool = True

    # Ensemble parameters
    ensemble_models: list[str] = field(default_factory=lambda: ["xgboost", "random_forest"])
    ensemble_voting: Literal["soft", "hard"] = "soft"
    use_stacking: bool = False

    # General
    random_state: int = 42
    n_jobs: int = -1


# =============================================================================
# XGBoost Model
# =============================================================================

def create_xgboost_model(
    config: ModelConfig | None = None,
    scale_pos_weight: float | None = None,
) -> "xgb.XGBClassifier":
    """
    Create XGBoost classifier for phage-bacteria interaction prediction.

    Args:
        config: Model configuration
        scale_pos_weight: Weight for positive class (for imbalanced data)

    Returns:
        Configured XGBClassifier
    """
    if not HAS_XGBOOST:
        raise ImportError("XGBoost not installed. Run: pip install xgboost")

    config = config or ModelConfig()

    params = {
        "n_estimators": config.xgb_n_estimators,
        "max_depth": config.xgb_max_depth,
        "learning_rate": config.xgb_learning_rate,
        "subsample": config.xgb_subsample,
        "colsample_bytree": config.xgb_colsample_bytree,
        "min_child_weight": config.xgb_min_child_weight,
        "gamma": config.xgb_gamma,
        "reg_alpha": config.xgb_reg_alpha,
        "reg_lambda": config.xgb_reg_lambda,
        "random_state": config.random_state,
        "n_jobs": config.n_jobs,
        "eval_metric": "logloss",
    }

    if scale_pos_weight is not None:
        params["scale_pos_weight"] = scale_pos_weight

    return xgb.XGBClassifier(**params)


# =============================================================================
# Random Forest Model
# =============================================================================

def create_random_forest_model(
    config: ModelConfig | None = None,
) -> RandomForestClassifier:
    """
    Create Random Forest classifier.

    Args:
        config: Model configuration

    Returns:
        Configured RandomForestClassifier
    """
    config = config or ModelConfig()

    return RandomForestClassifier(
        n_estimators=config.rf_n_estimators,
        max_depth=config.rf_max_depth,
        min_samples_split=config.rf_min_samples_split,
        min_samples_leaf=config.rf_min_samples_leaf,
        max_features=config.rf_max_features,
        class_weight=config.class_weight if config.handle_imbalance else None,
        random_state=config.random_state,
        n_jobs=config.n_jobs,
    )


# =============================================================================
# Gradient Boosting Model
# =============================================================================

def create_gradient_boosting_model(
    config: ModelConfig | None = None,
) -> GradientBoostingClassifier:
    """
    Create sklearn Gradient Boosting classifier (fallback if no XGBoost).

    Args:
        config: Model configuration

    Returns:
        Configured GradientBoostingClassifier
    """
    config = config or ModelConfig()

    return GradientBoostingClassifier(
        n_estimators=config.xgb_n_estimators,
        max_depth=config.xgb_max_depth,
        learning_rate=config.xgb_learning_rate,
        subsample=config.xgb_subsample,
        min_samples_split=config.rf_min_samples_split,
        min_samples_leaf=config.rf_min_samples_leaf,
        random_state=config.random_state,
    )


# =============================================================================
# Neural Network Model
# =============================================================================

def create_mlp_model(
    config: ModelConfig | None = None,
) -> MLPClassifier:
    """
    Create Multi-Layer Perceptron classifier.

    Args:
        config: Model configuration

    Returns:
        Configured MLPClassifier
    """
    config = config or ModelConfig()

    return MLPClassifier(
        hidden_layer_sizes=config.mlp_hidden_layers,
        activation=config.mlp_activation,
        learning_rate_init=config.mlp_learning_rate_init,
        max_iter=config.mlp_max_iter,
        early_stopping=config.mlp_early_stopping,
        validation_fraction=0.1,
        random_state=config.random_state,
    )


# =============================================================================
# Ensemble Models
# =============================================================================

def create_voting_ensemble(
    config: ModelConfig | None = None,
    scale_pos_weight: float | None = None,
) -> VotingClassifier:
    """
    Create voting ensemble combining multiple models.

    Args:
        config: Model configuration
        scale_pos_weight: Weight for positive class

    Returns:
        VotingClassifier
    """
    config = config or ModelConfig()

    estimators = []

    for model_name in config.ensemble_models:
        if model_name == "xgboost" and HAS_XGBOOST:
            estimators.append(("xgb", create_xgboost_model(config, scale_pos_weight)))
        elif model_name == "random_forest":
            estimators.append(("rf", create_random_forest_model(config)))
        elif model_name == "gradient_boosting":
            estimators.append(("gb", create_gradient_boosting_model(config)))
        elif model_name == "mlp":
            estimators.append(("mlp", create_mlp_model(config)))

    if not estimators:
        raise ValueError("No valid models specified for ensemble")

    return VotingClassifier(
        estimators=estimators,
        voting=config.ensemble_voting,
        n_jobs=config.n_jobs,
    )


def create_stacking_ensemble(
    config: ModelConfig | None = None,
    scale_pos_weight: float | None = None,
) -> StackingClassifier:
    """
    Create stacking ensemble with logistic regression meta-learner.

    Args:
        config: Model configuration
        scale_pos_weight: Weight for positive class

    Returns:
        StackingClassifier
    """
    config = config or ModelConfig()

    estimators = []

    for model_name in config.ensemble_models:
        if model_name == "xgboost" and HAS_XGBOOST:
            estimators.append(("xgb", create_xgboost_model(config, scale_pos_weight)))
        elif model_name == "random_forest":
            estimators.append(("rf", create_random_forest_model(config)))
        elif model_name == "gradient_boosting":
            estimators.append(("gb", create_gradient_boosting_model(config)))

    if not estimators:
        raise ValueError("No valid models specified for stacking")

    # Logistic regression as meta-learner
    meta_learner = LogisticRegression(
        class_weight="balanced" if config.handle_imbalance else None,
        random_state=config.random_state,
        max_iter=1000,
    )

    return StackingClassifier(
        estimators=estimators,
        final_estimator=meta_learner,
        cv=5,
        n_jobs=config.n_jobs,
    )


# =============================================================================
# Model Factory
# =============================================================================

def create_model(
    config: ModelConfig | None = None,
    y_train: np.ndarray | None = None,
) -> BaseEstimator:
    """
    Create model based on configuration.

    Args:
        config: Model configuration
        y_train: Training labels (for computing class weights)

    Returns:
        Configured sklearn-compatible classifier
    """
    config = config or ModelConfig()

    # Compute scale_pos_weight for XGBoost if handling imbalance
    scale_pos_weight = None
    if config.handle_imbalance and y_train is not None:
        n_neg = np.sum(y_train == 0)
        n_pos = np.sum(y_train == 1)
        if n_pos > 0:
            scale_pos_weight = n_neg / n_pos
            logger.info(f"Class imbalance ratio: {scale_pos_weight:.2f}:1 (neg:pos)")

    if config.model_type == "xgboost":
        if not HAS_XGBOOST:
            logger.warning("XGBoost not available, falling back to GradientBoosting")
            return create_gradient_boosting_model(config)
        return create_xgboost_model(config, scale_pos_weight)

    elif config.model_type == "random_forest":
        return create_random_forest_model(config)

    elif config.model_type == "gradient_boosting":
        return create_gradient_boosting_model(config)

    elif config.model_type == "mlp":
        return create_mlp_model(config)

    elif config.model_type == "ensemble":
        if config.use_stacking:
            return create_stacking_ensemble(config, scale_pos_weight)
        return create_voting_ensemble(config, scale_pos_weight)

    else:
        raise ValueError(f"Unknown model type: {config.model_type}")


# =============================================================================
# Phage-Bacteria Interaction Predictor
# =============================================================================

class InteractionPredictor:
    """
    High-level interface for phage-bacteria interaction prediction.

    This class wraps the underlying ML model and provides methods for:
    - Training on interaction data
    - Predicting new interactions
    - Getting feature importance
    - Saving/loading models
    """

    def __init__(
        self,
        config: ModelConfig | None = None,
        model: BaseEstimator | None = None,
    ):
        """
        Initialize the predictor.

        Args:
            config: Model configuration
            model: Pre-trained model (optional)
        """
        self.config = config or ModelConfig()
        self.model = model
        self.calibrator: BaseEstimator | None = None
        self.feature_names: list[str] = []
        self.is_fitted = False
        self._training_stats: dict = {}

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: list[str] | None = None,
        eval_set: tuple | None = None,
    ) -> "InteractionPredictor":
        """
        Train the model on interaction data.

        Args:
            X: Feature matrix (n_samples, n_features)
            y: Binary labels (0 = no infection, 1 = infection)
            feature_names: Names of features (for importance analysis)
            eval_set: Optional (X_val, y_val) for early stopping

        Returns:
            Self (for method chaining)
        """
        if feature_names:
            self.feature_names = feature_names

        # Create model if not provided
        if self.model is None:
            self.model = create_model(self.config, y)

        logger.info(f"Training {self.config.model_type} model on {len(y)} samples")

        # Train with early stopping if XGBoost and eval_set provided
        if eval_set is not None and HAS_XGBOOST and isinstance(self.model, xgb.XGBClassifier):
            self.model.fit(
                X, y,
                eval_set=[eval_set],
                verbose=False,
            )
        else:
            self.model.fit(X, y)

        self.is_fitted = True

        # Store training statistics
        self._training_stats = {
            "n_samples": len(y),
            "n_features": X.shape[1],
            "n_positive": int(np.sum(y)),
            "n_negative": int(np.sum(y == 0)),
            "model_type": self.config.model_type,
        }

        logger.info("Model training complete")

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict infection outcomes.

        Args:
            X: Feature matrix

        Returns:
            Binary predictions (0 or 1)
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray, use_calibration: bool = True) -> np.ndarray:
        """
        Predict infection probabilities.

        Args:
            X: Feature matrix

        Returns:
            Probability array (n_samples, 2) for [P(no infection), P(infection)]
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        if use_calibration and self.calibrator is not None:
            return self.calibrator.predict_proba(X)
        return self.model.predict_proba(X)

    def get_feature_importance(self) -> pd.DataFrame:
        """
        Get feature importance scores.

        Returns:
            DataFrame with feature names and importance scores
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        importance = None

        # XGBoost
        if HAS_XGBOOST and isinstance(self.model, xgb.XGBClassifier):
            importance = self.model.feature_importances_

        # Random Forest / Gradient Boosting
        elif hasattr(self.model, "feature_importances_"):
            importance = self.model.feature_importances_

        # Voting Classifier - average importance from base models
        elif isinstance(self.model, VotingClassifier):
            importances = []
            for name, estimator in self.model.named_estimators_.items():
                if hasattr(estimator, "feature_importances_"):
                    importances.append(estimator.feature_importances_)
            if importances:
                importance = np.mean(importances, axis=0)

        if importance is None:
            logger.warning("Model does not support feature importance")
            return pd.DataFrame()

        # Create DataFrame
        feature_names = self.feature_names or [f"feature_{i}" for i in range(len(importance))]

        return pd.DataFrame({
            "feature": feature_names,
            "importance": importance,
        }).sort_values("importance", ascending=False).reset_index(drop=True)

    def get_feature_importances(self) -> pd.DataFrame:
        """Backward-compatible alias for get_feature_importance."""
        return self.get_feature_importance()

    def get_top_features(self, n: int = 20) -> list[str]:
        """Get names of top N most important features."""
        importance_df = self.get_feature_importance()
        if importance_df.empty:
            return []
        return importance_df.head(n)["feature"].tolist()

    def save(self, filepath: Path | str) -> None:
        """
        Save model to file.

        Args:
            filepath: Output path (.joblib)
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        save_data = {
            "model": self.model,
            "config": self.config,
            "feature_names": self.feature_names,
            "is_fitted": self.is_fitted,
            "training_stats": self._training_stats,
            "calibrator": self.calibrator,
        }

        joblib.dump(save_data, filepath)
        logger.info(f"Model saved to {filepath}")

    @classmethod
    def load(cls, filepath: Path | str) -> "InteractionPredictor":
        """
        Load model from file.

        Args:
            filepath: Path to saved model

        Returns:
            Loaded InteractionPredictor
        """
        filepath = Path(filepath)

        if not filepath.exists():
            raise FileNotFoundError(f"Model file not found: {filepath}")

        save_data = joblib.load(filepath)

        predictor = cls(
            config=save_data["config"],
            model=save_data["model"],
        )
        predictor.feature_names = save_data["feature_names"]
        predictor.is_fitted = save_data["is_fitted"]
        predictor._training_stats = save_data.get("training_stats", {})
        predictor.calibrator = save_data.get("calibrator")

        logger.info(f"Model loaded from {filepath}")

        return predictor

    def get_model_info(self) -> dict:
        """Get information about the model."""
        info = {
            "model_type": self.config.model_type,
            "is_fitted": self.is_fitted,
            "n_features": len(self.feature_names),
        }

        if self._training_stats:
            info.update(self._training_stats)

        # Model-specific info
        if HAS_XGBOOST and isinstance(self.model, xgb.XGBClassifier):
            info["n_estimators"] = self.model.n_estimators
            info["max_depth"] = self.model.max_depth
            info["learning_rate"] = self.model.learning_rate

        elif isinstance(self.model, RandomForestClassifier):
            info["n_estimators"] = self.model.n_estimators
            info["max_depth"] = self.model.max_depth

        return info

    def print_summary(self) -> None:
        """Print model summary."""
        info = self.get_model_info()

        print("\n" + "=" * 60)
        print("Interaction Predictor Summary")
        print("=" * 60)

        print(f"\nModel type: {info['model_type']}")
        print(f"Fitted: {info['is_fitted']}")

        if info.get("n_samples"):
            print(f"\nTraining data:")
            print(f"  Samples: {info['n_samples']:,}")
            print(f"  Features: {info['n_features']}")
            print(f"  Positive: {info['n_positive']:,}")
            print(f"  Negative: {info['n_negative']:,}")

        if info.get("n_estimators"):
            print(f"\nModel parameters:")
            print(f"  n_estimators: {info['n_estimators']}")
            if info.get("max_depth"):
                print(f"  max_depth: {info['max_depth']}")
            if info.get("learning_rate"):
                print(f"  learning_rate: {info['learning_rate']}")

        if self.is_fitted:
            importance = self.get_feature_importance()
            if not importance.empty:
                print(f"\nTop 10 features:")
                for i, row in importance.head(10).iterrows():
                    print(f"  {i+1}. {row['feature']}: {row['importance']:.4f}")

        print("\n" + "=" * 60)


# =============================================================================
# Hyperparameter Search Spaces
# =============================================================================

def get_xgboost_param_grid() -> dict:
    """Get hyperparameter search space for XGBoost."""
    return {
        "n_estimators": [100, 200, 300],
        "max_depth": [3, 5, 7, 9],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "subsample": [0.6, 0.8, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "min_child_weight": [1, 3, 5],
        "gamma": [0, 0.1, 0.2],
    }


def get_random_forest_param_grid() -> dict:
    """Get hyperparameter search space for Random Forest."""
    return {
        "n_estimators": [100, 200, 300],
        "max_depth": [5, 10, 15, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2", 0.5],
    }


def get_mlp_param_grid() -> dict:
    """Get hyperparameter search space for MLP."""
    return {
        "hidden_layer_sizes": [(64, 32), (128, 64), (128, 64, 32), (256, 128, 64)],
        "activation": ["relu", "tanh"],
        "learning_rate_init": [0.001, 0.01, 0.0001],
        "alpha": [0.0001, 0.001, 0.01],
    }


# =============================================================================
# Utility Functions
# =============================================================================

def compute_class_weight(y: np.ndarray) -> float:
    """Compute scale_pos_weight for imbalanced data."""
    n_neg = np.sum(y == 0)
    n_pos = np.sum(y == 1)
    if n_pos == 0:
        return 1.0
    return n_neg / n_pos


def print_model_comparison(models: dict[str, BaseEstimator], X: np.ndarray, y: np.ndarray) -> None:
    """Print comparison of multiple models."""
    from sklearn.model_selection import cross_val_score

    print("\n" + "=" * 60)
    print("Model Comparison (5-fold CV)")
    print("=" * 60)

    for name, model in models.items():
        scores = cross_val_score(model, X, y, cv=5, scoring="f1")
        print(f"\n{name}:")
        print(f"  F1 Score: {scores.mean():.4f} (+/- {scores.std()*2:.4f})")


# =============================================================================
# CLI Entry Point
# =============================================================================

def main():
    """CLI entry point for model operations."""
    import argparse

    parser = argparse.ArgumentParser(description="PhaGenius Model Management")

    parser.add_argument(
        "--model-type",
        choices=["xgboost", "random_forest", "gradient_boosting", "mlp", "ensemble"],
        default="xgboost",
        help="Model type to create",
    )
    parser.add_argument(
        "--info", action="store_true",
        help="Print model information",
    )
    parser.add_argument(
        "--param-grid", action="store_true",
        help="Print hyperparameter search space",
    )

    args = parser.parse_args()

    if args.info:
        config = ModelConfig(model_type=args.model_type)
        model = create_model(config)
        print(f"\nModel: {args.model_type}")
        print(f"Class: {type(model).__name__}")
        print(f"\nParameters:")
        for param, value in model.get_params().items():
            print(f"  {param}: {value}")

    if args.param_grid:
        print(f"\nHyperparameter search space for {args.model_type}:")
        if args.model_type == "xgboost":
            grid = get_xgboost_param_grid()
        elif args.model_type == "random_forest":
            grid = get_random_forest_param_grid()
        elif args.model_type == "mlp":
            grid = get_mlp_param_grid()
        else:
            print("No param grid defined for this model")
            return

        for param, values in grid.items():
            print(f"  {param}: {values}")


if __name__ == "__main__":
    main()
