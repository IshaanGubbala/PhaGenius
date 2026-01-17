"""
Training and validation module for PhaGenius.

This module provides a complete training pipeline for phage-bacteria interaction
prediction models, including:

1. Cross-Validation
   - Stratified K-fold for imbalanced data
   - Grouped K-fold for biological replicates
   - Leave-one-pathogen-out validation

2. Hyperparameter Tuning
   - GridSearchCV for exhaustive search
   - RandomizedSearchCV for efficient search
   - Optuna integration for Bayesian optimization

3. Model Evaluation
   - Classification metrics (accuracy, precision, recall, F1, MCC)
   - ROC curves and AUC
   - Precision-Recall curves
   - Confusion matrices
   - Calibration curves

4. Visualization
   - Training curves
   - Feature importance plots
   - Model comparison charts
   - SHAP analysis (if available)
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import (
    cross_val_score,
    cross_validate,
    StratifiedKFold,
    GroupKFold,
    LeaveOneGroupOut,
    train_test_split,
    GridSearchCV,
    RandomizedSearchCV,
    learning_curve,
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
    brier_score_loss,
)
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from sklearn.base import BaseEstimator, clone

from .models import (
    ModelConfig,
    InteractionPredictor,
    create_model,
    get_xgboost_param_grid,
    get_random_forest_param_grid,
    get_mlp_param_grid,
)
from . import config as app_config

logger = logging.getLogger(__name__)


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class TrainingConfig:
    """Configuration for model training."""

    # Data splitting
    test_size: float = 0.2
    val_size: float = 0.1  # From training set
    stratify: bool = True
    random_state: int = 42

    # Cross-validation
    cv_folds: int = 5
    cv_strategy: Literal["stratified", "grouped", "logo"] = "stratified"
    group_column: str | None = None  # For grouped/logo CV

    # Hyperparameter tuning
    tune_hyperparams: bool = True
    tuning_method: Literal["grid", "random", "optuna"] = "random"
    n_iter: int = 50  # For random search
    tuning_cv: int = 3
    tuning_scoring: str = "f1"

    # Training
    early_stopping: bool = True
    early_stopping_rounds: int = 20
    verbose: bool = True

    # Calibration
    calibrate: bool = False
    calibration_method: Literal["sigmoid", "isotonic"] = "sigmoid"

    # Output
    output_dir: Path = field(default_factory=lambda: app_config.MODELS_DIR)
    save_model: bool = True
    save_predictions: bool = True
    generate_report: bool = True


@dataclass
class EvaluationResults:
    """Container for model evaluation results."""

    # Basic metrics
    accuracy: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    auc_roc: float = 0.0
    auc_pr: float = 0.0
    mcc: float = 0.0
    brier_score: float = 0.0

    # Confusion matrix
    tn: int = 0
    fp: int = 0
    fn: int = 0
    tp: int = 0

    # Curves data
    roc_curve: dict = field(default_factory=dict)
    pr_curve: dict = field(default_factory=dict)
    calibration_curve: dict = field(default_factory=dict)

    # Cross-validation scores
    cv_scores: dict = field(default_factory=dict)

    # Predictions (kept for visualization; omitted from report)
    y_pred: np.ndarray | None = None
    y_proba: np.ndarray | None = None

    # Additional info
    n_samples: int = 0
    n_positive: int = 0
    n_negative: int = 0
    evaluation_time: float = 0.0

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        data = asdict(self)
        data.pop("y_pred", None)
        data.pop("y_proba", None)
        return data

    def summary_df(self) -> pd.DataFrame:
        """Get summary as DataFrame."""
        return pd.DataFrame({
            "Metric": ["Accuracy", "Precision", "Recall", "F1 Score",
                      "AUC-ROC", "AUC-PR", "MCC", "Brier Score"],
            "Value": [self.accuracy, self.precision, self.recall, self.f1,
                     self.auc_roc, self.auc_pr, self.mcc, self.brier_score]
        })


# =============================================================================
# Training Pipeline
# =============================================================================

class TrainingPipeline:
    """
    Complete training pipeline for phage-bacteria interaction prediction.

    This class orchestrates:
    1. Data preparation and splitting
    2. Optional hyperparameter tuning
    3. Model training with cross-validation
    4. Comprehensive evaluation
    5. Model saving and reporting
    """

    def __init__(
        self,
        model_config: ModelConfig | None = None,
        training_config: TrainingConfig | None = None,
    ):
        """
        Initialize training pipeline.

        Args:
            model_config: Configuration for the ML model
            training_config: Configuration for training process
        """
        self.model_config = model_config or ModelConfig()
        self.training_config = training_config or TrainingConfig()

        self.model: BaseEstimator | None = None
        self.predictor: InteractionPredictor | None = None
        self.best_params: dict = {}
        self.evaluation_results: EvaluationResults | None = None
        self.training_history: list[dict] = []

        # Data splits
        self.X_train: np.ndarray | None = None
        self.X_val: np.ndarray | None = None
        self.X_test: np.ndarray | None = None
        self.y_train: np.ndarray | None = None
        self.y_val: np.ndarray | None = None
        self.y_test: np.ndarray | None = None
        self.feature_names: list[str] = []
        self.calibrator: BaseEstimator | None = None

    def prepare_data(
        self,
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray | pd.Series,
        feature_names: list[str] | None = None,
        groups: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Split data into train/validation/test sets.

        Args:
            X: Feature matrix
            y: Labels
            feature_names: Names of features
            groups: Group labels for grouped CV

        Returns:
            Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        # Convert to numpy if needed
        if isinstance(X, pd.DataFrame):
            self.feature_names = list(X.columns) if feature_names is None else feature_names
            X = X.values
        else:
            self.feature_names = feature_names or [f"feature_{i}" for i in range(X.shape[1])]

        if isinstance(y, pd.Series):
            y = y.values

        logger.info(f"Preparing data: {X.shape[0]} samples, {X.shape[1]} features")
        logger.info(f"Class distribution: {np.sum(y==1)} positive, {np.sum(y==0)} negative")

        config = self.training_config

        # First split: train+val vs test
        stratify_y = y if config.stratify else None
        X_trainval, self.X_test, y_trainval, self.y_test = train_test_split(
            X, y,
            test_size=config.test_size,
            stratify=stratify_y,
            random_state=config.random_state,
        )

        # Second split: train vs val
        if config.val_size > 0:
            val_ratio = config.val_size / (1 - config.test_size)
            stratify_trainval = y_trainval if config.stratify else None
            self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
                X_trainval, y_trainval,
                test_size=val_ratio,
                stratify=stratify_trainval,
                random_state=config.random_state,
            )
        else:
            self.X_train = X_trainval
            self.y_train = y_trainval
            self.X_val = None
            self.y_val = None

        # Store groups if provided
        self._groups = groups

        logger.info(f"Train: {len(self.y_train)}, Val: {len(self.y_val) if self.y_val is not None else 0}, Test: {len(self.y_test)}")

        return self.X_train, self.X_val, self.X_test, self.y_train, self.y_val, self.y_test

    def tune_hyperparameters(
        self,
        X: np.ndarray | None = None,
        y: np.ndarray | None = None,
    ) -> dict:
        """
        Perform hyperparameter tuning.

        Args:
            X: Training features (uses self.X_train if None)
            y: Training labels (uses self.y_train if None)

        Returns:
            Best hyperparameters
        """
        X = X if X is not None else self.X_train
        y = y if y is not None else self.y_train

        if X is None or y is None:
            raise ValueError("No training data available. Call prepare_data first.")

        config = self.training_config
        model_type = self.model_config.model_type

        logger.info(f"Tuning hyperparameters for {model_type} using {config.tuning_method} search")

        # Get parameter grid
        if model_type == "xgboost":
            param_grid = get_xgboost_param_grid()
        elif model_type == "random_forest":
            param_grid = get_random_forest_param_grid()
        elif model_type == "mlp":
            param_grid = get_mlp_param_grid()
        else:
            logger.warning(f"No param grid for {model_type}, skipping tuning")
            return {}

        # Create base model
        base_model = create_model(self.model_config, y)

        # Create CV strategy
        cv = self._get_cv_strategy(config.tuning_cv)

        start_time = time.time()

        if config.tuning_method == "grid":
            search = GridSearchCV(
                base_model,
                param_grid,
                cv=cv,
                scoring=config.tuning_scoring,
                n_jobs=-1,
                verbose=1 if config.verbose else 0,
            )

        elif config.tuning_method == "random":
            search = RandomizedSearchCV(
                base_model,
                param_grid,
                n_iter=config.n_iter,
                cv=cv,
                scoring=config.tuning_scoring,
                n_jobs=-1,
                random_state=config.random_state,
                verbose=1 if config.verbose else 0,
            )

        elif config.tuning_method == "optuna":
            self.best_params = self._tune_with_optuna(base_model, X, y, param_grid)
            elapsed = time.time() - start_time
            logger.info(f"Optuna tuning completed in {elapsed:.1f}s")
            return self.best_params

        else:
            raise ValueError(f"Unknown tuning method: {config.tuning_method}")

        # Fit search
        search.fit(X, y)

        elapsed = time.time() - start_time

        self.best_params = search.best_params_

        logger.info(f"Tuning completed in {elapsed:.1f}s")
        logger.info(f"Best score: {search.best_score_:.4f}")
        logger.info(f"Best params: {self.best_params}")

        # Store CV results
        self.cv_results_ = pd.DataFrame(search.cv_results_)

        return self.best_params

    def _tune_with_optuna(
        self,
        base_model: BaseEstimator,
        X: np.ndarray,
        y: np.ndarray,
        param_grid: dict,
    ) -> dict:
        """Tune hyperparameters using Optuna."""
        try:
            import optuna
            optuna.logging.set_verbosity(optuna.logging.WARNING)
        except ImportError:
            logger.warning("Optuna not installed, falling back to random search")
            self.training_config.tuning_method = "random"
            return self.tune_hyperparameters(X, y)

        config = self.training_config
        cv = self._get_cv_strategy(config.tuning_cv)

        def objective(trial):
            params = {}
            for param, values in param_grid.items():
                if isinstance(values[0], int):
                    params[param] = trial.suggest_int(param, min(values), max(values))
                elif isinstance(values[0], float):
                    params[param] = trial.suggest_float(param, min(values), max(values))
                else:
                    params[param] = trial.suggest_categorical(param, values)

            model = clone(base_model)
            model.set_params(**params)

            scores = cross_val_score(model, X, y, cv=cv, scoring=config.tuning_scoring)
            return scores.mean()

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=config.n_iter, show_progress_bar=config.verbose)

        return study.best_params

    def train(
        self,
        X: np.ndarray | None = None,
        y: np.ndarray | None = None,
        use_tuned_params: bool = True,
    ) -> InteractionPredictor:
        """
        Train the model.

        Args:
            X: Training features (uses self.X_train if None)
            y: Training labels (uses self.y_train if None)
            use_tuned_params: Whether to use tuned hyperparameters

        Returns:
            Trained InteractionPredictor
        """
        X = X if X is not None else self.X_train
        y = y if y is not None else self.y_train

        if X is None or y is None:
            raise ValueError("No training data available. Call prepare_data first.")

        logger.info(f"Training {self.model_config.model_type} model on {len(y)} samples")

        start_time = time.time()

        # Apply tuned parameters
        if use_tuned_params and self.best_params:
            # Update model config with tuned params
            for param, value in self.best_params.items():
                # Map sklearn params to our config
                if param == "n_estimators":
                    if self.model_config.model_type == "xgboost":
                        self.model_config.xgb_n_estimators = value
                    else:
                        self.model_config.rf_n_estimators = value
                elif param == "max_depth":
                    if self.model_config.model_type == "xgboost":
                        self.model_config.xgb_max_depth = value
                    else:
                        self.model_config.rf_max_depth = value
                elif param == "learning_rate":
                    self.model_config.xgb_learning_rate = value
                elif param == "subsample":
                    self.model_config.xgb_subsample = value
                elif param == "colsample_bytree":
                    self.model_config.xgb_colsample_bytree = value
                elif param == "min_child_weight":
                    self.model_config.xgb_min_child_weight = value
                elif param == "gamma":
                    self.model_config.xgb_gamma = value
                elif param == "min_samples_split":
                    self.model_config.rf_min_samples_split = value
                elif param == "min_samples_leaf":
                    self.model_config.rf_min_samples_leaf = value

        # Create predictor
        self.predictor = InteractionPredictor(config=self.model_config)

        # Prepare validation set for early stopping
        eval_set = None
        if self.training_config.early_stopping and self.X_val is not None:
            eval_set = (self.X_val, self.y_val)

        # Train
        self.predictor.fit(
            X, y,
            feature_names=self.feature_names,
            eval_set=eval_set,
        )

        self.model = self.predictor.model
        self.calibrator = None

        elapsed = time.time() - start_time

        logger.info(f"Training completed in {elapsed:.1f}s")

        # Record training history
        self.training_history.append({
            "timestamp": datetime.now().isoformat(),
            "model_type": self.model_config.model_type,
            "n_samples": len(y),
            "n_features": X.shape[1],
            "training_time": elapsed,
            "best_params": self.best_params,
        })

        return self.predictor

    def _fit_calibrator(self) -> None:
        """Fit a probability calibrator using the validation set."""
        if self.predictor is None or self.model is None:
            raise ValueError("No model available. Call train first.")

        if self.X_val is None or self.y_val is None or len(self.y_val) == 0:
            logger.warning("Calibration skipped: no validation set available.")
            return

        method = self.training_config.calibration_method
        calibrator = CalibratedClassifierCV(
            self.model,
            cv="prefit",
            method=method,
        )
        calibrator.fit(self.X_val, self.y_val)

        self.calibrator = calibrator
        self.predictor.calibrator = calibrator

        logger.info("Calibration fitted using %s method", method)

    def cross_validate(
        self,
        X: np.ndarray | None = None,
        y: np.ndarray | None = None,
        n_folds: int | None = None,
    ) -> dict:
        """
        Perform cross-validation.

        Args:
            X: Features (uses self.X_train if None)
            y: Labels (uses self.y_train if None)
            n_folds: Number of CV folds

        Returns:
            Dictionary of CV scores
        """
        X = X if X is not None else self.X_train
        y = y if y is not None else self.y_train

        if X is None or y is None:
            raise ValueError("No data available. Call prepare_data first.")

        n_folds = n_folds or self.training_config.cv_folds

        logger.info(f"Running {n_folds}-fold cross-validation")

        # Create model
        model = create_model(self.model_config, y)

        # Apply tuned params if available
        if self.best_params:
            model.set_params(**self.best_params)

        # Create CV strategy
        cv = self._get_cv_strategy(n_folds)

        # Define scoring metrics
        scoring = {
            "accuracy": "accuracy",
            "precision": "precision",
            "recall": "recall",
            "f1": "f1",
            "roc_auc": "roc_auc",
            "average_precision": "average_precision",
        }

        # Run CV
        start_time = time.time()

        cv_results = cross_validate(
            model, X, y,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            return_train_score=True,
        )

        elapsed = time.time() - start_time

        # Format results
        results = {
            "n_folds": n_folds,
            "cv_time": elapsed,
        }

        for metric in scoring.keys():
            test_key = f"test_{metric}"
            train_key = f"train_{metric}"

            results[f"{metric}_mean"] = cv_results[test_key].mean()
            results[f"{metric}_std"] = cv_results[test_key].std()
            results[f"{metric}_scores"] = cv_results[test_key].tolist()

            if train_key in cv_results:
                results[f"train_{metric}_mean"] = cv_results[train_key].mean()

        logger.info(f"CV completed in {elapsed:.1f}s")
        logger.info(f"F1: {results['f1_mean']:.4f} (+/- {results['f1_std']*2:.4f})")
        logger.info(f"AUC-ROC: {results['roc_auc_mean']:.4f} (+/- {results['roc_auc_std']*2:.4f})")

        return results

    def evaluate(
        self,
        X: np.ndarray | None = None,
        y: np.ndarray | None = None,
        model: BaseEstimator | None = None,
    ) -> EvaluationResults:
        """
        Evaluate model performance.

        Args:
            X: Test features (uses self.X_test if None)
            y: Test labels (uses self.y_test if None)
            model: Model to evaluate (uses self.model if None)

        Returns:
            EvaluationResults object
        """
        X = X if X is not None else self.X_test
        y = y if y is not None else self.y_test
        model = model if model is not None else self.model

        if X is None or y is None:
            raise ValueError("No test data available. Call prepare_data first.")

        if model is None:
            raise ValueError("No model available. Call train first.")

        logger.info(f"Evaluating model on {len(y)} test samples")

        start_time = time.time()

        # Get predictions
        y_pred = model.predict(X)
        y_proba = model.predict_proba(X)[:, 1]

        # Calculate metrics
        results = EvaluationResults(
            accuracy=accuracy_score(y, y_pred),
            precision=precision_score(y, y_pred, zero_division=0),
            recall=recall_score(y, y_pred, zero_division=0),
            f1=f1_score(y, y_pred, zero_division=0),
            auc_roc=roc_auc_score(y, y_proba) if len(np.unique(y)) > 1 else 0,
            auc_pr=average_precision_score(y, y_proba) if len(np.unique(y)) > 1 else 0,
            mcc=matthews_corrcoef(y, y_pred),
            brier_score=brier_score_loss(y, y_proba),
            n_samples=len(y),
            n_positive=int(np.sum(y)),
            n_negative=int(np.sum(y == 0)),
        )
        results.y_pred = y_pred
        results.y_proba = y_proba

        # Confusion matrix
        tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()
        results.tn, results.fp, results.fn, results.tp = int(tn), int(fp), int(fn), int(tp)

        # ROC curve
        fpr, tpr, roc_thresholds = roc_curve(y, y_proba)
        results.roc_curve = {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "thresholds": roc_thresholds.tolist(),
        }

        # PR curve
        precision_arr, recall_arr, pr_thresholds = precision_recall_curve(y, y_proba)
        results.pr_curve = {
            "precision": precision_arr.tolist(),
            "recall": recall_arr.tolist(),
            "thresholds": pr_thresholds.tolist(),
        }

        # Calibration curve
        try:
            prob_true, prob_pred = calibration_curve(y, y_proba, n_bins=10, strategy="uniform")
            results.calibration_curve = {
                "prob_true": prob_true.tolist(),
                "prob_pred": prob_pred.tolist(),
            }
        except ValueError:
            pass  # Not enough samples for calibration

        results.evaluation_time = time.time() - start_time

        # Preserve CV scores if they exist
        if self.evaluation_results is not None and self.evaluation_results.cv_scores:
            results.cv_scores = self.evaluation_results.cv_scores

        self.evaluation_results = results

        logger.info(f"Evaluation completed in {results.evaluation_time:.2f}s")
        self._print_evaluation_summary(results)

        return results

    def _print_evaluation_summary(self, results: EvaluationResults) -> None:
        """Print evaluation summary."""
        print("\n" + "=" * 60)
        print("Model Evaluation Results")
        print("=" * 60)

        print(f"\nTest Set: {results.n_samples} samples")
        print(f"  Positive: {results.n_positive} ({100*results.n_positive/results.n_samples:.1f}%)")
        print(f"  Negative: {results.n_negative} ({100*results.n_negative/results.n_samples:.1f}%)")

        print(f"\nClassification Metrics:")
        print(f"  Accuracy:   {results.accuracy:.4f}")
        print(f"  Precision:  {results.precision:.4f}")
        print(f"  Recall:     {results.recall:.4f}")
        print(f"  F1 Score:   {results.f1:.4f}")
        print(f"  MCC:        {results.mcc:.4f}")

        print(f"\nProbabilistic Metrics:")
        print(f"  AUC-ROC:    {results.auc_roc:.4f}")
        print(f"  AUC-PR:     {results.auc_pr:.4f}")
        print(f"  Brier:      {results.brier_score:.4f}")

        print(f"\nConfusion Matrix:")
        print(f"  TN: {results.tn}  FP: {results.fp}")
        print(f"  FN: {results.fn}  TP: {results.tp}")

        print("\n" + "=" * 60)

    def run(
        self,
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray | pd.Series,
        feature_names: list[str] | None = None,
        tune: bool | None = None,
    ) -> tuple[InteractionPredictor, EvaluationResults]:
        """
        Run complete training pipeline.

        This is the main entry point that:
        1. Splits data
        2. Optionally tunes hyperparameters
        3. Trains the model
        4. Evaluates on test set
        5. Saves model and reports

        Args:
            X: Feature matrix
            y: Labels
            feature_names: Names of features
            tune: Whether to tune hyperparameters (overrides config)

        Returns:
            Tuple of (trained predictor, evaluation results)
        """
        logger.info("Starting training pipeline")
        start_time = time.time()

        # 1. Prepare data
        self.prepare_data(X, y, feature_names)

        # 2. Hyperparameter tuning
        do_tune = tune if tune is not None else self.training_config.tune_hyperparams
        if do_tune:
            self.tune_hyperparameters()

        # 3. Cross-validation on training set
        cv_results = self.cross_validate()
        if self.evaluation_results is None:
            self.evaluation_results = EvaluationResults()
        self.evaluation_results.cv_scores = cv_results

        # 4. Train final model
        self.train()

        # 4b. Optional calibration
        if self.training_config.calibrate:
            self._fit_calibrator()

        # 5. Evaluate on test set
        self.evaluate()

        # 6. Save outputs
        if self.training_config.save_model:
            self._save_model()

        if self.training_config.generate_report:
            self._generate_report()

        total_time = time.time() - start_time
        logger.info(f"Training pipeline completed in {total_time:.1f}s")

        return self.predictor, self.evaluation_results

    def _get_cv_strategy(self, n_splits: int):
        """Get cross-validation strategy based on config."""
        config = self.training_config

        if config.cv_strategy == "stratified":
            return StratifiedKFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=config.random_state,
            )
        elif config.cv_strategy == "grouped":
            return GroupKFold(n_splits=n_splits)
        elif config.cv_strategy == "logo":
            return LeaveOneGroupOut()
        else:
            return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config.random_state)

    def _save_model(self) -> Path:
        """Save trained model."""
        if self.predictor is None:
            raise ValueError("No model to save. Call train first.")

        output_dir = self.training_config.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = f"interaction_predictor_{self.model_config.model_type}_{timestamp}.joblib"
        model_path = output_dir / model_name

        self.predictor.save(model_path)

        # Also save as "latest"
        latest_path = output_dir / "interaction_predictor_latest.joblib"
        self.predictor.save(latest_path)

        return model_path

    def _generate_report(self) -> Path:
        """Generate training report."""
        if self.evaluation_results is None:
            raise ValueError("No evaluation results. Call evaluate first.")

        output_dir = self.training_config.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = output_dir / f"training_report_{timestamp}.json"

        report = {
            "timestamp": timestamp,
            "model_config": asdict(self.model_config),
            "training_config": {
                k: str(v) if isinstance(v, Path) else v
                for k, v in asdict(self.training_config).items()
            },
            "best_params": self.best_params,
            "evaluation": self.evaluation_results.to_dict(),
            "training_history": self.training_history,
        }

        # Remove numpy arrays from curves for JSON serialization
        for curve_name in ["roc_curve", "pr_curve", "calibration_curve"]:
            if curve_name in report["evaluation"]:
                curve_data = report["evaluation"][curve_name]
                if isinstance(curve_data, dict):
                    for key, value in curve_data.items():
                        if isinstance(value, np.ndarray):
                            curve_data[key] = value.tolist()

        with open(report_path, "w") as f:
            json.dump(report, f, indent=2, default=str)

        logger.info(f"Report saved to {report_path}")

        return report_path

    def compute_learning_curve(
        self,
        X: np.ndarray | None = None,
        y: np.ndarray | None = None,
        train_sizes: np.ndarray | None = None,
    ) -> dict:
        """
        Compute learning curves.

        Args:
            X: Features
            y: Labels
            train_sizes: Array of training set sizes to evaluate

        Returns:
            Dictionary with train_sizes, train_scores, val_scores
        """
        X = X if X is not None else self.X_train
        y = y if y is not None else self.y_train

        if X is None or y is None:
            raise ValueError("No data available")

        if train_sizes is None:
            train_sizes = np.linspace(0.1, 1.0, 10)

        model = create_model(self.model_config, y)

        cv = self._get_cv_strategy(self.training_config.cv_folds)

        train_sizes_abs, train_scores, val_scores = learning_curve(
            model, X, y,
            train_sizes=train_sizes,
            cv=cv,
            scoring="f1",
            n_jobs=-1,
        )

        return {
            "train_sizes": train_sizes_abs.tolist(),
            "train_scores_mean": train_scores.mean(axis=1).tolist(),
            "train_scores_std": train_scores.std(axis=1).tolist(),
            "val_scores_mean": val_scores.mean(axis=1).tolist(),
            "val_scores_std": val_scores.std(axis=1).tolist(),
        }


# =============================================================================
# Model Comparison
# =============================================================================

class ModelComparison:
    """Compare multiple models on the same data."""

    def __init__(
        self,
        model_types: list[str] | None = None,
        training_config: TrainingConfig | None = None,
    ):
        """
        Initialize comparison.

        Args:
            model_types: List of model types to compare
            training_config: Training configuration
        """
        self.model_types = model_types or ["xgboost", "random_forest", "gradient_boosting"]
        self.training_config = training_config or TrainingConfig()
        self.results: dict[str, EvaluationResults] = {}
        self.cv_results: dict[str, dict] = {}
        self.trained_models: dict[str, InteractionPredictor] = {}
        self.pipelines: dict[str, TrainingPipeline] = {}  # Store pipelines for visualization

    def compare(
        self,
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray | pd.Series,
        feature_names: list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Compare models on the data.

        Args:
            X: Features
            y: Labels
            feature_names: Feature names

        Returns:
            DataFrame with comparison results
        """
        logger.info(f"Comparing {len(self.model_types)} models")

        for model_type in self.model_types:
            logger.info(f"\nTraining {model_type}...")

            model_config = ModelConfig(model_type=model_type)
            pipeline = TrainingPipeline(
                model_config=model_config,
                training_config=self.training_config,
            )

            # Run pipeline without saving
            original_save = self.training_config.save_model
            original_report = self.training_config.generate_report
            self.training_config.save_model = False
            self.training_config.generate_report = False

            try:
                predictor, results = pipeline.run(X, y, feature_names, tune=False)

                self.results[model_type] = results
                self.cv_results[model_type] = results.cv_scores
                self.trained_models[model_type] = predictor
                self.pipelines[model_type] = pipeline  # Store for later use

                # Debug: Log CV scores
                if results.cv_scores:
                    logger.info(f"Stored CV scores for {model_type}: F1={results.cv_scores.get('f1_mean', 0):.4f} (+/- {results.cv_scores.get('f1_std', 0):.4f})")
                else:
                    logger.warning(f"No CV scores available for {model_type}")

            finally:
                self.training_config.save_model = original_save
                self.training_config.generate_report = original_report

        return self.get_comparison_df()

    def get_comparison_df(self) -> pd.DataFrame:
        """Get comparison as DataFrame."""
        rows = []

        for model_type, results in self.results.items():
            row = {
                "Model": model_type,
                "Accuracy": results.accuracy,
                "Precision": results.precision,
                "Recall": results.recall,
                "F1": results.f1,
                "AUC-ROC": results.auc_roc,
                "AUC-PR": results.auc_pr,
                "MCC": results.mcc,
            }

            # Add CV scores if available
            if model_type in self.cv_results and self.cv_results[model_type]:
                cv = self.cv_results[model_type]
                row["CV F1 Mean"] = cv.get("f1_mean", 0)
                row["CV F1 Std"] = cv.get("f1_std", 0)
            else:
                row["CV F1 Mean"] = 0
                row["CV F1 Std"] = 0

            rows.append(row)

        return pd.DataFrame(rows).sort_values("F1", ascending=False)

    def get_best_model(self, metric: str = "f1") -> tuple[str, InteractionPredictor]:
        """
        Get best model based on metric.

        Args:
            metric: Metric to use for selection

        Returns:
            Tuple of (model_type, predictor)
        """
        best_type = None
        best_score = -1

        for model_type, results in self.results.items():
            score = getattr(results, metric, 0)
            if score > best_score:
                best_score = score
                best_type = model_type

        if best_type is None:
            raise ValueError("No models have been compared yet")

        return best_type, self.trained_models[best_type]

    def print_comparison(self) -> None:
        """Print comparison table."""
        df = self.get_comparison_df()

        print("\n" + "=" * 80)
        print("Model Comparison Results")
        print("=" * 80)
        print(df.to_string(index=False))
        print("=" * 80)

        best_type, _ = self.get_best_model("f1")
        print(f"\nBest model (by F1): {best_type}")


# =============================================================================
# Visualization Functions
# =============================================================================

def plot_roc_curve(
    results: EvaluationResults,
    ax=None,
    label: str | None = None,
) -> None:
    """Plot ROC curve."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not installed, skipping plot")
        return

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))

    fpr = results.roc_curve.get("fpr", [])
    tpr = results.roc_curve.get("tpr", [])

    if not fpr or not tpr:
        logger.warning("No ROC curve data available")
        return

    label = label or f"AUC = {results.auc_roc:.3f}"
    ax.plot(fpr, tpr, lw=2, label=label)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)


def plot_pr_curve(
    results: EvaluationResults,
    ax=None,
    label: str | None = None,
) -> None:
    """Plot Precision-Recall curve."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not installed, skipping plot")
        return

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))

    precision = results.pr_curve.get("precision", [])
    recall = results.pr_curve.get("recall", [])

    if not precision or not recall:
        logger.warning("No PR curve data available")
        return

    label = label or f"AP = {results.auc_pr:.3f}"
    ax.plot(recall, precision, lw=2, label=label)

    # Baseline (random classifier)
    baseline = results.n_positive / results.n_samples
    ax.axhline(y=baseline, color="k", linestyle="--", lw=1, label="Baseline")

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")
    ax.legend(loc="lower left")
    ax.grid(True, alpha=0.3)


def plot_confusion_matrix(
    results: EvaluationResults,
    ax=None,
    normalize: bool = False,
) -> None:
    """Plot confusion matrix."""
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        logger.warning("matplotlib/seaborn not installed, skipping plot")
        return

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 5))

    cm = np.array([[results.tn, results.fp], [results.fn, results.tp]])

    if normalize:
        cm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
        fmt = ".2f"
    else:
        fmt = "d"

    sns.heatmap(
        cm, annot=True, fmt=fmt, cmap="Blues",
        xticklabels=["Negative", "Positive"],
        yticklabels=["Negative", "Positive"],
        ax=ax,
    )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")


def plot_feature_importance(
    predictor: InteractionPredictor,
    top_n: int = 20,
    ax=None,
) -> None:
    """Plot feature importance."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not installed, skipping plot")
        return

    importance_df = predictor.get_feature_importance()

    if importance_df.empty:
        logger.warning("No feature importance available")
        return

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 8))

    top_features = importance_df.head(top_n)

    ax.barh(
        range(len(top_features)),
        top_features["importance"],
        align="center",
    )
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features["feature"])
    ax.invert_yaxis()
    ax.set_xlabel("Importance")
    ax.set_title(f"Top {top_n} Feature Importances")
    ax.grid(True, alpha=0.3, axis="x")


def plot_learning_curves(
    learning_data: dict,
    ax=None,
) -> None:
    """Plot learning curves."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not installed, skipping plot")
        return

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))

    train_sizes = learning_data["train_sizes"]
    train_mean = learning_data["train_scores_mean"]
    train_std = learning_data["train_scores_std"]
    val_mean = learning_data["val_scores_mean"]
    val_std = learning_data["val_scores_std"]

    ax.fill_between(
        train_sizes,
        np.array(train_mean) - np.array(train_std),
        np.array(train_mean) + np.array(train_std),
        alpha=0.1, color="blue",
    )
    ax.fill_between(
        train_sizes,
        np.array(val_mean) - np.array(val_std),
        np.array(val_mean) + np.array(val_std),
        alpha=0.1, color="orange",
    )

    ax.plot(train_sizes, train_mean, "o-", color="blue", label="Training score")
    ax.plot(train_sizes, val_mean, "o-", color="orange", label="Validation score")

    ax.set_xlabel("Training Set Size")
    ax.set_ylabel("F1 Score")
    ax.set_title("Learning Curves")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)


def create_evaluation_plots(
    predictor: InteractionPredictor,
    results: EvaluationResults,
    output_dir: Path | None = None,
) -> None:
    """Create all evaluation plots."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not installed, skipping plots")
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    plot_roc_curve(results, ax=axes[0, 0])
    plot_pr_curve(results, ax=axes[0, 1])
    plot_confusion_matrix(results, ax=axes[1, 0])
    plot_feature_importance(predictor, ax=axes[1, 1])

    plt.tight_layout()

    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        fig.savefig(output_dir / f"evaluation_plots_{timestamp}.png", dpi=150, bbox_inches="tight")
        logger.info(f"Plots saved to {output_dir}")

    plt.show()


# =============================================================================
# Convenience Functions
# =============================================================================

def train_model(
    X: np.ndarray | pd.DataFrame,
    y: np.ndarray | pd.Series,
    model_type: str = "xgboost",
    tune: bool = True,
    output_dir: Path | None = None,
) -> tuple[InteractionPredictor, EvaluationResults]:
    """
    Convenience function to train a model.

    Args:
        X: Feature matrix
        y: Labels
        model_type: Type of model
        tune: Whether to tune hyperparameters
        output_dir: Output directory

    Returns:
        Tuple of (predictor, results)
    """
    model_config = ModelConfig(model_type=model_type)
    training_config = TrainingConfig(
        tune_hyperparams=tune,
        output_dir=output_dir or app_config.MODELS_DIR,
    )

    pipeline = TrainingPipeline(model_config, training_config)
    return pipeline.run(X, y)


def quick_evaluate(
    model: BaseEstimator,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """
    Quick evaluation of a model.

    Args:
        model: Trained model
        X_test: Test features
        y_test: Test labels

    Returns:
        Dictionary of metrics
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "auc_roc": roc_auc_score(y_test, y_proba),
        "mcc": matthews_corrcoef(y_test, y_pred),
    }


def load_latest_model(
    models_dir: Path | None = None,
) -> InteractionPredictor:
    """
    Load the most recent trained model.

    Args:
        models_dir: Directory containing models

    Returns:
        Loaded InteractionPredictor
    """
    models_dir = models_dir or app_config.MODELS_DIR

    latest_path = models_dir / "interaction_predictor_latest.joblib"

    if latest_path.exists():
        return InteractionPredictor.load(latest_path)

    # Find most recent model file
    model_files = sorted(models_dir.glob("interaction_predictor_*.joblib"))

    if not model_files:
        raise FileNotFoundError(f"No models found in {models_dir}")

    return InteractionPredictor.load(model_files[-1])


# =============================================================================
# CLI Entry Point
# =============================================================================

def main():
    """CLI entry point for training operations."""
    import argparse

    parser = argparse.ArgumentParser(description="PhaGenius Model Training")

    subparsers = parser.add_subparsers(dest="command", help="Commands")

    # Train command
    train_parser = subparsers.add_parser("train", help="Train a model")
    train_parser.add_argument(
        "--data", type=Path, required=True,
        help="Path to ML-ready data file",
    )
    train_parser.add_argument(
        "--model", choices=["xgboost", "random_forest", "gradient_boosting", "mlp", "ensemble"],
        default="xgboost",
        help="Model type",
    )
    train_parser.add_argument(
        "--tune", action="store_true",
        help="Tune hyperparameters",
    )
    train_parser.add_argument(
        "--output", type=Path,
        help="Output directory",
    )

    # Compare command
    compare_parser = subparsers.add_parser("compare", help="Compare models")
    compare_parser.add_argument(
        "--data", type=Path, required=True,
        help="Path to ML-ready data file",
    )

    # Evaluate command
    eval_parser = subparsers.add_parser("evaluate", help="Evaluate a model")
    eval_parser.add_argument(
        "--model", type=Path, required=True,
        help="Path to trained model",
    )
    eval_parser.add_argument(
        "--data", type=Path, required=True,
        help="Path to test data",
    )

    args = parser.parse_args()

    if args.command == "train":
        # Load data
        data = pd.read_parquet(args.data)
        X = data.drop(columns=["label", "interaction_id"], errors="ignore")
        y = data["label"]

        # Train
        predictor, results = train_model(
            X, y,
            model_type=args.model,
            tune=args.tune,
            output_dir=args.output,
        )

        print(f"\nModel trained successfully!")
        print(f"Test F1: {results.f1:.4f}")
        print(f"Test AUC-ROC: {results.auc_roc:.4f}")

    elif args.command == "compare":
        # Load data
        data = pd.read_parquet(args.data)
        X = data.drop(columns=["label", "interaction_id"], errors="ignore")
        y = data["label"]

        # Compare
        comparison = ModelComparison()
        comparison.compare(X, y)
        comparison.print_comparison()

    elif args.command == "evaluate":
        # Load model
        predictor = InteractionPredictor.load(args.model)

        # Load test data
        data = pd.read_parquet(args.data)
        X = data.drop(columns=["label", "interaction_id"], errors="ignore")
        y = data["label"]

        # Evaluate
        pipeline = TrainingPipeline()
        pipeline.predictor = predictor
        pipeline.model = predictor.model
        results = pipeline.evaluate(X, y)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
