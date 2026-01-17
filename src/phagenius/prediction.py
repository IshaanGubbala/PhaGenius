from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import pandas as pd
from tqdm import tqdm

from . import config as app_config
from .bacteria_features import extract_bacterial_features, extract_from_directory
from .feature_engineering import build_prediction_matrix, load_preprocessing_bundle
from .models import InteractionPredictor
from .phage_features import extract_phage_features

logger = logging.getLogger(__name__)


@dataclass
class PredictionConfig:
    """Configuration for prediction pipeline."""

    model_path: Path = field(
        default_factory=lambda: app_config.MODELS_DIR / "interaction_predictor_latest.joblib"
    )
    preprocessing_path: Path = field(
        default_factory=lambda: app_config.PREPROCESSING_DIR
    )
    threshold: float = 0.4
    batch_size: int = 10_000  # Reduced default for memory efficiency
    use_calibration: bool = True
    use_host_filter: bool = True  # Pre-filter by host genus to reduce prediction space
    output_dir: Path = field(
        default_factory=lambda: app_config.OUTPUTS_DIR / "predictions"
    )


class PredictionPipeline:
    """End-to-end prediction pipeline for new phage-bacteria pairs."""

    def __init__(self, config: PredictionConfig | None = None):
        self.config = config or PredictionConfig()
        self.predictor: InteractionPredictor | None = None
        self.preprocessing: dict | None = None

    def load_model(self) -> InteractionPredictor:
        """Load trained model from disk."""
        if not self.config.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.config.model_path}")
        self.predictor = InteractionPredictor.load(self.config.model_path)
        return self.predictor

    def load_preprocessing(self) -> dict:
        """Load preprocessing artifacts."""
        self.preprocessing = load_preprocessing_bundle(self.config.preprocessing_path)
        return self.preprocessing

    def run(
        self,
        phage_input: Path | str | pd.DataFrame,
        bacteria_input: Path | str | pd.DataFrame,
        pairs_input: Path | str | pd.DataFrame | None = None,
        output_path: Path | str | None = None,
        matrix_output: Path | str | None = None,
    ) -> dict:
        """Run full prediction pipeline and write outputs."""
        self.config.output_dir.mkdir(parents=True, exist_ok=True)

        step = 1
        total_steps = 6 + (1 if matrix_output else 0)

        self._log_step(step, total_steps, "Loading model")
        predictor = self.predictor or self.load_model()
        step += 1

        self._log_step(step, total_steps, "Loading preprocessing bundle")
        preprocessing = self.preprocessing or self.load_preprocessing()
        step += 1

        self._log_step(step, total_steps, "Loading phage features")
        phage_df = self._load_phage_features(phage_input)
        step += 1

        self._log_step(step, total_steps, "Loading bacteria features")
        bacteria_df = self._load_bacteria_features(bacteria_input)
        step += 1

        phage_df = self._ensure_id_column(
            phage_df, "phage_id", ["phage_id", "accession", "phage_accession", "genome_id"]
        )
        bacteria_df = self._ensure_id_column(
            bacteria_df, "bacteria_id", ["bacteria_id", "accession", "assembly_accession", "genome_id"]
        )

        self._log_step(step, total_steps, "Preparing phage-bacteria pairs")
        pairs_df = self._load_pairs(pairs_input, phage_df, bacteria_df)

        # Memory optimization: Pre-filter by host genus if not using explicit pairs
        if pairs_df is None and self.config.use_host_filter:
            logger.info("Applying host genus filter to reduce prediction space")
            phage_df, bacteria_df = self._prefilter_by_host_genus(phage_df, bacteria_df)
        elif pairs_df is None:
            logger.info("Host genus filtering disabled - predicting all pairs")

        step += 1

        phage_df_pref = self._maybe_prefix_features(phage_df, "phage_", "phage_id")
        bacteria_df_pref = self._maybe_prefix_features(bacteria_df, "bacteria_", "bacteria_id")

        output_path = Path(output_path) if output_path else self.config.output_dir / "predictions.csv"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.exists():
            output_path.unlink()

        total_predicted = 0
        first_batch = True
        if pairs_df is not None:
            total_pairs = len(pairs_df)
        else:
            total_pairs = phage_df["phage_id"].nunique() * bacteria_df["bacteria_id"].nunique()

        self._log_step(step, total_steps, f"Predicting {total_pairs:,} pairs")
        progress = tqdm(
            total=total_pairs,
            unit="pair",
            desc="Predicting",
            ascii=True,
            leave=True,
        )

        for batch_pairs in self._iter_pair_batches(
            phage_df["phage_id"].tolist(),
            bacteria_df["bacteria_id"].tolist(),
            pairs_df=pairs_df,
            batch_size=self.config.batch_size,
        ):
            # Filter to only phages and bacteria in this batch for memory efficiency
            batch_phage_ids = batch_pairs["phage_id"].unique()
            batch_bacteria_ids = batch_pairs["bacteria_id"].unique()

            phage_subset = phage_df_pref[phage_df_pref["phage_id"].isin(batch_phage_ids)].copy()
            bacteria_subset = bacteria_df_pref[bacteria_df_pref["bacteria_id"].isin(batch_bacteria_ids)].copy()

            X_scaled, merged = build_prediction_matrix(
                phage_df=phage_subset,
                bacteria_df=bacteria_subset,
                pairs_df=batch_pairs,
                feature_names=list(preprocessing["feature_names"]),
                encoders=preprocessing.get("encoders", {}),
                scaler=preprocessing.get("scaler"),
                pca=preprocessing.get("pca"),
            )

            proba = predictor.predict_proba(
                X_scaled,
                use_calibration=self.config.use_calibration,
            )
            prob_positive = proba[:, 1]
            pred_label = (prob_positive >= self.config.threshold).astype(int)

            out_df = pd.DataFrame(
                {
                    "phage_id": merged["phage_id"].values,
                    "bacteria_id": merged["bacteria_id"].values,
                    "probability": prob_positive,
                    "prediction": pred_label,
                }
            )

            out_df.to_csv(
                output_path,
                mode="a",
                index=False,
                header=first_batch,
            )
            first_batch = False
            total_predicted += len(out_df)
            progress.update(len(out_df))

            # Explicit memory cleanup
            del X_scaled, merged, proba, prob_positive, pred_label, phage_subset, bacteria_subset

        progress.close()
        step += 1

        results = {
            "predictions_path": str(output_path),
            "n_predictions": total_predicted,
        }

        if matrix_output:
            self._log_step(step, total_steps, "Building prediction matrix")
            matrix_output = Path(matrix_output)
            matrix_df = self._build_matrix(output_path)
            matrix_df.to_csv(matrix_output, index=True)
            results["matrix_path"] = str(matrix_output)

        return results

    @staticmethod
    def _maybe_prefix_features(
        df: pd.DataFrame,
        prefix: str,
        key: str,
    ) -> pd.DataFrame:
        other_cols = [col for col in df.columns if col != key]
        if any(col.startswith(prefix) for col in other_cols):
            return df
        prefixed = df.add_prefix(prefix)
        return prefixed.rename(columns={f"{prefix}{key}": key})

    def _load_pairs(
        self,
        pairs_input: Path | str | pd.DataFrame | None,
        phage_df: pd.DataFrame,
        bacteria_df: pd.DataFrame,
    ) -> pd.DataFrame | None:
        if pairs_input is None:
            return None

        if isinstance(pairs_input, pd.DataFrame):
            pairs_df = pairs_input.copy()
        else:
            pairs_df = self._read_table(Path(pairs_input))

        pairs_df = self._ensure_id_column(
            pairs_df, "phage_id", ["phage_id", "phage", "phage_accession", "accession"]
        )
        pairs_df = self._ensure_id_column(
            pairs_df, "bacteria_id", ["bacteria_id", "bacteria", "bacteria_accession", "accession"]
        )

        pairs_df = pairs_df[["phage_id", "bacteria_id"]].dropna()

        phage_ids = set(phage_df["phage_id"].astype(str))
        bacteria_ids = set(bacteria_df["bacteria_id"].astype(str))

        mask = pairs_df["phage_id"].astype(str).isin(phage_ids) & pairs_df["bacteria_id"].astype(str).isin(bacteria_ids)
        dropped = len(pairs_df) - int(mask.sum())
        if dropped:
            logger.warning("Dropping %d pairs with missing phage/bacteria features", dropped)
        return pairs_df[mask].reset_index(drop=True)

    @staticmethod
    def _log_step(step: int, total: int, message: str) -> None:
        logger.info("Step %d/%d: %s", step, total, message)

    def _iter_pair_batches(
        self,
        phage_ids: list[str],
        bacteria_ids: list[str],
        pairs_df: pd.DataFrame | None,
        batch_size: int,
    ) -> Iterable[pd.DataFrame]:
        if pairs_df is not None:
            for start in range(0, len(pairs_df), batch_size):
                yield pairs_df.iloc[start : start + batch_size].copy()
            return

        if not phage_ids or not bacteria_ids:
            raise ValueError("Phage and bacteria inputs must be non-empty.")

        if batch_size <= 0:
            batch_size = len(phage_ids) * len(bacteria_ids)

        # Memory-efficient batch generation
        phage_chunk = max(1, batch_size // max(len(bacteria_ids), 1))
        for i in range(0, len(phage_ids), phage_chunk):
            chunk_ids = phage_ids[i : i + phage_chunk]
            # Create batch without MultiIndex (more memory efficient)
            batch_data = []
            for p_id in chunk_ids:
                for b_id in bacteria_ids:
                    batch_data.append({"phage_id": p_id, "bacteria_id": b_id})
            yield pd.DataFrame(batch_data)

    def _load_phage_features(self, input_path: Path | str | pd.DataFrame) -> pd.DataFrame:
        if isinstance(input_path, pd.DataFrame):
            return input_path.copy()

        path = Path(input_path)
        if path.is_dir():
            files = self._find_genbank_files(path)
            if not files:
                raise FileNotFoundError(f"No GenBank files found in {path}")
            frames = [extract_phage_features(file) for file in files]
            return pd.concat(frames, ignore_index=True)

        if path.suffix.lower() in {".gb", ".gbk", ".gbff", ".genbank"}:
            return extract_phage_features(path)

        return self._read_table(path)

    def _load_bacteria_features(self, input_path: Path | str | pd.DataFrame) -> pd.DataFrame:
        if isinstance(input_path, pd.DataFrame):
            return input_path.copy()

        path = Path(input_path)
        if path.is_dir():
            features_list = extract_from_directory(path)
            return pd.DataFrame([f.to_dict() for f in features_list])

        if path.suffix.lower() in {".gb", ".gbk", ".gbff", ".genbank"}:
            return extract_bacterial_features(path)

        return self._read_table(path)

    @staticmethod
    def _read_table(path: Path) -> pd.DataFrame:
        if not path.exists():
            raise FileNotFoundError(f"Input file not found: {path}")

        suffix = path.suffix.lower()
        if suffix in {".csv", ".txt"}:
            return pd.read_csv(path)
        if suffix in {".tsv", ".tab"}:
            return pd.read_csv(path, sep="\t")
        if suffix == ".parquet":
            return pd.read_parquet(path)

        raise ValueError(f"Unsupported file type: {path.suffix}")

    @staticmethod
    def _ensure_id_column(
        df: pd.DataFrame,
        target_col: str,
        candidates: list[str],
    ) -> pd.DataFrame:
        if target_col in df.columns:
            df[target_col] = df[target_col].astype(str)
            return df

        for candidate in candidates:
            if candidate in df.columns:
                df[target_col] = df[candidate].astype(str)
                return df

        raise ValueError(f"Missing required column: {target_col}")

    @staticmethod
    def _find_genbank_files(path: Path) -> list[Path]:
        patterns = ["*.gb", "*.gbk", "*.gbff", "*.genbank"]
        files: list[Path] = []
        for pattern in patterns:
            files.extend(path.glob(pattern))
        return sorted(set(files))

    @staticmethod
    def _prefilter_by_host_genus(
        phage_df: pd.DataFrame,
        bacteria_df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Pre-filter phages by host genus to reduce prediction space.
        Only keep phages that target genera present in bacteria_df.
        """
        # Extract bacterial genera
        if "species" in bacteria_df.columns:
            bacteria_df["genus"] = bacteria_df["species"].str.extract(r"^([A-Z][a-z]+)", expand=False)
        elif "organism" in bacteria_df.columns:
            bacteria_df["genus"] = bacteria_df["organism"].str.extract(r"^([A-Z][a-z]+)", expand=False)
        else:
            # No species info, skip filtering
            logger.warning("No species/organism column found - skipping host genus filter")
            return phage_df, bacteria_df

        target_genera = set(bacteria_df["genus"].dropna().str.lower())
        logger.info(f"Target bacterial genera: {sorted(target_genera)}")

        # Filter phages by host_genus
        if "host_genus" in phage_df.columns:
            initial_count = len(phage_df)
            phage_df["host_genus_norm"] = phage_df["host_genus"].fillna("").str.lower()
            phage_df = phage_df[
                (phage_df["host_genus_norm"].isin(target_genera)) |
                (phage_df["host_genus_norm"] == "")  # Keep unknown hosts
            ].copy()
            filtered_count = len(phage_df)
            logger.info(f"Filtered phages: {initial_count:,} → {filtered_count:,} ({filtered_count/initial_count*100:.1f}% retained)")
        else:
            logger.warning("No host_genus column in phages - skipping host genus filter")

        return phage_df, bacteria_df

    @staticmethod
    def _build_matrix(predictions_path: Path | str) -> pd.DataFrame:
        df = pd.read_csv(predictions_path)
        return df.pivot_table(
            index="phage_id",
            columns="bacteria_id",
            values="probability",
            aggfunc="mean",
        )
