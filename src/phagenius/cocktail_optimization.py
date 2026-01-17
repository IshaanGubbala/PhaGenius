"""
Cocktail optimization module for PhaGenius.

This module provides algorithms for designing optimal phage cocktails:

1. Greedy Algorithm
   - Fast heuristic for initial solutions
   - Iteratively selects phages with maximum marginal coverage

2. Integer Linear Programming (ILP)
   - Optimal solution for coverage maximization
   - Supports diversity constraints via receptor classes
   - Uses scipy.optimize.milp

3. Genetic Algorithm
   - Multi-objective optimization
   - Balances coverage, redundancy, and receptor diversity
   - Good for exploring trade-off space

4. Evaluation Metrics
   - Coverage breadth (% bacteria covered)
   - Coverage depth (avg phages per bacteria)
   - Receptor diversity (distinct receptor classes)
   - Redundancy analysis (resistance robustness)
"""

from __future__ import annotations

import json
import logging
import random
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Literal, Any

import numpy as np
import pandas as pd

from . import config as app_config

logger = logging.getLogger(__name__)


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class CocktailConfig:
    """Configuration for cocktail optimization."""

    # Optimization method
    method: Literal["greedy", "ilp", "genetic", "auto"] = "auto"

    # Cocktail constraints
    max_phages: int = 5
    min_coverage: float = 0.8
    probability_threshold: float = 0.4

    # Diversity settings
    use_receptor_diversity: bool = True
    min_receptor_classes: int | None = None
    diversity_weight: float = 0.2

    # Genetic algorithm settings
    ga_population_size: int = 100
    ga_generations: int = 200
    ga_mutation_rate: float = 0.1
    ga_tournament_size: int = 5

    # ILP settings
    ilp_time_limit: float | None = 60.0

    # Output
    output_dir: Path = field(default_factory=lambda: app_config.OUTPUTS_DIR / "cocktails")
    random_state: int = 42


@dataclass
class CocktailResult:
    """Result of cocktail optimization."""

    # Selected phages
    phage_indices: list[int] = field(default_factory=list)
    phage_ids: list[str] = field(default_factory=list)

    # Coverage metrics
    coverage: float = 0.0  # Fraction of bacteria covered
    n_bacteria_covered: int = 0
    n_bacteria_total: int = 0

    # Depth metrics
    mean_coverage_depth: float = 0.0  # Avg phages covering each bacterium
    min_coverage_depth: int = 0
    max_coverage_depth: int = 0

    # Diversity metrics
    n_receptor_classes: int = 0
    receptor_classes: list[str] = field(default_factory=list)

    # Redundancy (resistance robustness)
    coverage_without_each: list[float] = field(default_factory=list)
    min_coverage_if_one_fails: float = 0.0

    # Optimization metadata
    method: str = ""
    optimization_time: float = 0.0
    fitness_score: float = 0.0

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return asdict(self)

    def summary(self) -> str:
        """Generate summary string."""
        lines = [
            "=" * 60,
            "Cocktail Optimization Result",
            "=" * 60,
            f"Method: {self.method}",
            f"Phages selected: {len(self.phage_indices)}",
            f"  IDs: {', '.join(self.phage_ids[:5])}{'...' if len(self.phage_ids) > 5 else ''}",
            "",
            "Coverage Metrics:",
            f"  Bacteria covered: {self.n_bacteria_covered}/{self.n_bacteria_total} ({self.coverage:.1%})",
            f"  Mean depth: {self.mean_coverage_depth:.2f} phages/bacterium",
            f"  Depth range: {self.min_coverage_depth}-{self.max_coverage_depth}",
            "",
            "Diversity:",
            f"  Receptor classes: {self.n_receptor_classes}",
            f"  Classes: {', '.join(self.receptor_classes[:5])}{'...' if len(self.receptor_classes) > 5 else ''}",
            "",
            "Robustness:",
            f"  Min coverage if one phage fails: {self.min_coverage_if_one_fails:.1%}",
            "",
            f"Optimization time: {self.optimization_time:.2f}s",
            "=" * 60,
        ]
        return "\n".join(lines)


# =============================================================================
# Greedy Algorithm
# =============================================================================

def greedy_cocktail_selection(
    interaction_matrix: np.ndarray,
    k: int = 5,
    threshold: float = 0.5,
    weights: np.ndarray | None = None,
) -> tuple[list[int], float]:
    """
    Greedy algorithm for cocktail selection.

    Iteratively selects phages that maximize marginal coverage gain.

    Args:
        interaction_matrix: Phage × Bacteria probability matrix
        k: Maximum number of phages to select
        threshold: Probability threshold for considering infection
        weights: Optional bacteria importance weights

    Returns:
        Tuple of (selected_phage_indices, coverage_fraction)
    """
    interaction_matrix = np.asarray(interaction_matrix)
    n_phages, n_strains = interaction_matrix.shape

    if weights is None:
        weights = np.ones(n_strains)
    weights = np.asarray(weights)

    # Binary kill matrix
    kills = interaction_matrix >= threshold

    selected_phages: list[int] = []
    covered_strains = np.zeros(n_strains, dtype=bool)

    for _ in range(k):
        best_phage = None
        best_gain = -1

        for p in range(n_phages):
            if p in selected_phages:
                continue

            # Calculate weighted coverage gain
            new_coverage = kills[p] & ~covered_strains
            gain = np.sum(weights[new_coverage])

            if gain > best_gain:
                best_gain = gain
                best_phage = p

        if best_phage is None or best_gain == 0:
            break

        selected_phages.append(best_phage)
        covered_strains |= kills[best_phage]

    coverage = np.sum(weights[covered_strains]) / np.sum(weights)
    return selected_phages, float(coverage)


# =============================================================================
# Integer Linear Programming
# =============================================================================

def ilp_cocktail_optimization(
    interaction_matrix: np.ndarray,
    k: int = 5,
    threshold: float = 0.5,
    min_coverage: float | None = None,
    receptor_classes: list[str] | None = None,
    min_receptor_classes: int | None = None,
    diversity_weight: float = 0.2,
    time_limit: float | None = 60.0,
) -> tuple[list[int], float]:
    """
    Integer Linear Programming for optimal cocktail selection.

    Formulates cocktail selection as a set cover / weighted coverage problem.

    Args:
        interaction_matrix: Phage × Bacteria probability matrix
        k: Maximum number of phages to select
        threshold: Probability threshold
        min_coverage: Minimum required coverage fraction
        receptor_classes: Receptor class for each phage (for diversity)
        min_receptor_classes: Minimum number of distinct receptor classes
        diversity_weight: Weight for receptor diversity in objective
        time_limit: Maximum solver time in seconds

    Returns:
        Tuple of (selected_phage_indices, coverage_fraction)
    """
    from scipy.optimize import milp, LinearConstraint, Bounds

    interaction_matrix = np.asarray(interaction_matrix)
    n_phages, n_strains = interaction_matrix.shape

    kills = interaction_matrix >= threshold

    # Build receptor class mapping
    receptor_classes = receptor_classes or []
    if receptor_classes:
        unique_classes = sorted(set(receptor_classes))
        class_to_idx = {cls: i for i, cls in enumerate(unique_classes)}
        n_classes = len(unique_classes)
    else:
        n_classes = 0

    # Variables: [phage_selected (n_phages), strain_covered (n_strains), class_used (n_classes)]
    n_vars = n_phages + n_strains + n_classes

    # Objective: maximize coverage (+ diversity bonus)
    c = np.zeros(n_vars)
    c[n_phages:n_phages + n_strains] = -1.0  # Maximize covered strains
    if n_classes > 0 and diversity_weight > 0:
        c[n_phages + n_strains:] = -diversity_weight  # Bonus for class diversity

    # Constraints
    A_ub_list = []
    b_ub_list = []
    A_eq_list = []
    b_eq_list = []

    # Constraint 1: Select exactly k phages
    row_eq = np.zeros(n_vars)
    row_eq[:n_phages] = 1
    A_eq_list.append(row_eq)
    b_eq_list.append(k)

    # Constraint 2: Strain covered only if at least one phage kills it
    # y_j <= sum(x_i * kills[i,j]) for all j
    for j in range(n_strains):
        row = np.zeros(n_vars)
        row[n_phages + j] = 1
        for i in range(n_phages):
            if kills[i, j]:
                row[i] = -1
        A_ub_list.append(row)
        b_ub_list.append(0)

    # Constraint 3: Class used if any phage of that class selected
    if n_classes > 0:
        for i, cls in enumerate(receptor_classes):
            row = np.zeros(n_vars)
            row[i] = 1  # If phage selected
            row[n_phages + n_strains + class_to_idx[cls]] = -1  # Then class is used
            A_ub_list.append(row)
            b_ub_list.append(0)

    # Constraint 4: Minimum coverage
    if min_coverage is not None:
        row = np.zeros(n_vars)
        row[n_phages:n_phages + n_strains] = -1
        A_ub_list.append(row)
        b_ub_list.append(-min_coverage * n_strains)

    # Constraint 5: Minimum receptor classes
    if min_receptor_classes is not None and n_classes > 0:
        row = np.zeros(n_vars)
        row[n_phages + n_strains:] = -1
        A_ub_list.append(row)
        b_ub_list.append(-min_receptor_classes)

    # Build constraint matrices
    constraints = []

    if A_eq_list:
        A_eq = np.array(A_eq_list)
        b_eq = np.array(b_eq_list)
        constraints.append(LinearConstraint(A_eq, b_eq, b_eq))

    if A_ub_list:
        A_ub = np.array(A_ub_list)
        b_ub = np.array(b_ub_list)
        constraints.append(LinearConstraint(A_ub, -np.inf, b_ub))

    # Bounds and integrality
    bounds = Bounds(0, 1)
    integrality = np.ones(n_vars)

    # Solve
    options = {}
    if time_limit is not None:
        options["time_limit"] = time_limit

    result = milp(
        c=c,
        constraints=constraints,
        bounds=bounds,
        integrality=integrality,
        options=options if options else None,
    )

    if result.x is None:
        logger.warning("ILP solver failed to find solution, falling back to greedy")
        return greedy_cocktail_selection(interaction_matrix, k, threshold)

    # Extract solution
    selected = [i for i in range(n_phages) if result.x[i] > 0.5]
    n_covered = sum(1 for j in range(n_strains) if result.x[n_phages + j] > 0.5)
    coverage = n_covered / n_strains

    return selected, coverage


# =============================================================================
# Genetic Algorithm
# =============================================================================

def genetic_cocktail_optimization(
    interaction_matrix: np.ndarray,
    k: int = 5,
    threshold: float = 0.5,
    receptor_classes: list[str] | None = None,
    population_size: int = 100,
    generations: int = 200,
    mutation_rate: float = 0.1,
    tournament_size: int = 5,
    random_state: int | None = None,
) -> tuple[list[int], float, float]:
    """
    Genetic algorithm for multi-objective cocktail optimization.

    Balances coverage, redundancy (depth), and receptor diversity.

    Args:
        interaction_matrix: Phage × Bacteria probability matrix
        k: Cocktail size
        threshold: Probability threshold
        receptor_classes: Receptor class for each phage
        population_size: GA population size
        generations: Number of generations
        mutation_rate: Mutation probability
        tournament_size: Tournament selection size
        random_state: Random seed

    Returns:
        Tuple of (selected_phages, coverage, fitness_score)
    """
    if random_state is not None:
        random.seed(random_state)
        np.random.seed(random_state)

    interaction_matrix = np.asarray(interaction_matrix)
    n_phages, n_strains = interaction_matrix.shape

    if n_phages < k:
        k = n_phages

    kills = interaction_matrix >= threshold

    # Receptor diversity setup
    receptor_classes = receptor_classes or ["unknown"] * n_phages
    unique_classes = set(receptor_classes)
    n_unique_classes = max(len(unique_classes), 1)

    def fitness(cocktail: list[int]) -> tuple[float, float, float, float]:
        """Calculate multi-objective fitness."""
        if not cocktail:
            return 0.0, 0.0, 0.0, 0.0

        # Coverage: fraction of bacteria killed by at least one phage
        covered = np.any(kills[cocktail], axis=0)
        coverage = np.mean(covered)

        # Depth/Redundancy: average number of phages killing each covered bacterium
        if np.any(covered):
            depths = np.sum(kills[cocktail], axis=0)[covered]
            redundancy = np.mean(depths) / k  # Normalize by cocktail size
        else:
            redundancy = 0.0

        # Diversity: fraction of unique receptor classes
        classes_used = set(receptor_classes[p] for p in cocktail)
        diversity = len(classes_used) / n_unique_classes

        # Combined fitness (weighted sum)
        combined = 0.6 * coverage + 0.25 * redundancy + 0.15 * diversity

        return combined, coverage, redundancy, diversity

    def create_individual() -> list[int]:
        """Create random cocktail."""
        return random.sample(range(n_phages), min(k, n_phages))

    def crossover(parent1: list[int], parent2: list[int]) -> list[int]:
        """Two-point crossover with repair."""
        if len(parent1) < 2:
            return parent1.copy()

        point = random.randint(1, len(parent1) - 1)
        child = list(parent1[:point])

        for p in parent2:
            if p not in child and len(child) < k:
                child.append(p)

        # Fill remaining slots randomly
        while len(child) < k:
            p = random.randint(0, n_phages - 1)
            if p not in child:
                child.append(p)

        return child

    def mutate(cocktail: list[int]) -> list[int]:
        """Random replacement mutation."""
        cocktail = cocktail.copy()
        if random.random() < mutation_rate and cocktail:
            idx = random.randint(0, len(cocktail) - 1)
            new_phage = random.randint(0, n_phages - 1)
            attempts = 0
            while new_phage in cocktail and attempts < 100:
                new_phage = random.randint(0, n_phages - 1)
                attempts += 1
            if new_phage not in cocktail:
                cocktail[idx] = new_phage
        return cocktail

    def tournament_select(population: list, fitness_scores: list) -> list[int]:
        """Tournament selection."""
        tournament = random.sample(list(zip(population, fitness_scores)), min(tournament_size, len(population)))
        winner = max(tournament, key=lambda x: x[1][0])
        return winner[0].copy()

    # Initialize population
    population = [create_individual() for _ in range(population_size)]

    # Evolution loop
    best_ever = None
    best_fitness = -1

    for gen in range(generations):
        # Evaluate fitness
        fitness_scores = [fitness(ind) for ind in population]

        # Track best
        for ind, fit in zip(population, fitness_scores):
            if fit[0] > best_fitness:
                best_fitness = fit[0]
                best_ever = ind.copy()

        # Selection and reproduction
        next_gen = []

        # Elitism: keep best individual
        best_idx = max(range(len(fitness_scores)), key=lambda i: fitness_scores[i][0])
        next_gen.append(population[best_idx].copy())

        # Generate rest of population
        while len(next_gen) < population_size:
            parent1 = tournament_select(population, fitness_scores)
            parent2 = tournament_select(population, fitness_scores)
            child = mutate(crossover(parent1, parent2))
            next_gen.append(child)

        population = next_gen

    # Return best solution
    if best_ever is None:
        best_ever = population[0]

    final_fitness = fitness(best_ever)
    return best_ever, final_fitness[1], final_fitness[0]


# =============================================================================
# Cocktail Optimizer Class
# =============================================================================

class CocktailOptimizer:
    """
    Main interface for phage cocktail optimization.

    Supports multiple optimization methods and integrates with the
    prediction pipeline for end-to-end cocktail design.
    """

    def __init__(self, config: CocktailConfig | None = None):
        """
        Initialize optimizer.

        Args:
            config: Optimization configuration
        """
        self.config = config or CocktailConfig()
        self.results: list[CocktailResult] = []

    def optimize(
        self,
        interaction_matrix: np.ndarray | pd.DataFrame,
        phage_ids: list[str] | None = None,
        bacteria_ids: list[str] | None = None,
        receptor_classes: list[str] | None = None,
        bacteria_weights: np.ndarray | None = None,
    ) -> CocktailResult:
        """
        Optimize cocktail selection.

        Args:
            interaction_matrix: Phage × Bacteria probability matrix
            phage_ids: Phage identifiers (optional)
            bacteria_ids: Bacteria identifiers (optional)
            receptor_classes: Receptor class for each phage (optional)
            bacteria_weights: Importance weight for each bacterium (optional)

        Returns:
            CocktailResult with optimization results
        """
        # Convert to numpy
        if isinstance(interaction_matrix, pd.DataFrame):
            if phage_ids is None:
                phage_ids = list(interaction_matrix.index)
            if bacteria_ids is None:
                bacteria_ids = list(interaction_matrix.columns)
            interaction_matrix = interaction_matrix.values

        interaction_matrix = np.asarray(interaction_matrix, dtype=np.float64)
        n_phages, n_bacteria = interaction_matrix.shape

        if phage_ids is None:
            phage_ids = [f"phage_{i}" for i in range(n_phages)]
        if bacteria_ids is None:
            bacteria_ids = [f"bacteria_{i}" for i in range(n_bacteria)]

        logger.info(f"Optimizing cocktail: {n_phages} phages, {n_bacteria} bacteria")

        # Select method
        method = self.config.method
        if method == "auto":
            # Use ILP for small problems, genetic for large
            if n_phages * n_bacteria < 50000:
                method = "ilp"
            else:
                method = "genetic"

        start_time = time.time()

        # Run optimization
        if method == "greedy":
            selected, coverage = greedy_cocktail_selection(
                interaction_matrix,
                k=self.config.max_phages,
                threshold=self.config.probability_threshold,
                weights=bacteria_weights,
            )
            fitness = coverage

        elif method == "ilp":
            selected, coverage = ilp_cocktail_optimization(
                interaction_matrix,
                k=self.config.max_phages,
                threshold=self.config.probability_threshold,
                min_coverage=self.config.min_coverage if self.config.min_coverage > 0 else None,
                receptor_classes=receptor_classes if self.config.use_receptor_diversity else None,
                min_receptor_classes=self.config.min_receptor_classes,
                diversity_weight=self.config.diversity_weight,
                time_limit=self.config.ilp_time_limit,
            )
            fitness = coverage

        elif method == "genetic":
            selected, coverage, fitness = genetic_cocktail_optimization(
                interaction_matrix,
                k=self.config.max_phages,
                threshold=self.config.probability_threshold,
                receptor_classes=receptor_classes,
                population_size=self.config.ga_population_size,
                generations=self.config.ga_generations,
                mutation_rate=self.config.ga_mutation_rate,
                tournament_size=self.config.ga_tournament_size,
                random_state=self.config.random_state,
            )

        else:
            raise ValueError(f"Unknown optimization method: {method}")

        elapsed = time.time() - start_time

        # Build result
        result = self._build_result(
            selected=selected,
            interaction_matrix=interaction_matrix,
            phage_ids=phage_ids,
            bacteria_ids=bacteria_ids,
            receptor_classes=receptor_classes,
            method=method,
            elapsed=elapsed,
            fitness=fitness,
        )

        self.results.append(result)
        logger.info(f"Optimization complete: {result.coverage:.1%} coverage in {elapsed:.2f}s")

        return result

    def _build_result(
        self,
        selected: list[int],
        interaction_matrix: np.ndarray,
        phage_ids: list[str],
        bacteria_ids: list[str],
        receptor_classes: list[str] | None,
        method: str,
        elapsed: float,
        fitness: float,
    ) -> CocktailResult:
        """Build CocktailResult from optimization output."""
        n_bacteria = interaction_matrix.shape[1]
        threshold = self.config.probability_threshold

        kills = interaction_matrix >= threshold

        # Coverage metrics
        if selected:
            covered_mask = np.any(kills[selected], axis=0)
            coverage_depths = np.sum(kills[selected], axis=0)
        else:
            covered_mask = np.zeros(n_bacteria, dtype=bool)
            coverage_depths = np.zeros(n_bacteria)

        n_covered = int(np.sum(covered_mask))
        coverage = n_covered / n_bacteria if n_bacteria > 0 else 0

        # Depth metrics
        if n_covered > 0:
            depths_covered = coverage_depths[covered_mask]
            mean_depth = float(np.mean(depths_covered))
            min_depth = int(np.min(depths_covered))
            max_depth = int(np.max(depths_covered))
        else:
            mean_depth, min_depth, max_depth = 0.0, 0, 0

        # Receptor diversity
        if receptor_classes and selected:
            used_classes = sorted(set(receptor_classes[i] for i in selected))
        else:
            used_classes = []

        # Robustness: coverage if each phage fails
        coverage_without = []
        if len(selected) > 1:
            for i, p in enumerate(selected):
                remaining = [s for s in selected if s != p]
                cov_remaining = np.any(kills[remaining], axis=0)
                coverage_without.append(float(np.mean(cov_remaining)))
        elif len(selected) == 1:
            coverage_without = [0.0]

        min_cov_if_fail = min(coverage_without) if coverage_without else 0.0

        return CocktailResult(
            phage_indices=selected,
            phage_ids=[phage_ids[i] for i in selected],
            coverage=coverage,
            n_bacteria_covered=n_covered,
            n_bacteria_total=n_bacteria,
            mean_coverage_depth=mean_depth,
            min_coverage_depth=min_depth,
            max_coverage_depth=max_depth,
            n_receptor_classes=len(used_classes),
            receptor_classes=used_classes,
            coverage_without_each=coverage_without,
            min_coverage_if_one_fails=min_cov_if_fail,
            method=method,
            optimization_time=elapsed,
            fitness_score=fitness,
        )

    def compare_methods(
        self,
        interaction_matrix: np.ndarray | pd.DataFrame,
        phage_ids: list[str] | None = None,
        bacteria_ids: list[str] | None = None,
        receptor_classes: list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Compare all optimization methods.

        Args:
            interaction_matrix: Probability matrix
            phage_ids: Phage identifiers
            bacteria_ids: Bacteria identifiers
            receptor_classes: Receptor classes

        Returns:
            DataFrame comparing methods
        """
        methods = ["greedy", "ilp", "genetic"]
        results = []

        original_method = self.config.method

        for method in methods:
            logger.info(f"Running {method} optimization...")
            self.config.method = method

            try:
                result = self.optimize(
                    interaction_matrix,
                    phage_ids=phage_ids,
                    bacteria_ids=bacteria_ids,
                    receptor_classes=receptor_classes,
                )

                results.append({
                    "Method": method,
                    "Coverage": result.coverage,
                    "N Phages": len(result.phage_indices),
                    "Mean Depth": result.mean_coverage_depth,
                    "N Receptor Classes": result.n_receptor_classes,
                    "Min Coverage if Fail": result.min_coverage_if_one_fails,
                    "Time (s)": result.optimization_time,
                    "Fitness": result.fitness_score,
                })

            except Exception as e:
                logger.error(f"{method} failed: {e}")
                results.append({
                    "Method": method,
                    "Coverage": 0,
                    "N Phages": 0,
                    "Error": str(e),
                })

        self.config.method = original_method

        return pd.DataFrame(results)

    def optimize_from_predictions(
        self,
        predictions_path: Path | str,
        phage_features_path: Path | str | None = None,
    ) -> CocktailResult:
        """
        Optimize cocktail from prediction pipeline output.

        Args:
            predictions_path: Path to predictions CSV
            phage_features_path: Path to phage features (for receptor classes)

        Returns:
            CocktailResult
        """
        predictions_path = Path(predictions_path)

        # Load predictions
        predictions = pd.read_csv(predictions_path)

        # Pivot to matrix
        if "probability" in predictions.columns:
            prob_col = "probability"
        elif "prediction" in predictions.columns:
            prob_col = "prediction"
        else:
            raise ValueError("Predictions must have 'probability' or 'prediction' column")

        matrix = predictions.pivot(
            index="phage_id",
            columns="bacteria_id",
            values=prob_col,
        ).fillna(0)

        phage_ids = list(matrix.index)
        bacteria_ids = list(matrix.columns)

        # Load receptor classes if available
        receptor_classes = None
        if phage_features_path:
            phage_features_path = Path(phage_features_path)
            if phage_features_path.exists():
                features = pd.read_csv(phage_features_path)
                if "receptor_class" in features.columns:
                    receptor_map = dict(zip(features["phage_id"], features["receptor_class"]))
                    receptor_classes = [receptor_map.get(pid, "unknown") for pid in phage_ids]

        return self.optimize(
            matrix.values,
            phage_ids=phage_ids,
            bacteria_ids=bacteria_ids,
            receptor_classes=receptor_classes,
        )

    def save_result(
        self,
        result: CocktailResult,
        output_path: Path | str | None = None,
    ) -> Path:
        """
        Save optimization result to file.

        Args:
            result: CocktailResult to save
            output_path: Output path (auto-generated if None)

        Returns:
            Path to saved file
        """
        if output_path is None:
            self.config.output_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = self.config.output_dir / f"cocktail_{result.method}_{timestamp}.json"

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w") as f:
            json.dump(result.to_dict(), f, indent=2)

        logger.info(f"Result saved to {output_path}")
        return output_path

    @staticmethod
    def load_result(path: Path | str) -> CocktailResult:
        """Load CocktailResult from file."""
        with open(path) as f:
            data = json.load(f)
        return CocktailResult(**data)


# =============================================================================
# Evaluation Functions
# =============================================================================

def evaluate_cocktail(
    selected_phages: list[int],
    interaction_matrix: np.ndarray,
    threshold: float = 0.5,
    receptor_classes: list[str] | None = None,
) -> dict[str, float]:
    """
    Evaluate a cocktail's performance.

    Args:
        selected_phages: Indices of selected phages
        interaction_matrix: Probability matrix
        threshold: Infection probability threshold
        receptor_classes: Receptor class for each phage

    Returns:
        Dictionary of metrics
    """
    interaction_matrix = np.asarray(interaction_matrix)
    n_phages, n_bacteria = interaction_matrix.shape

    kills = interaction_matrix >= threshold

    if not selected_phages:
        return {
            "coverage": 0.0,
            "mean_depth": 0.0,
            "n_receptor_classes": 0,
            "robustness": 0.0,
        }

    # Coverage
    covered = np.any(kills[selected_phages], axis=0)
    coverage = np.mean(covered)

    # Depth
    depths = np.sum(kills[selected_phages], axis=0)
    mean_depth = np.mean(depths[covered]) if np.any(covered) else 0.0

    # Diversity
    if receptor_classes:
        n_classes = len(set(receptor_classes[i] for i in selected_phages))
    else:
        n_classes = 0

    # Robustness
    if len(selected_phages) > 1:
        min_cov = 1.0
        for p in selected_phages:
            remaining = [s for s in selected_phages if s != p]
            cov = np.mean(np.any(kills[remaining], axis=0))
            min_cov = min(min_cov, cov)
        robustness = min_cov
    else:
        robustness = 0.0

    return {
        "coverage": float(coverage),
        "mean_depth": float(mean_depth),
        "n_receptor_classes": n_classes,
        "robustness": float(robustness),
    }


def compare_cocktails(
    cocktails: list[list[int]],
    interaction_matrix: np.ndarray,
    names: list[str] | None = None,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """
    Compare multiple cocktail compositions.

    Args:
        cocktails: List of cocktails (each is list of phage indices)
        interaction_matrix: Probability matrix
        names: Names for each cocktail
        threshold: Infection threshold

    Returns:
        DataFrame comparing cocktails
    """
    if names is None:
        names = [f"Cocktail_{i+1}" for i in range(len(cocktails))]

    results = []
    for name, cocktail in zip(names, cocktails):
        metrics = evaluate_cocktail(cocktail, interaction_matrix, threshold)
        metrics["name"] = name
        metrics["n_phages"] = len(cocktail)
        results.append(metrics)

    return pd.DataFrame(results)


# =============================================================================
# CLI Entry Point
# =============================================================================

def main():
    """CLI entry point for cocktail optimization."""
    import argparse

    parser = argparse.ArgumentParser(description="PhaGenius Cocktail Optimization")

    parser.add_argument(
        "--predictions", "-p", type=Path, required=True,
        help="Path to predictions CSV from predict command",
    )
    parser.add_argument(
        "--method", "-m",
        choices=["greedy", "ilp", "genetic", "auto", "compare"],
        default="auto",
        help="Optimization method (default: auto)",
    )
    parser.add_argument(
        "--max-phages", "-k", type=int, default=5,
        help="Maximum phages in cocktail (default: 5)",
    )
    parser.add_argument(
        "--threshold", "-t", type=float, default=0.4,
        help="Probability threshold (default: 0.4)",
    )
    parser.add_argument(
        "--min-coverage", type=float, default=0.8,
        help="Minimum coverage requirement (default: 0.8)",
    )
    parser.add_argument(
        "--output", "-o", type=Path,
        help="Output file for results",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Verbose output",
    )

    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
    )

    # Configure optimizer
    config = CocktailConfig(
        method=args.method if args.method != "compare" else "auto",
        max_phages=args.max_phages,
        probability_threshold=args.threshold,
        min_coverage=args.min_coverage,
    )

    optimizer = CocktailOptimizer(config)

    # Run optimization
    if args.method == "compare":
        # Load predictions
        predictions = pd.read_csv(args.predictions)
        matrix = predictions.pivot(
            index="phage_id",
            columns="bacteria_id",
            values="probability" if "probability" in predictions.columns else "prediction",
        ).fillna(0)

        comparison = optimizer.compare_methods(matrix)
        print("\n" + comparison.to_string(index=False))

        if args.output:
            comparison.to_csv(args.output, index=False)
            print(f"\nComparison saved to {args.output}")

    else:
        result = optimizer.optimize_from_predictions(args.predictions)
        print(result.summary())

        if args.output:
            optimizer.save_result(result, args.output)


if __name__ == "__main__":
    main()
