"""
Select best model from population by shrinkage-adjusted RankIC.

Instead of raw validation RankIC (which rewards overfitting to the val period),
uses a blended score: 50% val RankIC + 50% mean CV RankIC. This shrinks
the selection criterion toward the model's cross-validated performance,
reducing the reward for validation-period luck.

CLI: python3 select_best_model.py --population population.json --out best_model.json
"""

import argparse
import json
import os
import sys

import numpy as np


def _shrunk_fitness(ind: dict, shrinkage: float = 0.5) -> tuple:
    """
    Compute shrinkage-adjusted fitness for model selection.

    Blends val RankIC with mean CV RankIC to reduce validation overfitting.
    shrinkage=0.5 means equal weight to val and CV performance.
    """
    val_rankic = ind.get("val_metrics", {}).get("RankIC", 0)
    val_sharpe = ind.get("val_metrics", {}).get("sharpe", 0)

    # Get CV fold RankICs from train_summary or cv_metrics
    cv_metrics_path = os.path.join(ind.get("model_dir", ""), "cv_metrics.json")
    mean_cv_rankic = val_rankic  # fallback: no shrinkage if CV unavailable

    if os.path.exists(cv_metrics_path):
        with open(cv_metrics_path) as f:
            cv_results = json.load(f)
        if cv_results:
            fold_rics = [fold.get("val_rank_ic", 0) for fold in cv_results]
            mean_cv_rankic = float(np.mean(fold_rics))

    # Blended RankIC: shrink val toward CV mean
    blended_rankic = (1 - shrinkage) * val_rankic + shrinkage * mean_cv_rankic

    return (blended_rankic, val_sharpe)


def select_best(pop_path: str, out_path: str) -> None:
    with open(pop_path) as f:
        pop = json.load(f)

    viable = [ind for ind in pop["individuals"] if not ind.get("failed", False)]

    if not viable:
        result = {"status": "no_viable_individuals", "id": None}
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
        print("No viable individuals in population")
        return

    # Sort by shrinkage-adjusted (blended RankIC, val Sharpe)
    viable.sort(key=_shrunk_fitness, reverse=True)

    best = viable[0]
    fitness = _shrunk_fitness(best)

    result = {
        "status": "ok",
        "id": best["id"],
        "generation": best["generation"],
        "phase": best["phase"],
        "factors": best["factors"],
        "val_metrics": best["val_metrics"],
        "feature_importances": best["feature_importances"],
        "model_dir": best["model_dir"],
        "parent_ids": best["parent_ids"],
        "n_factors": len(best["factors"]),
    }

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    vm = best["val_metrics"]
    print(f"Best model: ID={best['id']}, gen={best['generation']}, phase={best['phase']}")
    print(f"  Val RankIC={vm.get('RankIC', 0):.4f}, Sharpe={vm.get('sharpe', 0):.4f}")
    print(f"  Blended RankIC={fitness[0]:.4f} (50% val + 50% CV mean)")
    print(f"  Factors: {len(best['factors'])}")
    print(f"  Model dir: {best['model_dir']}")
    print(f"Written to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Select best model from population")
    parser.add_argument("--population", required=True, help="Path to population.json")
    parser.add_argument("--out", required=True, help="Output best_model.json path")
    args = parser.parse_args()

    select_best(args.population, args.out)


if __name__ == "__main__":
    main()
