"""
Population manager for LightGBM factor-set individuals.

Commands:
  --init <pop_path>                         Initialize empty population
  --add <pop_path> --individual-dir DIR     Add individual from directory
  --get-best <pop_path>                     Print best individual JSON
  --get-parents <pop_path> --n N            Print top N parents for evolution
  --select-survivors <pop_path> --keep K    Keep top K, remove rest
  --leaderboard <pop_path>                  Print ranked leaderboard

Individual directory must contain:
  - factors.json: list of factor dicts [{name, expression, category, description}, ...]
  - val_metrics.json: {RankIC, sharpe, ...}
  - feature_importances.json: {factor_name: importance}
  - train_summary.json: training metadata
  Optionally: model.pkl, cv_metrics.json
"""

import argparse
import json
import os
import sys
import uuid
from typing import Optional


def _load_population(pop_path: str) -> dict:
    if not os.path.exists(pop_path):
        return {"individuals": [], "next_id": 1}
    with open(pop_path) as f:
        return json.load(f)


def _save_population(pop_path: str, pop: dict) -> None:
    os.makedirs(os.path.dirname(pop_path) or ".", exist_ok=True)
    with open(pop_path, "w") as f:
        json.dump(pop, f, indent=2)


def _fitness(individual: dict) -> tuple:
    """Sort key: (val_RankIC, val_sharpe). Higher is better."""
    val = individual.get("val_metrics", {})
    return (val.get("RankIC", 0), val.get("sharpe", 0))


def init_population(pop_path: str) -> None:
    pop = {"individuals": [], "next_id": 1, "total_evaluated": 0}
    _save_population(pop_path, pop)
    print(f"Initialized empty population at {pop_path}")


def add_individual(pop_path: str, individual_dir: str,
                   generation: int = 0, phase: str = "initial",
                   parent_ids: list = None) -> None:
    pop = _load_population(pop_path)

    # Load required files
    factors_path = os.path.join(individual_dir, "factors.json")
    val_metrics_path = os.path.join(individual_dir, "val_metrics.json")
    importances_path = os.path.join(individual_dir, "feature_importances.json")
    train_summary_path = os.path.join(individual_dir, "train_summary.json")

    factors = []
    if os.path.exists(factors_path):
        with open(factors_path) as f:
            factors = json.load(f)

    val_metrics = {}
    if os.path.exists(val_metrics_path):
        with open(val_metrics_path) as f:
            val_metrics = json.load(f)

    feature_importances = {}
    if os.path.exists(importances_path):
        with open(importances_path) as f:
            feature_importances = json.load(f)

    train_summary = {}
    if os.path.exists(train_summary_path):
        with open(train_summary_path) as f:
            train_summary = json.load(f)

    # Check for failure
    is_failed = train_summary.get("error") is not None or len(factors) == 0

    ind_id = pop["next_id"]
    pop["next_id"] = ind_id + 1

    individual = {
        "id": ind_id,
        "generation": generation,
        "phase": phase,
        "factors": factors,
        "val_metrics": val_metrics,
        "feature_importances": feature_importances,
        "train_summary": train_summary,
        "model_dir": os.path.abspath(individual_dir),
        "parent_ids": parent_ids or [],
        "failed": is_failed,
    }

    pop["individuals"].append(individual)
    pop["total_evaluated"] = pop.get("total_evaluated", 0) + 1
    _save_population(pop_path, pop)

    rank_ic = val_metrics.get("RankIC", 0)
    sharpe = val_metrics.get("sharpe", 0)
    status = "FAILED" if is_failed else "OK"
    print(f"Added individual #{ind_id} ({status}): RankIC={rank_ic:.4f}, Sharpe={sharpe:.4f}, "
          f"n_factors={len(factors)}, gen={generation}, phase={phase}")


def get_best(pop_path: str) -> Optional[dict]:
    pop = _load_population(pop_path)
    viable = [ind for ind in pop["individuals"] if not ind.get("failed", False)]
    if not viable:
        print("{}")
        return None
    best = max(viable, key=_fitness)
    print(json.dumps(best, indent=2))
    return best


def get_parents(pop_path: str, n: int = 4) -> list:
    pop = _load_population(pop_path)
    viable = [ind for ind in pop["individuals"] if not ind.get("failed", False)]
    viable.sort(key=_fitness, reverse=True)
    parents = viable[:n]

    # Output: for each parent, include factors + importances + metrics (Claude needs these)
    output = []
    for p in parents:
        output.append({
            "id": p["id"],
            "generation": p["generation"],
            "phase": p["phase"],
            "factors": p["factors"],
            "val_metrics": p["val_metrics"],
            "feature_importances": p["feature_importances"],
            "parent_ids": p["parent_ids"],
        })

    print(json.dumps(output, indent=2))
    return output


def select_survivors(pop_path: str, keep: int = 6) -> None:
    pop = _load_population(pop_path)
    viable = [ind for ind in pop["individuals"] if not ind.get("failed", False)]
    failed = [ind for ind in pop["individuals"] if ind.get("failed", False)]

    viable.sort(key=_fitness, reverse=True)
    survivors = viable[:keep]

    removed_count = len(pop["individuals"]) - len(survivors)
    pop["individuals"] = survivors
    _save_population(pop_path, pop)

    print(f"Selection: kept {len(survivors)}, removed {removed_count} "
          f"(viable={len(viable)}, failed={len(failed)})")

    if len(survivors) < 2:
        print("WARNING: Population collapsed to <2 viable individuals!")


def leaderboard(pop_path: str) -> None:
    pop = _load_population(pop_path)
    viable = [ind for ind in pop["individuals"] if not ind.get("failed", False)]
    viable.sort(key=_fitness, reverse=True)

    print(f"\n{'Rank':>4} {'ID':>4} {'Gen':>4} {'Phase':>10} {'RankIC':>8} {'Sharpe':>8} {'#Factors':>8}")
    print("-" * 56)
    for rank, ind in enumerate(viable, 1):
        vm = ind.get("val_metrics", {})
        print(f"{rank:>4} {ind['id']:>4} {ind['generation']:>4} {ind['phase']:>10} "
              f"{vm.get('RankIC', 0):>8.4f} {vm.get('sharpe', 0):>8.4f} {len(ind['factors']):>8}")
    print()


def main():
    parser = argparse.ArgumentParser(description="Population manager for LightGBM individuals")
    parser.add_argument("--init", metavar="POP_PATH", help="Initialize empty population")
    parser.add_argument("--add", metavar="POP_PATH", help="Add individual to population")
    parser.add_argument("--individual-dir", help="Directory of individual to add")
    parser.add_argument("--generation", type=int, default=0, help="Generation number")
    parser.add_argument("--phase", default="initial", help="Phase: initial, mutation, crossover")
    parser.add_argument("--parent-ids", default="", help="Comma-separated parent IDs")
    parser.add_argument("--get-best", metavar="POP_PATH", help="Print best individual")
    parser.add_argument("--get-parents", metavar="POP_PATH", help="Print top N parents")
    parser.add_argument("--n", type=int, default=4, help="Number of parents to return")
    parser.add_argument("--select-survivors", metavar="POP_PATH", help="Keep top K individuals")
    parser.add_argument("--keep", type=int, default=6, help="Number of survivors to keep")
    parser.add_argument("--leaderboard", metavar="POP_PATH", help="Print ranked leaderboard")
    args = parser.parse_args()

    if args.init:
        init_population(args.init)
    elif args.add:
        parent_ids = [int(x) for x in args.parent_ids.split(",") if x.strip()] if args.parent_ids else []
        add_individual(args.add, args.individual_dir,
                       generation=args.generation, phase=args.phase,
                       parent_ids=parent_ids)
    elif args.get_best:
        get_best(args.get_best)
    elif args.get_parents:
        get_parents(args.get_parents, n=args.n)
    elif args.select_survivors:
        select_survivors(args.select_survivors, keep=args.keep)
    elif args.leaderboard:
        leaderboard(args.leaderboard)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
