"""
Robustness tests for the best LightGBM model.

Evaluates the best model's validation predictions using:
  1. Permutation test — signal significance
  2. Deflated Sharpe Ratio — multiple testing adjustment
  3. Instrument subsample stability — signal breadth
  4. Factor decay curve — signal time structure
  5. CV consistency — fraction of CV folds with positive RankIC
  6. Temporal stability — signal consistency across time within validation
  7. Validation inflation — gap between val performance and CV performance
  8. RankICIR — consistency of daily information coefficient
  9. Feature stability (LOO) — leave-one-out feature test for fragility

Verdict (based on validation-period metrics):
  ROBUST:   cv_consistency >= 0.66 AND perm_p < 0.05
            AND subsample_stability > 0.5 AND val net_sharpe > 0.3
            AND val_inflation < 3.0
            AND min_cv_rankic > -0.01 AND RankICIR > 0.05
            AND temporal_stability > 0.5 AND no fragile features
            AND no instrument sign flips
            (deflated_sharpe is reported but not gating)
  MARGINAL: cv_consistency >= 0.5 AND perm_p < 0.10
  UNSTABLE: everything else

CLI:
    python3 robustness_tests.py --best-model best_model.json \
        --population population.json --data daily_pv.pkl \
        --val-start 2022-01-01 --val-end 2022-12-31 \
        [--embargo-days 21] [--n-perms 1000] [--skip-robustness] \
        --out robustness_report.json
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from run_backtest import _DEFAULT_LONG, _DEFAULT_SHORT, evaluate_factors


def _compute_ls_returns(
    pred_series: pd.Series,
    price_df: pd.DataFrame,
    top_n: int = _DEFAULT_LONG,
    bottom_n: int = _DEFAULT_SHORT,
) -> np.ndarray:
    """Compute daily long-short portfolio returns from predictions."""
    close = price_df["$close"].copy()
    fwd_return = close.groupby(level="instrument").pct_change().shift(-1)
    fwd_return.name = "fwd_return"

    merged = pd.concat([pred_series.rename("factor"), fwd_return], axis=1).dropna()
    dates = sorted(merged.index.get_level_values("datetime").unique())

    ls_returns = []
    for dt in dates:
        try:
            day_data = merged.loc[pd.IndexSlice[:, dt], :]
        except KeyError:
            continue
        if len(day_data) < top_n + bottom_n:
            continue
        ranked = day_data["factor"].sort_values()
        short_instr = ranked.index.get_level_values("instrument")[:bottom_n]
        long_instr = ranked.index.get_level_values("instrument")[-top_n:]
        long_ret = day_data.loc[
            day_data.index.get_level_values("instrument").isin(long_instr), "fwd_return"
        ].mean()
        short_ret = day_data.loc[
            day_data.index.get_level_values("instrument").isin(short_instr), "fwd_return"
        ].mean()
        ls_returns.append(long_ret - short_ret)

    return np.array(ls_returns)


def _cv_consistency(cv_metrics_path: str) -> dict:
    """Compute consistency from LightGBM CV folds (cv_metrics.json)."""
    if not os.path.exists(cv_metrics_path):
        return {"consistency_score": 0.0, "n_folds": 0, "positive_folds": 0,
                "per_fold_rank_ic": [], "mean_cv_rankic": 0.0, "min_cv_rankic": 0.0}

    with open(cv_metrics_path) as f:
        cv_results = json.load(f)

    if not cv_results:
        return {"consistency_score": 0.0, "n_folds": 0, "positive_folds": 0,
                "per_fold_rank_ic": [], "mean_cv_rankic": 0.0, "min_cv_rankic": 0.0}

    n_folds = len(cv_results)
    fold_rics = [fold.get("val_rank_ic", 0) for fold in cv_results]
    positive_folds = sum(1 for ric in fold_rics if ric > 0)
    consistency_score = positive_folds / n_folds if n_folds > 0 else 0.0

    return {
        "consistency_score": round(consistency_score, 4),
        "n_folds": n_folds,
        "positive_folds": positive_folds,
        "per_fold_rank_ic": [round(r, 6) for r in fold_rics],
        "mean_cv_rankic": round(float(np.mean(fold_rics)), 6) if fold_rics else 0.0,
        "min_cv_rankic": round(float(min(fold_rics)), 6) if fold_rics else 0.0,
    }


def _validation_inflation(val_rankic: float, cv_info: dict) -> dict:
    """
    Compute how much validation RankIC exceeds CV RankIC.

    High inflation (>3x) suggests the model was selected because it
    happened to fit the validation period, not because of a genuine signal.
    """
    mean_cv = cv_info.get("mean_cv_rankic", 0.0)
    # Use absolute values to handle sign correctly
    abs_val = abs(val_rankic)
    abs_cv = abs(mean_cv) if mean_cv != 0 else 0.0

    if abs_cv < 1e-6:
        ratio = float("inf") if abs_val > 1e-6 else 1.0
    else:
        ratio = abs_val / abs_cv

    return {
        "val_rankic": round(val_rankic, 6),
        "mean_cv_rankic": round(mean_cv, 6),
        "inflation_ratio": round(ratio, 4) if ratio != float("inf") else 999.0,
    }


def assign_verdict(
    cv_consistency: float,
    robustness: dict,
    val_net_sharpe: float,
    cv_info: dict | None = None,
    val_rankic: float = 0.0,
    val_rankicir: float = 0.0,
) -> str:
    """
    Assign verdict based on validation-period metrics.

    ROBUST:   cv_consistency >= 0.66 AND perm_p < 0.05
              AND subsample_stability > 0.5 AND val net_sharpe > 0.3
              AND val_inflation < 3.0 AND min_cv_rankic > -0.01
              AND RankICIR > 0.05 AND temporal_stability > 0.5
              AND no fragile features AND no instrument sign flips
    MARGINAL: cv_consistency >= 0.5 AND perm_p < 0.10
    UNSTABLE: everything else
    """
    perm_p = robustness.get("permutation_test", {}).get("p_value", 1.0)
    stability = robustness.get("subsample_stability", {}).get("stability_score", 0.0)
    dsr_p = robustness.get("deflated_sharpe", {}).get("p_value", 1.0)
    temporal = robustness.get("temporal_stability", {}).get("stability_score", 0.0)

    # Validation inflation ratio
    inflation = robustness.get("validation_inflation", {}).get("inflation_ratio", 999.0)

    # Min CV fold RankIC
    min_cv_rankic = cv_info.get("min_cv_rankic", 0.0) if cv_info else 0.0

    # Feature stability: no fragile features (removal drops RankIC >50%)
    fragile = robustness.get("feature_stability", {}).get("fragile_features", [])

    # Instrument LOO: no sign flips when any instrument is dropped from training
    inst_sign_flips = robustness.get("instrument_loo", {}).get("sign_flips", [])

    if (cv_consistency >= 0.66
            and perm_p < 0.05
            and stability > 0.5
            and val_net_sharpe > 0.3
            and inflation < 3.0
            and min_cv_rankic > -0.01
            and val_rankicir > 0.05
            and temporal > 0.5
            and len(fragile) == 0
            and len(inst_sign_flips) == 0):
        return "ROBUST"
    elif cv_consistency >= 0.5 and perm_p < 0.10:
        return "MARGINAL"
    else:
        return "UNSTABLE"


def run_robustness(
    best_model_path: str,
    population_path: str,
    data_path: str,
    val_start: str,
    val_end: str,
    embargo_days: int = 21,
    n_perms: int = 1000,
    skip_robustness: bool = False,
    train_start: str = "",
    train_end: str = "",
) -> dict:
    """Run robustness tests on the best LightGBM model's validation predictions."""

    # Load best model info
    with open(best_model_path) as f:
        best = json.load(f)

    if best.get("status") != "ok":
        print("No valid best model. Skipping robustness tests.")
        return {"status": "no_valid_model", "verdict": "UNSTABLE"}

    model_dir = best["model_dir"]
    model_id = best.get("id", "unknown")
    n_factors = best.get("n_factors", 0)

    # Load validation predictions
    val_pred_path = os.path.join(model_dir, "val_predictions.pkl")
    if not os.path.exists(val_pred_path):
        print(f"ERROR: val_predictions.pkl not found at {val_pred_path}")
        return {"status": "error", "message": "val_predictions.pkl not found", "verdict": "UNSTABLE"}

    pred_series = pd.read_pickle(val_pred_path)
    if isinstance(pred_series, pd.DataFrame):
        pred_series = pred_series.iloc[:, 0]
    pred_series = pred_series.dropna()
    pred_series.name = "prediction"

    if len(pred_series) == 0:
        print("ERROR: Empty prediction series")
        return {"status": "error", "message": "Empty predictions", "verdict": "UNSTABLE"}

    print(f"Best model ID={model_id}, {n_factors} factors, {len(pred_series)} prediction rows")

    # Load price data
    price_df = pd.read_pickle(data_path)

    # Count total individuals ever evaluated for deflated Sharpe
    # (not just survivors — selection removes losers from population.json)
    n_total_individuals = 1
    if os.path.exists(population_path):
        with open(population_path) as f:
            pop = json.load(f)
        # Prefer total_evaluated (tracks all individuals including removed ones)
        n_total_individuals = max(
            pop.get("total_evaluated",
                     len([i for i in pop["individuals"] if not i.get("failed", False)])),
            1,
        )
    print(f"Total individuals evaluated (for deflated Sharpe): {n_total_individuals}")

    # Evaluate val predictions to get baseline metrics
    pred_df = pred_series.to_frame("prediction")
    val_metrics = evaluate_factors(pred_df, price_df)
    val_net_sharpe = val_metrics.get("net_sharpe", 0.0)
    val_sharpe = val_metrics.get("sharpe", 0.0)
    val_rankic = val_metrics.get("RankIC", 0.0)
    val_rankicir = val_metrics.get("RankICIR", 0.0)
    print(f"Val metrics: RankIC={val_rankic:.4f}, RankICIR={val_rankicir:.4f}, "
          f"Sharpe={val_sharpe:.4f}, net_Sharpe={val_net_sharpe:.4f}")

    # CV consistency from training CV folds
    cv_metrics_path = os.path.join(model_dir, "cv_metrics.json")
    cv_info = _cv_consistency(cv_metrics_path)
    cv_consistency = cv_info["consistency_score"]
    print(f"CV consistency: {cv_consistency:.2f} "
          f"({cv_info['positive_folds']}/{cv_info['n_folds']} folds with positive RankIC)")
    print(f"  Mean CV RankIC: {cv_info['mean_cv_rankic']:.6f}, "
          f"Min CV RankIC: {cv_info['min_cv_rankic']:.6f}")

    # Run robustness tests
    robustness = {}
    if not skip_robustness:
        from permutation_test import permutation_test
        from deflated_sharpe import deflated_sharpe
        from subsample_test import instrument_subsample_stability
        from decay_analysis import factor_decay
        from temporal_stability import temporal_subsample_stability

        # 1. Permutation test
        print("\nRunning permutation test...")
        robustness["permutation_test"] = permutation_test(
            pred_series, price_df, n_perms=n_perms,
        )
        print(f"  p-value: {robustness['permutation_test']['p_value']:.4f}")

        # 2. Deflated Sharpe Ratio
        # Compute actual L/S returns for accurate skewness/kurtosis/n_obs
        ls_returns = _compute_ls_returns(pred_series, price_df)
        print("Computing deflated Sharpe ratio...")
        robustness["deflated_sharpe"] = deflated_sharpe(
            observed_sharpe=val_sharpe,
            n_trials=n_total_individuals,
            returns_series=ls_returns,
        )
        print(f"  DSR p-value: {robustness['deflated_sharpe']['p_value']:.4f} "
              f"(n_trials={n_total_individuals})")

        # 3. Instrument subsample stability
        print("Running instrument subsample test...")
        robustness["subsample_stability"] = instrument_subsample_stability(
            pred_series, price_df, n_splits=20,
        )
        # Remove per_split details to keep report compact
        if "per_split" in robustness["subsample_stability"]:
            n_splits = len(robustness["subsample_stability"]["per_split"])
            robustness["subsample_stability"]["n_splits_evaluated"] = n_splits
            del robustness["subsample_stability"]["per_split"]
        print(f"  Stability: {robustness['subsample_stability']['stability_score']:.4f}")

        # 4. Factor decay curve
        print("Computing prediction decay curve...")
        robustness["decay_analysis"] = factor_decay(pred_series, price_df)
        print(f"  Decay curve: {robustness['decay_analysis']['decay_curve']}")
        print(f"  Monotonic decay: {robustness['decay_analysis']['monotonic_decay']}")

        # 5. Temporal stability (NEW)
        print("Running temporal stability test...")
        robustness["temporal_stability"] = temporal_subsample_stability(
            pred_series, price_df, n_splits=10,
        )
        ts = robustness["temporal_stability"]
        print(f"  Temporal stability: {ts['stability_score']:.4f}")
        hs = ts.get("half_split", {})
        print(f"  Half-split: first={hs.get('first_half_rankic', 0):.6f}, "
              f"second={hs.get('second_half_rankic', 0):.6f}, "
              f"consistent={hs.get('consistent', False)}")

        # 6. Validation inflation (NEW)
        inflation_info = _validation_inflation(val_rankic, cv_info)
        robustness["validation_inflation"] = inflation_info
        print(f"  Validation inflation: {inflation_info['inflation_ratio']:.2f}x "
              f"(val={inflation_info['val_rankic']:.6f} vs cv={inflation_info['mean_cv_rankic']:.6f})")

        # 7. Leave-one-out feature stability (NEW)
        features_path = os.path.join(model_dir, "feature_matrix.pkl")
        if os.path.exists(features_path) and train_start and train_end:
            from feature_stability import leave_one_out_features
            print("\nRunning leave-one-out feature stability test...")
            loo_result = leave_one_out_features(
                model_dir=model_dir,
                features_path=features_path,
                data_path=data_path,
                train_start=train_start,
                train_end=train_end,
                val_start=val_start,
                val_end=val_end,
                embargo_days=embargo_days,
                baseline_rankic=val_rankic,
            )
            # Keep report compact: remove per-feature details
            loo_summary = {k: v for k, v in loo_result.items()
                          if k != "feature_contributions"}
            robustness["feature_stability"] = loo_summary
            print(f"  Feature stability score: {loo_summary.get('stability_score', 0):.4f}")
        # 8. Leave-one-instrument-out stability (NEW)
        if os.path.exists(features_path) and train_start and train_end:
            from instrument_loo import leave_one_instrument_out
            print("\nRunning leave-one-instrument-out test...")
            loo_inst_result = leave_one_instrument_out(
                model_dir=model_dir,
                features_path=features_path,
                data_path=data_path,
                train_start=train_start,
                train_end=train_end,
                val_start=val_start,
                val_end=val_end,
                embargo_days=embargo_days,
                baseline_rankic=val_rankic,
            )
            # Keep report compact: remove per-instrument details
            loo_inst_summary = {k: v for k, v in loo_inst_result.items()
                               if k != "instrument_results"}
            robustness["instrument_loo"] = loo_inst_summary
            print(f"  Instrument LOO stability: {loo_inst_summary.get('stability_score', 0):.4f}")
        else:
            if not os.path.exists(features_path):
                print("\n  Skipping LOO tests: feature_matrix.pkl not found")
            elif not train_start or not train_end:
                print("\n  Skipping LOO tests: --train-start/--train-end not provided")
    else:
        print("\nRobustness tests: SKIPPED")

    # Assign verdict
    verdict = assign_verdict(
        cv_consistency, robustness, val_net_sharpe,
        cv_info=cv_info, val_rankic=val_rankic, val_rankicir=val_rankicir,
    )
    print(f"\nVERDICT: {verdict}")

    # Print what failed if not ROBUST
    if verdict != "ROBUST" and not skip_robustness:
        _print_verdict_breakdown(
            cv_consistency, robustness, val_net_sharpe,
            cv_info, val_rankic, val_rankicir,
        )

    report = {
        "status": "ok",
        "metadata": {
            "best_model_path": best_model_path,
            "model_id": model_id,
            "model_dir": model_dir,
            "n_factors": n_factors,
            "n_prediction_rows": len(pred_series),
            "n_total_individuals": n_total_individuals,
            "embargo_days": embargo_days,
            "val_start": val_start,
            "val_end": val_end,
            "n_permutations": n_perms,
            "timestamp": datetime.now().isoformat(),
            "verdict_criteria": {
                "ROBUST": ("cv_consistency >= 0.66 AND perm_p < 0.05 "
                           "AND subsample_stability > 0.5 AND val_net_sharpe > 0.3 "
                           "AND val_inflation < 3.0 "
                           "AND min_cv_rankic > -0.01 AND RankICIR > 0.05 "
                           "AND temporal_stability > 0.5 "
                           "AND no fragile features AND no inst sign flips"),
                "MARGINAL": "cv_consistency >= 0.5 AND perm_p < 0.10",
                "UNSTABLE": "everything else",
            },
        },
        "val_metrics": val_metrics,
        "cv_consistency": cv_info,
        "robustness": robustness,
        "verdict": verdict,
    }

    return report


def _print_verdict_breakdown(
    cv_consistency: float,
    robustness: dict,
    val_net_sharpe: float,
    cv_info: dict,
    val_rankic: float,
    val_rankicir: float,
) -> None:
    """Print which ROBUST criteria passed/failed."""
    perm_p = robustness.get("permutation_test", {}).get("p_value", 1.0)
    stability = robustness.get("subsample_stability", {}).get("stability_score", 0.0)
    dsr_p = robustness.get("deflated_sharpe", {}).get("p_value", 1.0)
    temporal = robustness.get("temporal_stability", {}).get("stability_score", 0.0)
    inflation = robustness.get("validation_inflation", {}).get("inflation_ratio", 999.0)
    min_cv = cv_info.get("min_cv_rankic", 0.0)

    fragile = robustness.get("feature_stability", {}).get("fragile_features", [])
    concentration = robustness.get("feature_stability", {}).get("concentration", 0.0)
    inst_sign_flips = robustness.get("instrument_loo", {}).get("sign_flips", [])
    inst_pos_frac = robustness.get("instrument_loo", {}).get("positive_fraction", 0.0)

    checks = [
        ("cv_consistency >= 0.66", cv_consistency >= 0.66, f"{cv_consistency:.2f}"),
        ("perm_p < 0.05", perm_p < 0.05, f"{perm_p:.4f}"),
        ("subsample_stability > 0.5", stability > 0.5, f"{stability:.4f}"),
        ("val_net_sharpe > 0.3", val_net_sharpe > 0.3, f"{val_net_sharpe:.4f}"),
        ("dsr_p < 0.10 (info only)", dsr_p < 0.10, f"{dsr_p:.4f}"),
        ("val_inflation < 3.0", inflation < 3.0, f"{inflation:.2f}x"),
        ("min_cv_rankic > -0.01", min_cv > -0.01, f"{min_cv:.6f}"),
        ("RankICIR > 0.05", val_rankicir > 0.05, f"{val_rankicir:.4f}"),
        ("temporal_stability > 0.5", temporal > 0.5, f"{temporal:.4f}"),
        ("no fragile features", len(fragile) == 0,
         f"{len(fragile)} fragile, concentration={concentration:.1%}"),
        ("no instrument sign flips", len(inst_sign_flips) == 0,
         f"{len(inst_sign_flips)} flips, pos_frac={inst_pos_frac:.0%}"),
    ]

    print("\n  ROBUST criteria breakdown:")
    for name, passed, value in checks:
        status = "PASS" if passed else "FAIL"
        print(f"    [{status}] {name} (actual: {value})")


def main():
    parser = argparse.ArgumentParser(
        description="Robustness tests for best LightGBM model")
    parser.add_argument("--best-model", required=True,
                        help="Path to best_model.json")
    parser.add_argument("--population", required=True,
                        help="Path to population.json")
    parser.add_argument("--data", required=True,
                        help="Path to daily_pv.pkl")
    parser.add_argument("--val-start", required=True,
                        help="Validation start date (YYYY-MM-DD)")
    parser.add_argument("--val-end", required=True,
                        help="Validation end date (YYYY-MM-DD)")
    parser.add_argument("--embargo-days", type=int, default=21,
                        help="Embargo days (default: 21)")
    parser.add_argument("--n-perms", type=int, default=1000,
                        help="Permutation test iterations (default: 1000)")
    parser.add_argument("--skip-robustness", action="store_true",
                        help="Skip robustness tests (faster, for debugging)")
    parser.add_argument("--train-start", default="",
                        help="Train start date (YYYY-MM-DD), needed for feature stability test")
    parser.add_argument("--train-end", default="",
                        help="Train end date (YYYY-MM-DD), needed for feature stability test")
    parser.add_argument("--out", required=True,
                        help="Output robustness_report.json path")
    args = parser.parse_args()

    report = run_robustness(
        best_model_path=args.best_model,
        population_path=args.population,
        data_path=args.data,
        val_start=args.val_start,
        val_end=args.val_end,
        embargo_days=args.embargo_days,
        n_perms=args.n_perms,
        skip_robustness=args.skip_robustness,
        train_start=args.train_start,
        train_end=args.train_end,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nRobustness report written to {args.out}")

    # Print summary
    print(f"\n{'='*60}")
    print(f"ROBUSTNESS SUMMARY")
    print(f"{'='*60}")
    print(f"Model ID: {report.get('metadata', {}).get('model_id', 'N/A')}")
    print(f"Verdict: {report.get('verdict', 'N/A')}")
    cv = report.get("cv_consistency", {})
    print(f"  CV consistency: {cv.get('consistency_score', 0):.2f} "
          f"({cv.get('positive_folds', 0)}/{cv.get('n_folds', 0)} folds)")
    print(f"  Mean CV RankIC: {cv.get('mean_cv_rankic', 0):.6f}")
    print(f"  Min CV RankIC: {cv.get('min_cv_rankic', 0):.6f}")
    vm = report.get("val_metrics", {})
    print(f"  Val RankIC: {vm.get('RankIC', 0):.4f}")
    print(f"  Val RankICIR: {vm.get('RankICIR', 0):.4f}")
    print(f"  Val net Sharpe: {vm.get('net_sharpe', 0):.4f}")
    rob = report.get("robustness", {})
    if rob.get("permutation_test"):
        print(f"  Permutation p: {rob['permutation_test']['p_value']:.4f}")
    if rob.get("subsample_stability"):
        print(f"  Subsample stability: {rob['subsample_stability']['stability_score']:.4f}")
    if rob.get("deflated_sharpe"):
        print(f"  Deflated Sharpe p: {rob['deflated_sharpe']['p_value']:.4f}")
    if rob.get("temporal_stability"):
        print(f"  Temporal stability: {rob['temporal_stability']['stability_score']:.4f}")
    if rob.get("validation_inflation"):
        print(f"  Val inflation: {rob['validation_inflation']['inflation_ratio']:.2f}x")
    if rob.get("feature_stability"):
        fs = rob["feature_stability"]
        print(f"  Feature stability: {fs['stability_score']:.4f} "
              f"(fragile={fs.get('fragile_features', [])}, "
              f"concentration={fs.get('concentration', 0):.1%})")
    if rob.get("instrument_loo"):
        il = rob["instrument_loo"]
        print(f"  Instrument LOO: stability={il['stability_score']:.4f}, "
              f"sign_flips={il.get('sign_flips', [])}, "
              f"pos_frac={il.get('positive_fraction', 0):.0%}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
