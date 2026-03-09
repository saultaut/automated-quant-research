"""
Analyze whether validation RankIC / verdict category predicts OOS RankIC.
Uses data from QuantaAlphaLGBM rolling experiments (OOS 2023-2025).
Generates plots for the blog post.
"""
import json
import os
import glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

LGBM_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPERIMENTS = os.path.join(LGBM_BASE, "experiments")
PLOTS_DIR = os.path.join(LGBM_BASE, "plots")


def load_all_experiments():
    rows = []
    for rr in sorted(glob.glob(os.path.join(EXPERIMENTS, "rolling_*/rolling_report.json"))):
        try:
            r = json.load(open(rr))
            exp = os.path.basename(os.path.dirname(rr))
            for w in r.get("windows", r.get("per_window", [])):
                bm = w.get("best_model", w.get("best_factor", {}))
                vm = bm.get("val_metrics", {})
                oos = w.get("oos_metrics", {}).get("metrics", {})
                verdict = w.get("robustness_verdict", w.get("cv_verdict", "N/A"))

                cv_consist = None
                for robr in glob.glob(os.path.join(os.path.dirname(rr), "window_*", "robustness_report.json")):
                    try:
                        rob = json.load(open(robr))
                        cv_consist = rob.get("cv_consistency", {}).get("consistency_score")
                    except:
                        pass

                row = {
                    "exp": exp,
                    "oos_year": w.get("oos_year", w.get("oos_test_year")),
                    "val_rankic": vm.get("RankIC", bm.get("val_rankic")),
                    "val_sharpe": vm.get("sharpe", bm.get("val_sharpe")),
                    "val_net_sharpe": vm.get("net_sharpe", bm.get("val_net_sharpe")),
                    "oos_rankic": oos.get("RankIC"),
                    "oos_sharpe": oos.get("sharpe"),
                    "oos_net_sharpe": oos.get("net_sharpe"),
                    "oos_return": oos.get("net_annualized_return"),
                    "oos_max_dd": oos.get("max_drawdown"),
                    "verdict": verdict,
                    "cv_consistency": cv_consist,
                }
                if row["val_rankic"] is not None and row["oos_rankic"] is not None:
                    rows.append(row)
        except Exception as e:
            pass
    return rows


def run_analysis(rows):
    # Filter to OOS 2024 and 2025 only
    rows = [r for r in rows if r["oos_year"] in (2024, 2025)]
    print(f"Experiments with OOS 2024/2025: {len(rows)}")
    print(f"  OOS 2024: {sum(1 for r in rows if r['oos_year'] == 2024)}")
    print(f"  OOS 2025: {sum(1 for r in rows if r['oos_year'] == 2025)}")

    # --- Basic stats ---
    val_ric = np.array([r["val_rankic"] for r in rows])
    oos_ric = np.array([r["oos_rankic"] for r in rows])
    val_ns = np.array([r["val_net_sharpe"] for r in rows])
    oos_ns = np.array([r["oos_net_sharpe"] for r in rows])
    verdicts = [r["verdict"] for r in rows]
    cv_cons = np.array([r["cv_consistency"] if r["cv_consistency"] is not None else 0.5 for r in rows])

    print(f"\n{'='*60}")
    print("CORRELATIONS")
    print(f"{'='*60}")
    corr_ric, p_ric = stats.pearsonr(val_ric, oos_ric)
    corr_ns, p_ns = stats.pearsonr(val_ns, oos_ns)
    corr_spear_ric, p_spear = stats.spearmanr(val_ric, oos_ric)
    print(f"  Pearson  val_RankIC  vs oos_RankIC: r={corr_ric:+.3f}  p={p_ric:.4f}")
    print(f"  Spearman val_RankIC  vs oos_RankIC: r={corr_spear_ric:+.3f}  p={p_spear:.4f}")
    print(f"  Pearson  val_netSharpe vs oos_netSharpe: r={corr_ns:+.3f}  p={p_ns:.4f}")

    # --- OLS regressions ---
    print(f"\n{'='*60}")
    print("REGRESSIONS: oos_RankIC ~ predictors")
    print(f"{'='*60}")
    n = len(val_ric)

    def ols(X, y, labels):
        beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        yhat = X @ beta
        ss_res = np.sum((y - yhat)**2)
        ss_tot = np.sum((y - y.mean())**2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        k = X.shape[1]
        r2_adj = 1 - (1 - r2) * (n - 1) / (n - k) if n > k else r2
        se_resid = np.sqrt(ss_res / max(n - k, 1))
        try:
            XtX_inv = np.linalg.inv(X.T @ X)
            se_beta = se_resid * np.sqrt(np.diag(XtX_inv))
        except:
            se_beta = np.zeros(k)
        print(f"\n  N={n}, R2={r2:.4f}, adj-R2={r2_adj:.4f}")
        for i, lbl in enumerate(labels):
            t_s = beta[i] / se_beta[i] if se_beta[i] > 0 else 0
            p_v = 2 * (1 - stats.t.cdf(abs(t_s), df=max(n - k, 1)))
            sig = "***" if p_v < 0.001 else "**" if p_v < 0.01 else "*" if p_v < 0.05 else ""
            print(f"    {lbl:16s}: {beta[i]:+.6f}  (t={t_s:+.2f}, p={p_v:.3f}) {sig}")
        return beta, r2, r2_adj

    # Model 1: val_rankic only
    print("\n  Model 1: oos_RankIC ~ val_RankIC")
    X1 = np.column_stack([np.ones(n), val_ric])
    b1, r2_1, _ = ols(X1, oos_ric, ["intercept", "val_RankIC"])

    # Model 2: val_rankic + verdict dummies
    is_marginal = np.array([1 if v == "MARGINAL" else 0 for v in verdicts], dtype=float)
    is_unstable = np.array([1 if v in ("UNSTABLE", "N/A") else 0 for v in verdicts], dtype=float)
    print("\n  Model 2: oos_RankIC ~ val_RankIC + MARGINAL_dummy + UNSTABLE_dummy")
    X2 = np.column_stack([np.ones(n), val_ric, is_marginal, is_unstable])
    b2, r2_2, _ = ols(X2, oos_ric, ["intercept", "val_RankIC", "MARGINAL", "UNSTABLE"])

    # Model 3: val_rankic + cv_consistency
    print("\n  Model 3: oos_RankIC ~ val_RankIC + cv_consistency")
    X3 = np.column_stack([np.ones(n), val_ric, cv_cons])
    b3, r2_3, _ = ols(X3, oos_ric, ["intercept", "val_RankIC", "cv_consistency"])

    # Model 4: val_net_sharpe -> oos_net_sharpe
    print("\n  Model 4: oos_netSharpe ~ val_netSharpe")
    X4 = np.column_stack([np.ones(n), val_ns])
    b4, r2_4, _ = ols(X4, oos_ns, ["intercept", "val_netSharpe"])

    # --- Category breakdown ---
    print(f"\n{'='*60}")
    print("CATEGORY BREAKDOWN")
    print(f"{'='*60}")
    for cat in ["MARGINAL", "UNSTABLE"]:
        cat_rows = [r for r in rows if r["verdict"] == cat or (cat == "UNSTABLE" and r["verdict"] == "N/A")]
        if not cat_rows:
            continue
        v = np.array([r["val_rankic"] for r in cat_rows])
        o = np.array([r["oos_rankic"] for r in cat_rows])
        ons = np.array([r["oos_net_sharpe"] for r in cat_rows])
        oret = np.array([r["oos_return"] for r in cat_rows])
        print(f"\n  {cat} (n={len(cat_rows)}):")
        print(f"    Val RankIC:     mean={v.mean():.5f}  std={v.std():.5f}")
        print(f"    OOS RankIC:     mean={o.mean():.5f}  std={o.std():.5f}")
        print(f"    OOS net Sharpe: mean={ons.mean():.3f}  std={ons.std():.3f}")
        print(f"    OOS net return: mean={oret.mean():.1%}  std={oret.std():.1%}")
        print(f"    Frac OOS RankIC > 0:     {(o > 0).mean():.0%} ({(o > 0).sum()}/{len(o)})")
        print(f"    Frac OOS net Sharpe > 0: {(ons > 0).mean():.0%} ({(ons > 0).sum()}/{len(ons)})")

    # --- RankIC shrinkage ---
    print(f"\n{'='*60}")
    print("RANKIC SHRINKAGE: val -> OOS")
    print(f"{'='*60}")
    shrink = oos_ric / val_ric
    print(f"  Mean shrinkage ratio (OOS/val): {shrink.mean():.2f}")
    print(f"  Median shrinkage ratio:         {np.median(shrink):.2f}")
    print(f"  Mean val RankIC:  {val_ric.mean():.5f}")
    print(f"  Mean OOS RankIC:  {oos_ric.mean():.5f}")
    print(f"  Avg decay: {(1 - oos_ric.mean()/val_ric.mean())*100:.0f}%")

    # ========== PLOTS ==========
    os.makedirs(PLOTS_DIR, exist_ok=True)

    # Style
    plt.rcParams.update({
        'font.size': 11,
        'axes.titlesize': 13,
        'axes.labelsize': 11,
        'figure.facecolor': 'white',
        'axes.facecolor': '#f8f8f8',
        'axes.grid': True,
        'grid.alpha': 0.3,
    })

    # --- Plot 1: Val RankIC vs OOS RankIC scatter ---
    fig, ax = plt.subplots(figsize=(7, 5.5))

    colors = {'MARGINAL': '#2196F3', 'UNSTABLE': '#f44336', 'N/A': '#f44336'}
    markers = {2024: 'o', 2025: 's', 2023: '^'}

    for r in rows:
        c = colors.get(r['verdict'], '#999')
        m = markers.get(r['oos_year'], 'o')
        ax.scatter(r['val_rankic'], r['oos_rankic'], c=c, marker=m, s=80,
                   edgecolors='black', linewidth=0.5, zorder=3)

    # Regression line
    x_line = np.linspace(val_ric.min() * 0.9, val_ric.max() * 1.1, 50)
    y_line = b1[0] + b1[1] * x_line
    ax.plot(x_line, y_line, 'k--', alpha=0.6, linewidth=1.5,
            label=f'OLS: slope={b1[1]:.2f}, R$^2$={r2_1:.2f}')

    ax.axhline(0, color='gray', linewidth=0.8, linestyle='-')
    ax.axvline(0, color='gray', linewidth=0.8, linestyle='-')

    # Legend entries
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#2196F3', markersize=9, markeredgecolor='k', markeredgewidth=0.5, label='MARGINAL'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#f44336', markersize=9, markeredgecolor='k', markeredgewidth=0.5, label='UNSTABLE'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', markersize=9, markeredgecolor='k', markeredgewidth=0.5, label='OOS 2024'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='gray', markersize=9, markeredgecolor='k', markeredgewidth=0.5, label='OOS 2025'),
        Line2D([0], [0], color='k', linestyle='--', linewidth=1.5, label=f'OLS (R$^2$={r2_1:.2f})'),
    ]
    ax.legend(handles=legend_elements, loc='upper left', fontsize=9, framealpha=0.9)

    ax.set_xlabel('Validation RankIC')
    ax.set_ylabel('OOS RankIC')
    ax.set_title(f'Validation RankIC vs Out-of-Sample RankIC\n({len(rows)} experiments, OOS 2024-2025)')

    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, 'val_vs_oos_rankic.png'), dpi=150, bbox_inches='tight')
    print(f"\nSaved: plots/val_vs_oos_rankic.png")
    plt.close()

    # --- Plot 2: Val net Sharpe vs OOS net Sharpe (with verdict colors) ---
    fig, ax = plt.subplots(figsize=(7, 5.5))

    for r in rows:
        c = colors.get(r['verdict'], '#999')
        m = markers.get(r['oos_year'], 'o')
        ax.scatter(r['val_net_sharpe'], r['oos_net_sharpe'], c=c, marker=m, s=80,
                   edgecolors='black', linewidth=0.5, zorder=3)

    x_line = np.linspace(min(val_ns) - 0.2, max(val_ns) + 0.2, 50)
    y_line = b4[0] + b4[1] * x_line
    ax.plot(x_line, y_line, 'k--', alpha=0.6, linewidth=1.5)

    # Diagonal
    lim = max(abs(min(val_ns.min(), oos_ns.min())) + 0.5, max(val_ns.max(), oos_ns.max()) + 0.5)
    ax.plot([-3, 3], [-3, 3], color='gray', linewidth=0.8, linestyle=':', alpha=0.5, label='y = x')

    ax.axhline(0, color='gray', linewidth=0.8)
    ax.axvline(0, color='gray', linewidth=0.8)

    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#2196F3', markersize=9, markeredgecolor='k', markeredgewidth=0.5, label='MARGINAL'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#f44336', markersize=9, markeredgecolor='k', markeredgewidth=0.5, label='UNSTABLE'),
        Line2D([0], [0], color='k', linestyle='--', linewidth=1.5, label=f'OLS (R$^2$={r2_4:.2f})'),
        Line2D([0], [0], color='gray', linestyle=':', linewidth=0.8, label='y = x (no decay)'),
    ]
    ax.legend(handles=legend_elements, loc='upper left', fontsize=9, framealpha=0.9)

    ax.set_xlabel('Validation Net Sharpe')
    ax.set_ylabel('OOS Net Sharpe')
    ax.set_title(f'Validation vs OOS Net Sharpe\n({len(rows)} experiments, OOS 2024-2025)')

    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, 'val_vs_oos_net_sharpe.png'), dpi=150, bbox_inches='tight')
    print(f"Saved: plots/val_vs_oos_net_sharpe.png")
    plt.close()

    # --- Plot 3: Category bar chart ---
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))

    cats = ["MARGINAL", "UNSTABLE"]
    cat_data = {}
    for cat in cats:
        cr = [r for r in rows if r["verdict"] == cat or (cat == "UNSTABLE" and r["verdict"] == "N/A")]
        cat_data[cat] = cr

    cat_colors = {'MARGINAL': '#2196F3', 'UNSTABLE': '#f44336'}

    # 3a: Mean OOS RankIC by category
    ax = axes[0]
    means = [np.mean([r["oos_rankic"] for r in cat_data[c]]) for c in cats]
    stds = [np.std([r["oos_rankic"] for r in cat_data[c]]) for c in cats]
    bars = ax.bar(cats, means, yerr=stds, color=[cat_colors[c] for c in cats],
                  edgecolor='black', linewidth=0.5, capsize=5, alpha=0.8)
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_ylabel('OOS RankIC')
    ax.set_title('Mean OOS RankIC')
    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(i, m + s + 0.001, f'{m:.4f}', ha='center', va='bottom', fontsize=9)

    # 3b: Mean OOS net Sharpe
    ax = axes[1]
    means = [np.mean([r["oos_net_sharpe"] for r in cat_data[c]]) for c in cats]
    stds = [np.std([r["oos_net_sharpe"] for r in cat_data[c]]) for c in cats]
    bars = ax.bar(cats, means, yerr=stds, color=[cat_colors[c] for c in cats],
                  edgecolor='black', linewidth=0.5, capsize=5, alpha=0.8)
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_ylabel('OOS Net Sharpe')
    ax.set_title('Mean OOS Net Sharpe')
    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(i, m + s + 0.05, f'{m:.2f}', ha='center', va='bottom', fontsize=9)

    # 3c: Hit rates
    ax = axes[2]
    hit_ric = [np.mean([r["oos_rankic"] > 0 for r in cat_data[c]]) for c in cats]
    hit_ns = [np.mean([r["oos_net_sharpe"] > 0 for r in cat_data[c]]) for c in cats]
    x_pos = np.arange(len(cats))
    w = 0.35
    ax.bar(x_pos - w/2, hit_ric, w, color=[cat_colors[c] for c in cats],
           edgecolor='black', linewidth=0.5, alpha=0.8, label='RankIC > 0')
    ax.bar(x_pos + w/2, hit_ns, w, color=[cat_colors[c] for c in cats],
           edgecolor='black', linewidth=0.5, alpha=0.4, label='Net Sharpe > 0')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(cats)
    ax.set_ylabel('Fraction positive OOS')
    ax.set_title('OOS Hit Rates')
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=8)
    for i in range(len(cats)):
        ax.text(i - w/2, hit_ric[i] + 0.02, f'{hit_ric[i]:.0%}', ha='center', va='bottom', fontsize=8)
        ax.text(i + w/2, hit_ns[i] + 0.02, f'{hit_ns[i]:.0%}', ha='center', va='bottom', fontsize=8)

    fig.suptitle('OOS Performance by Robustness Verdict', fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, 'oos_by_verdict.png'), dpi=150, bbox_inches='tight')
    print(f"Saved: plots/oos_by_verdict.png")
    plt.close()

    # --- Plot 4: RankIC shrinkage ---
    fig, ax = plt.subplots(figsize=(7, 5))

    # Paired val vs OOS
    idx = np.arange(len(rows))
    sorted_idx = np.argsort([r["val_rankic"] for r in rows])[::-1]

    val_sorted = [rows[i]["val_rankic"] for i in sorted_idx]
    oos_sorted = [rows[i]["oos_rankic"] for i in sorted_idx]
    labels_sorted = [f"Run {j+1}" for j in range(len(rows))]
    verd_sorted = [rows[i]["verdict"] for i in sorted_idx]

    x = np.arange(len(rows))
    w = 0.35
    bars1 = ax.bar(x - w/2, val_sorted, w, color='#2196F3', edgecolor='black', linewidth=0.5, alpha=0.8, label='Validation RankIC')
    bars2 = ax.bar(x + w/2, oos_sorted, w, color='#FF9800', edgecolor='black', linewidth=0.5, alpha=0.8, label='OOS RankIC')

    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_sorted, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('RankIC')
    ax.set_title('Validation vs OOS RankIC by Experiment\n(sorted by validation RankIC, descending)')
    ax.legend(fontsize=9)

    # Add verdict annotations
    for i, v in enumerate(verd_sorted):
        label = 'M' if v == 'MARGINAL' else 'U'
        color = '#2196F3' if v == 'MARGINAL' else '#f44336'
        ax.text(i, -0.006, label, ha='center', va='top', fontsize=7, color=color, fontweight='bold')

    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, 'rankic_shrinkage.png'), dpi=150, bbox_inches='tight')
    print(f"Saved: plots/rankic_shrinkage.png")
    plt.close()

    # --- Summary table for blog ---
    print(f"\n{'='*60}")
    print("BLOG TABLE: All experiments")
    print(f"{'='*60}")
    print(f"| Run | OOS Year | Verdict | Val RankIC | OOS RankIC | Val Net Sharpe | OOS Net Sharpe | OOS Net Return |")
    print(f"|-----|----------|---------|-----------|-----------|---------------|---------------|---------------|")
    for i, r in enumerate(sorted(rows, key=lambda x: x['oos_year']), 1):
        v = r['verdict'] if r['verdict'] != 'N/A' else 'UNSTABLE'
        vb = f"**{v}**" if v == "MARGINAL" else v
        print(f"| {i} | {r['oos_year']} | {vb} | {r['val_rankic']:.4f} | {r['oos_rankic']:.4f} | {r['val_net_sharpe']:.2f} | {r['oos_net_sharpe']:.2f} | {r['oos_return']:.1%} |")

    # Overall summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"  N experiments:     {n}")
    print(f"  Val RankIC:        {val_ric.mean():.4f} +/- {val_ric.std():.4f}")
    print(f"  OOS RankIC:        {oos_ric.mean():.4f} +/- {oos_ric.std():.4f}")
    print(f"  Shrinkage:         {(1 - oos_ric.mean()/val_ric.mean())*100:.0f}%")
    print(f"  Corr(val, oos):    {corr_ric:.3f} (p={p_ric:.3f})")
    print(f"  Frac OOS RankIC>0: {(oos_ric > 0).mean():.0%}")
    print(f"  Frac OOS netS>0:   {(oos_ns > 0).mean():.0%}")

    marginal_rows = [r for r in rows if r['verdict'] == 'MARGINAL']
    unstable_rows = [r for r in rows if r['verdict'] in ('UNSTABLE', 'N/A')]
    m_oos = np.array([r['oos_rankic'] for r in marginal_rows])
    u_oos = np.array([r['oos_rankic'] for r in unstable_rows])
    if len(m_oos) > 1 and len(u_oos) > 1:
        t, p = stats.ttest_ind(m_oos, u_oos)
        print(f"\n  MARGINAL vs UNSTABLE OOS RankIC t-test: t={t:.2f}, p={p:.3f}")
        print(f"    MARGINAL mean OOS RankIC:  {m_oos.mean():.5f}")
        print(f"    UNSTABLE mean OOS RankIC:  {u_oos.mean():.5f}")


if __name__ == "__main__":
    os.chdir(LGBM_BASE)
    rows = load_all_experiments()
    run_analysis(rows)
