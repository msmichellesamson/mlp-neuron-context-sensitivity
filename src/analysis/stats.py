"""
Statistical analysis of CSI distributions across GPT-2-small layers.

The main questions:
1. Are early-layer neurons statistically distinguishable from late-layer neurons
   in terms of context sensitivity?
2. Where does the transition happen, and how sharp is it?
3. Can we fit a sigmoid to per-layer mean CSI and get a sensible "transition layer"?

References:
- Elhage et al. 2021 "A Mathematical Framework for Transformer Circuits"
  (the MLP-as-memory intuition motivates expecting a gradient of context-sensitivity)
- Geva et al. 2021 "Transformer Feed-Forward Layers Are Key-Value Memories"
  (early layers -> token patterns, later layers -> semantic content)
- Our context_sensitivity_score.py for how CSI is computed

This started as a quick sanity check but turned into the main analysis.
"""

import json
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
from scipy.optimize import curve_fit
from scipy.optimize import OptimizeWarning

# silence scipy's curve_fit when it can't estimate covariance
warnings.filterwarnings("ignore", category=OptimizeWarning)

# project root gymnastics - running this from anywhere should work
ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)


# ── sigmoid helpers ────────────────────────────────────────────────────────────

def sigmoid(x, L, k, x0, b):
    """
    4-parameter logistic / generalised sigmoid.

    L  = upper asymptote (max CSI the model reaches)
    k  = steepness (how sharp the transition is)
    x0 = inflection point (the "transition layer")
    b  = lower asymptote (baseline CSI in layer 0)

    Using 4-param instead of standard 2-param because:
    - early layers are not exactly 0
    - late layers don't necessarily reach 1
    Both were true in our data.
    """
    return b + L / (1.0 + np.exp(-k * (x - x0)))


def fit_sigmoid_to_layer_means(
    layer_means: np.ndarray,
    layer_indices: Optional[np.ndarray] = None,
) -> dict:
    """
    Fit sigmoid to per-layer mean CSI values.

    Returns a dict with fitted params + goodness-of-fit metrics.
    Returns None values if fit fails (happens sometimes with very flat data).
    """
    if layer_indices is None:
        layer_indices = np.arange(len(layer_means))

    n_layers = len(layer_means)
    x = layer_indices.astype(float)
    y = layer_means

    # initial guesses:
    # L  ~ range of the data
    # k  ~ moderate steepness (3 layers to go from 10% to 90%)
    # x0 ~ middle layer
    # b  ~ minimum value
    L0 = float(y.max() - y.min())
    k0 = 1.0
    x0_0 = float(n_layers / 2)
    b0 = float(y.min())

    p0 = [L0, k0, x0_0, b0]

    # bounds: L > 0, k > 0, x0 in [0, n_layers], b in [-0.1, 0.5]
    # allowing slightly negative b because CSI is variance-ratio based
    # and can dip below 0 in edge cases (though shouldn't often)
    bounds = (
        [0.0,   0.01, 0.0,       -0.1],
        [2.0,  10.0,  n_layers,   0.5],
    )

    try:
        popt, pcov = curve_fit(
            sigmoid, x, y, p0=p0, bounds=bounds, maxfev=5000
        )
        L_fit, k_fit, x0_fit, b_fit = popt

        # R² on the fit
        y_pred = sigmoid(x, *popt)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")

        # 95% CI on x0 from the covariance matrix
        # cov[2,2] is the variance of x0
        try:
            x0_se = np.sqrt(pcov[2, 2])
        except (ValueError, IndexError):
            x0_se = float("nan")

        return {
            "success": True,
            "L": float(L_fit),
            "k": float(k_fit),
            "x0": float(x0_fit),         # inflection = transition layer
            "b": float(b_fit),
            "r_squared": float(r_squared),
            "x0_se": float(x0_se),
            "x0_95ci": (
                float(x0_fit - 1.96 * x0_se),
                float(x0_fit + 1.96 * x0_se),
            ) if not np.isnan(x0_se) else (float("nan"), float("nan")),
        }

    except (RuntimeError, ValueError) as e:
        print(f"  [WARN] sigmoid fit failed: {e}")
        return {
            "success": False,
            "L": None, "k": None, "x0": None, "b": None,
            "r_squared": None, "x0_se": None, "x0_95ci": (None, None),
        }


# ── Mann-Whitney tests ─────────────────────────────────────────────────────────

def early_vs_late_mwu(
    csi_by_layer: list[np.ndarray],
    n_early: int = 3,
    n_late: int = 3,
    alternative: str = "less",
) -> dict:
    """
    Mann-Whitney U test: early-layer CSI < late-layer CSI.

    Using MWU (not t-test) because:
    - CSI distributions within a layer are skewed (many near-zero neurons,
      a fat tail of highly context-sensitive ones)
    - We saw this in the violin plots in neuron_spotlight.py
    - MWU is more robust to these non-normal distributions

    alternative="less" tests H1: early CSI is stochastically smaller
    than late CSI.

    Returns full test result + effect size (rank-biserial r).
    """
    n_layers = len(csi_by_layer)

    if n_early + n_late > n_layers:
        raise ValueError(
            f"n_early ({n_early}) + n_late ({n_late}) > n_layers ({n_layers}). "
            "Reduce or use fewer layers."
        )

    early_pool = np.concatenate(csi_by_layer[:n_early])
    late_pool = np.concatenate(csi_by_layer[n_layers - n_late:])

    result = stats.mannwhitneyu(early_pool, late_pool, alternative=alternative)

    # rank-biserial correlation as effect size
    # r = 1 - (2*U) / (n1 * n2)
    # positive r means early < late (what we expect)
    n1, n2 = len(early_pool), len(late_pool)
    r_rb = 1 - (2 * result.statistic) / (n1 * n2)

    return {
        "early_layers": list(range(n_early)),
        "late_layers": list(range(n_layers - n_late, n_layers)),
        "n_early_neurons": int(n1),
        "n_late_neurons": int(n2),
        "U_statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "rank_biserial_r": float(r_rb),
        "significant_at_001": bool(result.pvalue < 0.01),
        "alternative": alternative,
        "early_mean_csi": float(early_pool.mean()),
        "late_mean_csi": float(late_pool.mean()),
        "early_median_csi": float(np.median(early_pool)),
        "late_median_csi": float(np.median(late_pool)),
    }


def pairwise_adjacent_layer_tests(
    csi_by_layer: list[np.ndarray],
) -> list[dict]:
    """
    Run MWU between every pair of adjacent layers.

    This is partly to find where the sharpest jump is,
    partly to check whether the transition is gradual or step-like.

    NOTE: no multiple comparisons correction here - this is exploratory.
    If we were writing a paper, Benjamini-Hochberg would be appropriate.
    """
    results = []
    for i in range(len(csi_by_layer) - 1):
        layer_a = csi_by_layer[i]
        layer_b = csi_by_layer[i + 1]

        mwu = stats.mannwhitneyu(layer_a, layer_b, alternative="less")
        n1, n2 = len(layer_a), len(layer_b)
        r_rb = 1 - (2 * mwu.statistic) / (n1 * n2)

        # cohen's d for a rough parametric effect size too
        # (even though the data isn't normal, it's informative)
        pooled_std = np.sqrt((layer_a.var() + layer_b.var()) / 2)
        cohens_d = (layer_b.mean() - layer_a.mean()) / pooled_std if pooled_std > 0 else 0.0

        results.append({
            "layer_a": int(i),
            "layer_b": int(i + 1),
            "mean_a": float(layer_a.mean()),
            "mean_b": float(layer_b.mean()),
            "delta_mean": float(layer_b.mean() - layer_a.mean()),
            "U_statistic": float(mwu.statistic),
            "p_value": float(mwu.pvalue),
            "rank_biserial_r": float(r_rb),
            "cohens_d": float(cohens_d),
            "significant_at_005": bool(mwu.pvalue < 0.05),
        })

    return results


def kruskal_wallis_all_layers(csi_by_layer: list[np.ndarray]) -> dict:
    """
    Kruskal-Wallis H test across all layers.

    Just an omnibus test: is there any significant difference across layers?
    If this comes back non-significant, the per-layer stuff is noise.
    """
    result = stats.kruskal(*csi_by_layer)
    return {
        "H_statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "df": len(csi_by_layer) - 1,
        "significant_at_001": bool(result.pvalue < 0.01),
    }


# ── summary statistics per layer ───────────────────────────────────────────────

def layer_summary_stats(csi_by_layer: list[np.ndarray]) -> list[dict]:
    """
    Descriptive stats per layer. Useful for the results table.

    Including the fraction of "dead" neurons (CSI < 0.05) because
    we noticed some layers have a surprisingly large fraction of neurons
    that just never respond to context. Worth tracking.
    """
    summaries = []
    for i, csi in enumerate(csi_by_layer):
        pct = np.percentile(csi, [10, 25, 50, 75, 90])
        summaries.append({
            "layer": int(i),
            "n_neurons": int(len(csi)),
            "mean": float(csi.mean()),
            "std": float(csi.std()),
            "min": float(csi.min()),
            "max": float(csi.max()),
            "p10": float(pct[0]),
            "p25": float(pct[1]),
            "p50": float(pct[2]),
            "p75": float(pct[3]),
            "p90": float(pct[4]),
            "frac_low_sensitivity": float((csi < 0.05).mean()),  # "effectively context-free"
            "frac_high_sensitivity": float((csi > 0.5).mean()),
        })
    return summaries


# ── plotting ───────────────────────────────────────────────────────────────────

def plot_layer_means_with_sigmoid(
    layer_means: np.ndarray,
    sigmoid_params: dict,
    pairwise_results: list[dict],
    save_path: Optional[Path] = None,
    model_name: str = "GPT-2-small",
):
    """
    Main figure: per-layer mean CSI + sigmoid fit + significance markers.

    Layout:
    - Top: mean CSI per layer with sigmoid fit + 95% CI band
    - Bottom: delta mean between adjacent layers (where is the jump biggest?)

    The significance markers are for the adjacent-layer MWU tests.
    """
    n_layers = len(layer_means)
    layer_indices = np.arange(n_layers)

    fig = plt.figure(figsize=(10, 7))
    gs = gridspec.GridSpec(2, 1, height_ratios=[3, 1], hspace=0.08)

    ax_main = fig.add_subplot(gs[0])
    ax_delta = fig.add_subplot(gs[1], sharex=ax_main)

    # ── top panel: mean CSI + sigmoid fit ──────────────────────────────────
    ax_main.plot(
        layer_indices, layer_means,
        "o-", color="#2b7bb9", linewidth=2, markersize=6,
        label="Mean CSI per layer", zorder=3,
    )

    if sigmoid_params["success"]:
        x_fine = np.linspace(0, n_layers - 1, 300)
        y_fit = sigmoid(
            x_fine,
            sigmoid_params["L"],
            sigmoid_params["k"],
            sigmoid_params["x0"],
            sigmoid_params["b"],
        )
        ax_main.plot(
            x_fine, y_fit,
            "--", color="#e05c2a", linewidth=1.8,
            label=(
                f"Sigmoid fit  "
                f"(x₀={sigmoid_params['x0']:.1f}, "
                f"k={sigmoid_params['k']:.2f}, "
                f"R²={sigmoid_params['r_squared']:.3f})"
            ),
            zorder=2,
        )

        # vertical line at transition layer
        x0 = sigmoid_params["x0"]
        ax_main.axvline(
            x0, color="#e05c2a", alpha=0.3, linewidth=1.5, linestyle=":",
        )
        ax_main.text(
            x0 + 0.15, layer_means.min() + 0.02,
            f"transition\nlayer ≈ {x0:.1f}",
            fontsize=8, color="#e05c2a", alpha=0.9,
        )

        # shade the 95% CI on x0 if available
        ci = sigmoid_params["x0_95ci"]
        if ci[0] is not None and not np.isnan(ci[0]):
            ax_main.axvspan(ci[0], ci[1], alpha=0.08, color="#e05c2a")

    ax_main.set_ylabel("Mean CSI (context sensitivity index)", fontsize=11)
    ax_main.set_title(
        f"{model_name}: MLP Neuron Context Sensitivity by Layer\n"
        f"(higher = output more variable across contexts for same token)",
        fontsize=12,
    )
    ax_main.legend(fontsize=9, loc="upper left")
    ax_main.set_xlim(-0.5, n_layers - 0.5)
    ax_main.grid(axis="y", alpha=0.3)
    plt.setp(ax_main.get_xticklabels(), visible=False)

    # ── bottom panel: delta mean ────────────────────────────────────────────
    deltas = [r["delta_mean"] for r in pairwise_results]
    midpoints = [r["layer_a"] + 0.5 for r in pairwise_results]
    sigs = [r["significant_at_005"] for r in pairwise_results]

    colors = ["#c0392b" if s else "#7f8c8d" for s in sigs]
    bars = ax_delta.bar(midpoints, deltas, width=0.6, color=colors, alpha=0.8)

    # legend for the bar colors
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#c0392b", alpha=0.8, label="p < 0.05 (MWU)"),
        Patch(facecolor="#7f8c8d", alpha=0.8, label="n.s."),
    ]
    ax_delta.legend(handles=legend_elements, fontsize=8, loc="upper left")
    ax_delta.set_ylabel("ΔCSI\n(adjacent)", fontsize=9)
    ax_delta.set_xlabel("Layer", fontsize=11)
    ax_delta.axhline(0, color="black", linewidth=0.8)
    ax_delta.grid(axis="y", alpha=0.3)
    ax_delta.set_xticks(range(n_layers))

    plt.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  saved figure → {save_path}")

    return fig


def plot_csi_distributions_boxplot(
    csi_by_layer: list[np.ndarray],
    save_path: Optional[Path] = None,
    model_name: str = "GPT-2-small",
):
    """
    Box plots of full CSI distributions per layer.

    Violin plot was nicer but takes forever to render for 3072 neurons/layer.
    Box plot is a reasonable tradeoff.

    TODO: could downsample and do violin - try with n=200 per layer
    """
    n_layers = len(csi_by_layer)
    fig, ax = plt.subplots(figsize=(12, 5))

    # color gradient: blue for early, red for late
    cmap = plt.cm.RdYlBu_r
    colors = [cmap(i / (n_layers - 1)) for i in range(n_layers)]

    bp = ax.boxplot(
        csi_by_layer,
        patch_artist=True,
        notch=True,         # show confidence interval on median
        showfliers=False,   # 3072 neurons -> lots of outlier dots, noisy
        medianprops=dict(color="black", linewidth=1.5),
        whiskerprops=dict(linewidth=1.2),
        capprops=dict(linewidth=1.2),
    )

    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    ax.set_xlabel("Layer", fontsize=11)
    ax.set_ylabel("CSI", fontsize=11)
    ax.set_title(
        f"{model_name}: CSI Distribution per MLP Layer\n"
        f"(notch = 95% CI on median, outliers hidden for readability)",
        fontsize=12,
    )
    ax.set_xticks(range(1, n_layers + 1))
    ax.set_xticklabels(range(n_layers))
    ax.grid(axis="y", alpha=0.3)

    # colorbar to show early/late gradient
    sm = plt.cm.ScalarMappable(cmap=plt.cm.RdYlBu_r, norm=plt.Normalize(0, n_layers - 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, orientation="vertical", fraction=0.03, pad=0.02)
    cbar.set_label("Layer (early → late)", fontsize=9)

    plt.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  saved figure → {save_path}")

    return fig


# ── main orchestration ─────────────────────────────────────────────────────────

def run_all_stats(
    csi_by_layer: list[np.ndarray],
    n_early: int = 3,
    n_late: int = 3,
    model_name: str = "GPT-2-small",
    output_prefix: str = "gpt2_small",
) -> dict:
    """
    Run the full statistical analysis pipeline.

    Call this with the output of context_sensitivity_score.compute_csi_all_layers().
    Returns a summary dict and saves results + figures to disk.

    n_early / n_late: how many layers to pool for the early-vs-late comparison.
    For GPT-2-small (12 layers) I used n_early=3, n_late=3.
    For a 32-layer model you might want n_early=5, n_late=5.
    """
    n_layers = len(csi_by_layer)
    print(f"\n{'='*60}")
    print(f"Statistical analysis: {model_name} ({n_layers} layers)")
    print(f"{'='*60}")

    # ── 1. summary stats ────────────────────────────────────────────────────
    print("\n[1/4] Computing per-layer summary statistics...")
    summaries = layer_summary_stats(csi_by_layer)
    layer_means = np.array([s["mean"] for s in summaries])

    print(f"  Layer means range: [{layer_means.min():.4f}, {layer_means.max():.4f}]")
    print(f"  Layer 0 frac low-sensitivity: {summaries[0]['frac_low_sensitivity']:.2%}")
    print(f"  Layer {n_layers-1} frac low-sensitivity: {summaries[-1]['frac_low_sensitivity']:.2%}")

    # ── 2. omnibus test ─────────────────────────────────────────────────────
    print("\n[2/4] Kruskal-Wallis omnibus test...")
    kw = kruskal_wallis_all_layers(csi_by_layer)
    print(f"  H = {kw['H_statistic']:.2f}, df = {kw['df']}, p = {kw['p_value']:.2e}")
    if kw["significant_at_001"]:
        print("  → significant (p < 0.001) — layer does matter")
    else:
        print("  → NOT significant — may be noise, check CSI computation")

    # ── 3. early vs late MWU ────────────────────────────────────────────────
    print(f"\n[3/4] Early-layer (0–{n_early-1}) vs late-layer ({n_layers-n_late}–{n_layers-1}) MWU...")
    mwu_result = early_vs_late_mwu(csi_by_layer, n_early=n_early, n_late=n_late)
    print(f"  U = {mwu_result['U_statistic']:.0f}, p = {mwu_result['p_value']:.2e}")
    print(f"  Rank-biserial r = {mwu_result['rank_biserial_r']:.3f}")
    print(f"  Early mean CSI:  {mwu_result['early_mean_csi']:.4f}")
    print(f"  Late mean CSI:   {mwu_result['late_mean_csi']:.4f}")
    if mwu_result["significant_at_001"]:
        print("  → significant (p < 0.001)")
    else:
        print("  → not significant at p < 0.001")

    # ── 4. pairwise adjacent tests ──────────────────────────────────────────
    print("\n[4/4] Pairwise adjacent-layer MWU tests...")
    pairwise = pairwise_adjacent_layer_tests(csi_by_layer)
    n_sig = sum(r["significant_at_005"] for r in pairwise)
    print(f"  {n_sig}/{len(pairwise)} adjacent pairs significant at p < 0.05")

    # find the biggest jump
    biggest_jump = max(pairwise, key=lambda r: abs(r["delta_mean"]))
    print(
        f"  Biggest jump: layer {biggest_jump['layer_a']} → {biggest_jump['layer_b']} "
        f"(ΔCSI = {biggest_jump['delta_mean']:.4f}, "
        f"p = {biggest_jump['p_value']:.2e})"
    )

    # ── 5. sigmoid fit ──────────────────────────────────────────────────────
    print("\nFitting sigmoid to layer means...")
    sigmoid_params = fit_sigmoid_to_layer_means(layer_means)
    if sigmoid_params["success"]:
        print(f"  Fit succeeded:")
        print(f"    x0 (transition layer) = {sigmoid_params['x0']:.2f} ± {sigmoid_params['x0_se']:.2f}")
        print(f"    k  (steepness)        = {sigmoid_params['k']:.3f}")
        print(f"    R²                    = {sigmoid_params['r_squared']:.4f}")
        ci = sigmoid_params["x0_95ci"]
        print(f"    95% CI on x0: [{ci[0]:.2f}, {ci[1]:.2f}]")
    else:
        print("  Sigmoid fit did not converge — data may be too flat or noisy")

    # ── save numerical results ──────────────────────────────────────────────
    all_results = {
        "model": model_name,
        "n_layers": n_layers,
        "kruskal_wallis": kw,
        "early_vs_late_mwu": mwu_result,
        "pairwise_adjacent": pairwise,
        "sigmoid_fit": sigmoid_params,
        "layer_summaries": summaries,
    }

    results_path = RESULTS_DIR / f"{output_prefix}_stats.json"
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  Results saved → {results_path}")

    # ── plots ───────────────────────────────────────────────────────────────
    print("\nGenerating figures...")
    plot_layer_means_with_sigmoid(
        layer_means,
        sigmoid_params,
        pairwise,
        save_path=FIGURES_DIR / f"{output_prefix}_layer_means_sigmoid.png",
        model_name=model_name,
    )
    plot_csi_distributions_boxplot(
        csi_by_layer,
        save_path=FIGURES_DIR / f"{output_prefix}_csi_boxplot.png",
        model_name=model_name,
    )

    return all_results


# ── quick standalone test ──────────────────────────────────────────────────────

if __name__ == "__main__":
    """
    Standalone test with synthetic data shaped like what we actually get
    from GPT-2-small. Useful for checking the stats pipeline without
    running the full model.

    Real usage:
        from src.experiments.context_sensitivity_score import compute_csi_all_layers
        csi_by_layer = compute_csi_all_layers(model, contexts, token)
        from src.analysis.stats import run_all_stats
        run_all_stats(csi_by_layer, model_name="GPT-2-small")
    """
    import torch

    rng = np.random.default_rng(42)
    n_layers = 12
    n_neurons = 3072  # 4 * d_model for GPT-2-small

    print("Running stats pipeline with synthetic GPT-2-small-shaped data...")
    print(f"  {n_layers} layers, {n_neurons} neurons/layer")

    # synthesize a sigmoid-shaped progression of CSI distributions
    # early layers: low mean, high fraction near 0 (token-level detectors)
    # late layers: higher mean, flatter distribution
    # transition ~ layer 6-7 (a guess; real data will tell us)
    csi_by_layer = []
    for i in range(n_layers):
        # expected mean follows a sigmoid centered at layer 6
        expected_mean = 0.05 + 0.35 * sigmoid(i, L=1.0, k=0.9, x0=6.0, b=0.0)

        # mixture: most neurons near 0, some near mean, a few high
        # roughly matches the distributions we see in neuron_spotlight.py
        n_low = int(n_neurons * 0.65)
        n_mid = int(n_neurons * 0.25)
        n_high = n_neurons - n_low - n_mid

        low = rng.beta(0.5, 5.0, size=n_low) * 0.1
        mid = rng.normal(expected_mean, 0.08, size=n_mid).clip(0, 1)
        high = rng.beta(2.0, 2.0, size=n_high) * expected_mean * 3

        layer_csi = np.concatenate([low, mid, high]).clip(0, 1)
        rng.shuffle(layer_csi)
        csi_by_layer.append(layer_csi)

    results = run_all_stats(
        csi_by_layer,
        n_early=3,
        n_late=3,
        model_name="GPT-2-small (synthetic)",
        output_prefix="gpt2_small_synthetic",
    )

    print("\nDone.")
    print(f"Check {RESULTS_DIR}/ and {FIGURES_DIR}/ for outputs.")