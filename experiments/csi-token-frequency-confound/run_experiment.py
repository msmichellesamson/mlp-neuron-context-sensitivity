"""Experiment: Is CSI confounded by token frequency?

This script investigates whether the Context Sensitivity Index (CSI) computed
in results/csi_matrix.npy is partly explained by a token-frequency confound.
The worry: low-CSI "context-free" neurons may just be neurons that specialize
on very frequent tokens (punctuation, 'the', 'of'), which naturally have less
contextual variance to explain. If that is the case, the early/late layer gap
in CSI may shrink once we stratify by preferred-token frequency.

Method (summary):
  1. Load results/csi_matrix.npy (shape: n_layers x n_neurons).
  2. For each neuron, find its top max-activating token over a 2k-sample
     WikiText-103 slice (same seed as sample_contexts.py -> seed=42).
  3. Compute unigram log-frequency of that preferred token.
  4. Spearman rho(log_freq, CSI) per layer and overall.
  5. Mann-Whitney U early-vs-late with and without frequency stratification;
     compare rank-biserial effect sizes.

Outputs:
  experiments/csi-token-frequency-confound/results.json
  experiments/csi-token-frequency-confound/freq_vs_csi.png
  experiments/csi-token-frequency-confound/findings.md  (written by a
      separate step; this script only guarantees the first two artifacts
      plus the data this findings file needs.)

Run from repo root:
  python experiments/csi-token-frequency-confound/run.py
"""

import json
import os
import sys
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr, mannwhitneyu
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

SLUG = "csi-token-frequency-confound"
OUT_DIR = Path("experiments") / SLUG
CSI_PATH = Path("results") / "csi_matrix.npy"
MODEL_NAME = "gpt2"  # same base model assumed by sibling experiments
N_SAMPLES = 2000
CTX_LEN = 128
BATCH_SIZE = 16


def log(msg):
    print(msg, flush=True)


def load_csi():
    if not CSI_PATH.exists():
        raise FileNotFoundError(
            f"Expected {CSI_PATH} (produced by earlier csi step). "
            "Run the CSI computation first."
        )
    csi = np.load(CSI_PATH)
    if csi.ndim != 2:
        raise ValueError(f"csi_matrix.npy should be 2D (layers x neurons), got {csi.shape}")
    return csi


def get_contexts():
    from datasets import load_dataset
    log("[step 1/5] loading wikitext-103 slice (streaming)...")
    ds = load_dataset("wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
    texts = []
    for row in ds:
        t = row["text"].strip()
        if len(t) < 200:
            continue
        texts.append(t)
        if len(texts) >= N_SAMPLES * 3:
            break
    rng = random.Random(SEED)
    rng.shuffle(texts)
    texts = texts[:N_SAMPLES]
    log(f"  collected {len(texts)} contexts")
    return texts


def compute_max_tokens_and_freqs(csi_shape, contexts):
    """For each (layer, neuron) find the single token id that produces the
    maximum post-activation value across the sampled contexts. Also return
    a unigram count table over the processed tokens.

    Returns:
        max_tok_ids: np.ndarray int shape (n_layers, n_neurons)
        token_counts: Counter[int]
    """
    from transformer_lens import HookedTransformer

    log("[step 2/5] loading model (CPU)...")
    model = HookedTransformer.from_pretrained(MODEL_NAME)
    model.to("cpu")
    model.eval()

    n_layers, n_neurons = csi_shape
    # We assume csi_matrix was computed over the same n_layers/n_neurons as
    # model.cfg.n_layers / model.cfg.d_mlp. Sanity check.
    if n_layers != model.cfg.n_layers or n_neurons != model.cfg.d_mlp:
        log(
            f"  WARNING: csi shape {csi_shape} does not match model "
            f"({model.cfg.n_layers} x {model.cfg.d_mlp}). Proceeding with min dims."
        )
        n_layers = min(n_layers, model.cfg.n_layers)
        n_neurons = min(n_neurons, model.cfg.d_mlp)

    hook_names = [f"blocks.{l}.mlp.hook_post" for l in range(n_layers)]

    # Running max tracker per (layer, neuron): value and corresponding token id.
    max_vals = [torch.full((n_neurons,), -float("inf")) for _ in range(n_layers)]
    max_toks = [torch.zeros(n_neurons, dtype=torch.long) for _ in range(n_layers)]
    token_counts = Counter()

    log(f"[step 3/5] running model over {len(contexts)} contexts, ctx_len={CTX_LEN}...")
    with torch.no_grad():
        for b_start in range(0, len(contexts), BATCH_SIZE):
            batch = contexts[b_start:b_start + BATCH_SIZE]
            tokens = model.to_tokens(batch, prepend_bos=True)
            if tokens.shape[1] > CTX_LEN:
                tokens = tokens[:, :CTX_LEN]
            # Count unigram occurrences over the processed slice.
            flat_tok = tokens.flatten().tolist()
            token_counts.update(flat_tok)

            _, cache = model.run_with_cache(
                tokens,
                names_filter=lambda n: n in hook_names,
                return_type=None,
            )

            for l in range(n_layers):
                acts = cache[hook_names[l]]  # (B, T, d_mlp)
                acts = acts[..., :n_neurons]
                B, T, D = acts.shape
                flat = acts.reshape(B * T, D)  # (B*T, D)
                tok_ids = tokens.reshape(B * T)  # (B*T,)
                # Per-neuron argmax over the (B*T) axis
                batch_max_vals, batch_max_idx = flat.max(dim=0)  # (D,)
                batch_max_toks = tok_ids[batch_max_idx]  # (D,)
                # Merge with running max
                improved = batch_max_vals > max_vals[l]
                max_vals[l] = torch.where(improved, batch_max_vals, max_vals[l])
                max_toks[l] = torch.where(improved, batch_max_toks, max_toks[l])

            del cache
            if (b_start // BATCH_SIZE) % 10 == 0:
                done = min(b_start + BATCH_SIZE, len(contexts))
                log(f"  processed {done}/{len(contexts)} contexts")

    max_tok_ids = np.stack([t.cpu().numpy() for t in max_toks], axis=0)
    return max_tok_ids, token_counts, model


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    log("[step 0/5] loading CSI matrix...")
    csi = load_csi()
    n_layers_csi, n_neurons_csi = csi.shape
    log(f"  csi shape: {csi.shape}")

    contexts = get_contexts()
    max_tok_ids, token_counts, model = compute_max_tokens_and_freqs(csi.shape, contexts)

    n_layers, n_neurons = max_tok_ids.shape
    csi = csi[:n_layers, :n_neurons]

    total_tokens = sum(token_counts.values())
    log(f"  total tokens processed: {total_tokens}")

    # Smoothed log frequency (add-one smoothing to avoid log(0))
    log("[step 4/5] computing per-neuron log frequencies and correlations...")
    log_freq = np.zeros_like(max_tok_ids, dtype=np.float64)
    for l in range(n_layers):
        for n in range(n_neurons):
            tid = int(max_tok_ids[l, n])
            c = token_counts.get(tid, 0)
            log_freq[l, n] = math.log((c + 1) / (total_tokens + len(token_counts)))

    # Per-layer Spearman
    per_layer_rho = []
    per_layer_p = []
    for l in range(n_layers):
        rho, p = spearmanr(log_freq[l], csi[l])
        per_layer_rho.append(float(rho) if rho == rho else 0.0)
        per_layer_p.append(float(p) if p == p else 1.0)

    overall_rho, overall_p = spearmanr(log_freq.flatten(), csi.flatten())
    log(f"  overall Spearman rho(log_freq, CSI) = {overall_rho:.4f} (p={overall_p:.2e})")

    # Early vs late split (first third vs last third of layers)
    early_cut = n_layers // 3
    late_cut = n_layers - (n_layers // 3)
    early_mask = np.zeros(n_layers, dtype=bool)
    late_mask = np.zeros(n_layers, dtype=bool)
    early_mask[:early_cut] = True
    late_mask[late_cut:] = True

    early_csi = csi[early_mask].flatten()
    late_csi = csi[late_mask].flatten()
    early_lf = log_freq[early_mask].flatten()
    late_lf = log_freq[late_mask].flatten()

    def rank_biserial(u, n1, n2):
        return 1.0 - (2.0 * u) / (n1 * n2)

    u_unstrat, p_unstrat = mannwhitneyu(early_csi, late_csi, alternative="two-sided")
    rb_unstrat = rank_biserial(u_unstrat, len(early_csi), len(late_csi))
    log(
        f"  unstratified early-vs-late: U={u_unstrat:.1f}, p={p_unstrat:.2e}, "
        f"rank-biserial={rb_unstrat:.4f}"
    )

    # Frequency stratification: bucket all neurons by log_freq quantile,
    # then within each bucket subsample early/late to equal counts and
    # concatenate.
    N_BUCKETS = 10
    all_lf = log_freq.flatten()
    # Combine early+late for bucket edges so buckets are shared.
    combined_lf = np.concatenate([early_lf, late_lf])
    edges = np.quantile(combined_lf, np.linspace(0, 1, N_BUCKETS + 1))
    edges[0] -= 1e-9
    edges[-1] += 1e-9

    rng = np.random.default_rng(SEED)
    early_stratified = []
    late_stratified = []
    for b in range(N_BUCKETS):
        lo, hi = edges[b], edges[b + 1]
        e_idx = np.where((early_lf >= lo) & (early_lf < hi))[0]
        l_idx = np.where((late_lf >= lo) & (late_lf < hi))[0]
        k = min(len(e_idx), len(l_idx))
        if k == 0:
            continue
        e_pick = rng.choice(e_idx, size=k, replace=False)
        l_pick = rng.choice(l_idx, size=k, replace=False)
        early_stratified.append(early_csi[e_pick])
        late_stratified.append(late_csi[l_pick])

    early_strat = np.concatenate(early_stratified) if early_stratified else np.array([])
    late_strat = np.concatenate(late_stratified) if late_stratified else np.array([])

    if len(early_strat) > 0 and len(late_strat) > 0:
        u_strat, p_strat = mannwhitneyu(early_strat, late_strat, alternative="two-sided")
        rb_strat = rank_biserial(u_strat, len(early_strat), len(late_strat))
    else:
        u_strat, p_strat, rb_strat = float("nan"), float("nan"), float("nan")

    log(
        f"  stratified early-vs-late: U={u_strat:.1f}, p={p_strat:.2e}, "
        f"rank-biserial={rb_strat:.4f} "
        f"(n_each={len(early_strat)})"
    )

    # Decode a few example low-CSI neurons' preferred tokens for the findings doc.
    tokenizer = model.tokenizer
    flat_csi = csi.flatten()
    flat_toks = max_tok_ids.flatten()
    bottom_idx = np.argsort(flat_csi)[:15]
    bottom_examples = []
    for i in bottom_idx:
        layer = int(i // n_neurons)
        neuron = int(i % n_neurons)
        tid = int(flat_toks[i])
        try:
            tok_str = tokenizer.decode([tid])
        except Exception:
            tok_str = f"<id={tid}>"
        bottom_examples.append({
            "layer": layer,
            "neuron": neuron,
            "csi": float(flat_csi[i]),
            "preferred_token": tok_str,
            "token_count": int(token_counts.get(tid, 0)),
        })

    # Plot
    log("[step 5/5] writing artifacts...")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Scatter overall
    sample_idx = np.random.default_rng(SEED).choice(
        len(flat_csi), size=min(5000, len(flat_csi)), replace=False
    )
    axes[0].scatter(
        log_freq.flatten()[sample_idx],
        flat_csi[sample_idx],
        s=4, alpha=0.3,
    )
    axes[0].set_xlabel("log unigram freq of preferred token")
    axes[0].set_ylabel("CSI")
    axes[0].set_title(f"All neurons (rho={overall_rho:.3f})")

    # Per-layer rho
    axes[1].bar(range(n_layers), per_layer_rho)
    axes[1].axhline(0, color="k", lw=0.5)
    axes[1].set_xlabel("layer")
    axes[1].set_ylabel("Spearman rho(log_freq, CSI)")
    axes[1].set_title("Per-layer correlation")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "freq_vs_csi.png", dpi=120)
    plt.close(fig)

    results = {
        "model": MODEL_NAME,
        "n_contexts": len(contexts),
        "ctx_len": CTX_LEN,
        "n_layers": n_layers,
        "n_neurons": n_neurons,
        "total_tokens": int(total_tokens),
        "overall_spearman_rho": float(overall_rho),
        "overall_spearman_p": float(overall_p),
        "per_layer_spearman_rho": per_layer_rho,
        "per_layer_spearman_p": per_layer_p,
        "early_layers": list(range(0, early_cut)),
        "late_layers": list(range(late_cut, n_layers)),
        "unstratified": {
            "u_statistic": float(u_unstrat),
            "p_value": float(p_unstrat),
            "rank_biserial": float(rb_unstrat),
            "n_early": int(len(early_csi)),
            "n_late": int(len(late_csi)),
            "median_early_csi": float(np.median(early_csi)),
            "median_late_csi": float(np.median(late_csi)),
        },
        "stratified": {
            "u_statistic": float(u_strat),
            "p_value": float(p_strat),
            "rank_biserial": float(rb_strat),
            "n_each": int(len(early_strat)),
            "n_buckets": N_BUCKETS,
            "median_early_csi": float(np.median(early_strat)) if len(early_strat) else None,
            "median_late_csi": float(np.median(late_strat)) if len(late_strat) else None,
        },
        "effect_size_shrinkage": (
            float(abs(rb_strat) / abs(rb_unstrat))
            if rb_unstrat != 0 and rb_strat == rb_strat else None
        ),
        "lowest_csi_examples": bottom_examples,
        "seed": SEED,
    }

    with open(OUT_DIR / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    log(f"  wrote {OUT_DIR / 'results.json'}")
    log(f"  wrote {OUT_DIR / 'freq_vs_csi.png'}")
    log("done.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)