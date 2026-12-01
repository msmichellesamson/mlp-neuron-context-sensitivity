"""
Context Sensitivity Index (CSI) computation for MLP neurons in GPT-2-small.

The core idea: if a neuron is a "token detector", its activation should be
determined mostly by *what token is there*, not *what surrounds it*. If it's
a "feature composer", context should matter a lot more than the token itself.

Operationalize this via variance decomposition:
  - Fix the token, vary context → measure activation variance (context variance)
  - Fix the context, vary tokens → measure activation variance (token variance)
  - CSI = context_variance / (context_variance + token_variance)
  
CSI near 0 → neuron is token-driven (early-layer style)
CSI near 1 → neuron is context-driven (late-layer style)

There's something appealing about whether this boundary is sharp or gradual.
My prior: it's not perfectly clean — some late neurons will be token-detectors
(e.g., BOS or punctuation detectors) and some early ones will surprise us.

Reference: Elhage et al. 2021 "A Mathematical Framework for Transformer Circuits"
discusses superposition and feature decomposition in MLPs. Also informed by
Geva et al. 2021 "Transformer Feed-Forward Layers Are Key-Value Memories" which
frames MLP neurons as pattern-activated memory retrievers — that framing implies
context-sensitivity matters for retrieval fidelity.

Hardware: ran this on a single A10G (24GB) but GPT-2-small is small enough
that a CPU run is totally fine for small n_samples. I've been running
on an M2 MacBook Pro during development.
"""

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import transformer_lens
from transformer_lens import HookedTransformer

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class CSIConfig:
    model_name: str = "gpt2"              # TransformerLens name for GPT-2-small
    n_anchor_tokens: int = 50             # number of distinct "focal" tokens
    n_context_samples: int = 40           # contexts per anchor token
    n_token_samples: int = 40             # tokens per anchor context
    max_context_len: int = 20             # keep it short — we care about mid-sequence pos
    focal_position: int = 10             # position in sequence we probe (must be < max_context_len)
    batch_size: int = 32
    seed: int = 42
    device: str = "cpu"                   # override to "cuda" if available
    results_dir: Path = field(default_factory=lambda: Path("results/csi"))
    # Tokens to use as anchors. If None, we sample from the top-k frequent tokens
    # in a small corpus. Using None here, populated at runtime.
    anchor_token_ids: Optional[list] = None
    # Vocabulary subset to sample random context tokens from.
    # GPT-2 vocab is 50257, but we exclude special tokens.
    vocab_min_id: int = 50
    vocab_max_id: int = 50000


# ---------------------------------------------------------------------------
# Data generation helpers
# ---------------------------------------------------------------------------

def get_anchor_tokens(tokenizer, n: int, seed: int) -> list[int]:
    """
    Pick n 'interesting' anchor tokens — roughly mid-frequency tokens that
    are likely to have varying contextual roles. Avoid BOS/EOS/padding and
    very rare tokens (id > 50000 ish) that might not appear in natural text.

    NOTE: A cleaner approach would be to actually sample from a corpus and
    pick by frequency. This is a cheap approximation — just taking evenly
    spaced token IDs from a mid-range slice. It's good enough for a first
    pass; the core variance decomposition isn't sensitive to exactly *which*
    tokens we pick as long as they're semantically varied.
    """
    rng = np.random.default_rng(seed)
    # Sample uniformly from "normal" vocab range
    candidate_ids = np.arange(50, 50000)
    chosen = rng.choice(candidate_ids, size=n, replace=False)
    return chosen.tolist()


def build_fixed_token_varied_context_batch(
    anchor_token_id: int,
    n_contexts: int,
    focal_position: int,
    context_len: int,
    vocab_min: int,
    vocab_max: int,
    rng: np.random.Generator,
) -> torch.Tensor:
    """
    For a fixed anchor token, generate n_contexts different sequences where
    the token at focal_position is always anchor_token_id, and all other
    positions are random (sampled uniformly from vocab).

    Returns: [n_contexts, context_len] int64 tensor
    """
    seqs = rng.integers(vocab_min, vocab_max, size=(n_contexts, context_len))
    seqs[:, focal_position] = anchor_token_id
    return torch.tensor(seqs, dtype=torch.long)


def build_fixed_context_varied_token_batch(
    anchor_context: np.ndarray,
    focal_position: int,
    n_tokens: int,
    vocab_min: int,
    vocab_max: int,
    rng: np.random.Generator,
) -> torch.Tensor:
    """
    For a fixed context (all positions except focal_position), generate
    n_tokens sequences where only the focal token varies.

    anchor_context: 1D array of length context_len
    Returns: [n_tokens, context_len] int64 tensor
    """
    seqs = np.tile(anchor_context, (n_tokens, 1))
    varied_tokens = rng.integers(vocab_min, vocab_max, size=n_tokens)
    seqs[:, focal_position] = varied_tokens
    return torch.tensor(seqs, dtype=torch.long)


# ---------------------------------------------------------------------------
# Activation extraction
# ---------------------------------------------------------------------------

def extract_mlp_post_activations(
    model: HookedTransformer,
    token_sequences: torch.Tensor,
    focal_position: int,
    batch_size: int,
    device: str,
) -> dict[int, torch.Tensor]:
    """
    Run model, capture MLP post-activations at the focal position for all layers.

    TransformerLens hook names: 'blocks.{layer}.mlp.hook_post'
    These are post-activation (after GELU), which is what we want — we care
    about what the neuron *outputs* conceptually, not the pre-activation linear
    combination. Though there's an argument for using pre-activation (hook_pre)
    since the nonlinearity can saturate and compress variance. I'll compute
    both and compare... but for the main CSI matrix, using hook_post.

    Returns: dict mapping layer_idx -> tensor of shape [n_seqs, d_mlp]
    """
    n_seqs = token_sequences.shape[0]
    n_layers = model.cfg.n_layers
    d_mlp = model.cfg.d_mlp

    # Accumulate activations across batches
    layer_activations: dict[int, list[torch.Tensor]] = {
        l: [] for l in range(n_layers)
    }

    model.eval()
    with torch.no_grad():
        for start in range(0, n_seqs, batch_size):
            end = min(start + batch_size, n_seqs)
            batch = token_sequences[start:end].to(device)

            # names_filter to only cache what we need — saves memory
            names_filter = lambda name: "mlp.hook_post" in name
            _, cache = model.run_with_cache(
                batch,
                names_filter=names_filter,
                return_type=None,  # don't need logits
            )

            for layer_idx in range(n_layers):
                hook_name = f"blocks.{layer_idx}.mlp.hook_post"
                # cache[hook_name] shape: [batch, seq_len, d_mlp]
                # grab focal position
                acts = cache[hook_name][:, focal_position, :]  # [batch, d_mlp]
                layer_activations[layer_idx].append(acts.cpu().float())

            del cache

    # Concatenate across batches
    return {
        layer: torch.cat(acts_list, dim=0)  # [n_seqs, d_mlp]
        for layer, acts_list in layer_activations.items()
    }


# ---------------------------------------------------------------------------
# CSI computation
# ---------------------------------------------------------------------------

def compute_csi_for_anchor(
    model: HookedTransformer,
    anchor_token_id: int,
    config: CSIConfig,
    rng: np.random.Generator,
) -> dict[int, torch.Tensor]:
    """
    Compute CSI scores for a single anchor token.

    Two steps:
    1. Fix anchor token, vary context → get [n_context_samples, d_mlp] activations
       per layer. Variance across this axis = context variance.
    2. Pick one of those contexts, vary tokens → get [n_token_samples, d_mlp].
       Variance across this axis = token variance.

    For step 2, we average over a few different "anchor contexts" to reduce
    dependence on the specific context chosen. I'm averaging over 3 anchor
    contexts sampled from the step-1 batch.

    Returns: dict[layer_idx -> tensor of shape (d_mlp,)] with CSI scores
    """
    # Step 1: varied context, fixed focal token
    varied_ctx_seqs = build_fixed_token_varied_context_batch(
        anchor_token_id=anchor_token_id,
        n_contexts=config.n_context_samples,
        focal_position=config.focal_position,
        context_len=config.max_context_len,
        vocab_min=config.vocab_min_id,
        vocab_max=config.vocab_max_id,
        rng=rng,
    )

    ctx_acts = extract_mlp_post_activations(
        model, varied_ctx_seqs, config.focal_position, config.batch_size, config.device
    )
    # ctx_acts[layer]: [n_context_samples, d_mlp]

    # Step 2: varied token, fixed context — use a few anchor contexts
    n_anchor_contexts = 3
    anchor_context_indices = rng.integers(0, config.n_context_samples, size=n_anchor_contexts)

    # We'll accumulate token_variance across anchor contexts and average
    # (this reduces noise from any single context being weird)
    token_var_accumulator: dict[int, torch.Tensor] = {}

    for ctx_idx in anchor_context_indices:
        anchor_ctx = varied_ctx_seqs[ctx_idx].numpy()

        varied_tok_seqs = build_fixed_context_varied_token_batch(
            anchor_context=anchor_ctx,
            focal_position=config.focal_position,
            n_tokens=config.n_token_samples,
            vocab_min=config.vocab_min_id,
            vocab_max=config.vocab_max_id,
            rng=rng,
        )

        tok_acts = extract_mlp_post_activations(
            model, varied_tok_seqs, config.focal_position, config.batch_size, config.device
        )
        # tok_acts[layer]: [n_token_samples, d_mlp]

        for layer in tok_acts:
            tok_var = tok_acts[layer].var(dim=0)  # [d_mlp]
            if layer not in token_var_accumulator:
                token_var_accumulator[layer] = tok_var
            else:
                token_var_accumulator[layer] = token_var_accumulator[layer] + tok_var

    # Average token variance across anchor contexts
    n_layers = model.cfg.n_layers
    csi_per_layer: dict[int, torch.Tensor] = {}

    for layer in range(n_layers):
        ctx_var = ctx_acts[layer].var(dim=0)  # [d_mlp], context-driven variance
        avg_tok_var = token_var_accumulator[layer] / n_anchor_contexts  # [d_mlp]

        # CSI = context_var / (context_var + token_var)
        # Add small epsilon to avoid div-by-zero for dead neurons.
        # Dead neurons (always 0 post-GELU) will get CSI = 0.5 — that's
        # a bit arbitrary. We'll flag them separately.
        eps = 1e-8
        total_var = ctx_var + avg_tok_var
        csi = ctx_var / (total_var + eps)
        csi_per_layer[layer] = csi

    return csi_per_layer


def compute_csi_matrix(
    model: HookedTransformer,
    config: CSIConfig,
) -> np.ndarray:
    """
    Main function. Returns CSI matrix of shape [n_layers, d_mlp].

    Each cell [l, n] is the CSI score for neuron n in layer l,
    averaged across anchor tokens.
    """
    rng = np.random.default_rng(config.seed)

    if config.anchor_token_ids is None:
        anchor_ids = get_anchor_tokens(
            model.tokenizer, config.n_anchor_tokens, config.seed
        )
    else:
        anchor_ids = config.anchor_token_ids

    n_layers = model.cfg.n_layers
    d_mlp = model.cfg.d_mlp

    # Accumulate CSI scores across anchor tokens, then average
    csi_accumulator = np.zeros((n_layers, d_mlp), dtype=np.float64)

    print(f"Computing CSI for {len(anchor_ids)} anchor tokens...")
    print(f"Model: {config.model_name} ({n_layers} layers, d_mlp={d_mlp})")

    start_time = time.time()

    for i, anchor_id in enumerate(anchor_ids):
        if i % 10 == 0 and i > 0:
            elapsed = time.time() - start_time
            rate = i / elapsed
            eta = (len(anchor_ids) - i) / rate
            print(f"  [{i}/{len(anchor_ids)}] elapsed={elapsed:.1f}s, ETA={eta:.1f}s")

        csi_this_anchor = compute_csi_for_anchor(model, anchor_id, config, rng)

        for layer in range(n_layers):
            csi_accumulator[layer] += csi_this_anchor[layer].numpy()

    csi_matrix = csi_accumulator / len(anchor_ids)

    total_time = time.time() - start_time
    print(f"Done. Total time: {total_time:.1f}s ({total_time/len(anchor_ids):.2f}s per anchor)")

    return csi_matrix


# ---------------------------------------------------------------------------
# Dead neuron detection (useful diagnostic)
# ---------------------------------------------------------------------------

def identify_dead_neurons(
    model: HookedTransformer,
    config: CSIConfig,
    n_probe_sequences: int = 200,
) -> np.ndarray:
    """
    Quick pass to find neurons that are always (or almost always) zero.
    GPT-2-small uses GELU which doesn't create hard zeros like ReLU, but
    some neurons might have such negative pre-activations that post-GELU
    is effectively zero everywhere.

    Returns boolean mask of shape [n_layers, d_mlp], True = dead/near-dead.
    Dead threshold: mean absolute activation < 1e-4.
    """
    rng = np.random.default_rng(config.seed + 999)
    seqs = rng.integers(
        config.vocab_min_id, config.vocab_max_id,
        size=(n_probe_sequences, config.max_context_len)
    )
    seqs_tensor = torch.tensor(seqs, dtype=torch.long)

    all_acts = extract_mlp_post_activations(
        model, seqs_tensor, config.focal_position, config.batch_size, config.device
    )

    n_layers = model.cfg.n_layers
    d_mlp = model.cfg.d_mlp
    dead_mask = np.zeros((n_layers, d_mlp), dtype=bool)

    for layer in range(n_layers):
        mean_abs = all_acts[layer].abs().mean(dim=0).numpy()
        dead_mask[layer] = mean_abs < 1e-4

    n_dead = dead_mask.sum()
    if n_dead > 0:
        print(f"WARNING: Found {n_dead} near-dead neurons ({100*n_dead/(n_layers*d_mlp):.1f}%)")
        for layer in range(n_layers):
            n_dead_layer = dead_mask[layer].sum()
            if n_dead_layer > 0:
                print(f"  Layer {layer}: {n_dead_layer} dead neurons")

    return dead_mask


# ---------------------------------------------------------------------------
# Saving results
# ---------------------------------------------------------------------------

def save_results(
    csi_matrix: np.ndarray,
    dead_mask: np.ndarray,
    config: CSIConfig,
    extra_meta: Optional[dict] = None,
):
    """
    Save CSI matrix and metadata to results dir.
    Format: numpy .npy for the matrix, JSON for metadata.
    """
    config.results_dir.mkdir(parents=True, exist_ok=True)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    run_name = f"{config.model_name.replace('/', '_')}_{timestamp}"

    # Save CSI matrix
    matrix_path = config.results_dir / f"{run_name}_csi_matrix.npy"
    np.save(matrix_path, csi_matrix)

    # Save dead mask
    dead_path = config.results_dir / f"{run_name}_dead_mask.npy"
    np.save(dead_path, dead_mask)

    # Save metadata
    meta = {
        "run_name": run_name,
        "model_name": config.model_name,
        "n_anchor_tokens": config.n_anchor_tokens,
        "n_context_samples": config.n_context_samples,
        "n_token_samples": config.n_token_samples,
        "max_context_len": config.max_context_len,
        "focal_position": config.focal_position,
        "seed": config.seed,
        "csi_matrix_shape": list(csi_matrix.shape),
        "timestamp": timestamp,
        # Quick summary stats
        "csi_per_layer_mean": csi_matrix.mean(axis=1).tolist(),
        "csi_per_layer_std": csi_matrix.std(axis=1).tolist(),
        "n_dead_per_layer": dead_mask.sum(axis=1).tolist(),
        "total_dead_neurons": int(dead_mask.sum()),
    }
    if extra_meta:
        meta.update(extra_meta)

    meta_path = config.results_dir / f"{run_name}_meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nResults saved to {config.results_dir}/")
    print(f"  Matrix: {matrix_path.name}")
    print(f"  Dead mask: {dead_path.name}")
    print(f"  Metadata: {meta_path.name}")

    # Print a quick summary to stdout
    print("\nCSI summary (mean per layer):")
    for layer_idx, (mean, std) in enumerate(
        zip(meta["csi_per_layer_mean"], meta["csi_per_layer_std"])
    ):
        bar_len = int(mean * 30)
        bar = "█" * bar_len + "░" * (30 - bar_len)
        print(f"  Layer {layer_idx:2d}: {mean:.3f} ± {std:.3f}  |{bar}|")

    return meta


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    import argparse

    parser = argparse.ArgumentParser(description="Compute CSI matrix for GPT-2-small MLP neurons")
    parser.add_argument("--model", default="gpt2", help="TransformerLens model name")
    parser.add_argument("--n-anchors", type=int, default=50)
    parser.add_argument("--n-ctx", type=int, default=40, help="Contexts per anchor token")
    parser.add_argument("--n-tok", type=int, default=40, help="Tokens per anchor context")
    parser.add_argument("--focal-pos", type=int, default=10)
    parser.add_argument("--ctx-len", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--results-dir", default="results/csi")
    parser.add_argument(
        "--skip-dead-check",
        action="store_true",
        help="Skip dead neuron detection (saves time for quick runs)",
    )
    args = parser.parse_args()

    # Validate focal position
    if args.focal_pos >= args.ctx_len:
        raise ValueError(
            f"focal_pos ({args.focal_pos}) must be < ctx_len ({args.ctx_len})"
        )

    config = CSIConfig(
        model_name=args.model,
        n_anchor_tokens=args.n_anchors,
        n_context_samples=args.n_ctx,
        n_token_samples=args.n_tok,
        focal_position=args.focal_pos,
        max_context_len=args.ctx_len,
        seed=args.seed,
        device=args.device,
        results_dir=Path(args.results_dir),
    )

    print(f"Loading model: {config.model_name}")
    model = HookedTransformer.from_pretrained(config.model_name, device=config.device)
    model.eval()

    print(f"Model config: {model.cfg.n_layers} layers, d_mlp={model.cfg.d_mlp}")
    print(f"Focal position: {config.focal_position} of {config.max_context_len}")

    # Dead neuron check
    dead_mask = None
    if not args.skip_dead_check:
        print("\nChecking for dead neurons...")
        dead_mask = identify_dead_neurons(model, config)
    else:
        dead_mask = np.zeros(
            (model.cfg.n_layers, model.cfg.d_mlp), dtype=bool
        )

    # Main computation
    print("\nStarting CSI computation...")
    csi_matrix = compute_csi_matrix(model, config)

    # Save everything
    save_results(csi_matrix, dead_mask, config)

    # Quick sanity check: do early layers have lower CSI than later layers?
    n_layers = csi_matrix.shape[0]
    early_mean = csi_matrix[:n_layers//3].mean()
    late_mean = csi_matrix[2*n_layers//3:].mean()
    print(f"\nSanity check:")
    print(f"  Early layers (0-{n_layers//3-1}) mean CSI: {early_mean:.3f}")
    print(f"  Late layers ({2*n_layers//3}-{n_layers-1}) mean CSI: {late_mean:.3f}")
    if early_mean < late_mean:
        print("  ✓ Early layers are more token-driven than late layers (expected)")
    else:
        print("  ✗ Unexpected: late layers not more context-sensitive than early layers")
        print("    This could mean the effect is weak, or our sampling is noisy.")
        print("    Consider increasing n_anchors and n_context_samples.")


if __name__ == "__main__":
    main()