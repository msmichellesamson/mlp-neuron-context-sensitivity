"""
neuron_spotlight.py

Given a neuron (layer, neuron_idx), find the token strings that maximally activate it
across a dataset slice. Logs the full context window so we can eyeball whether the
neuron is responding to the token itself vs. something upstream.

The workflow mirrors what you'd do manually in Neuroscope, but lets us batch over
many neurons quickly and collect structured output for the qualitative case studies
in the paper/writeup.

Usage:
    python neuron_spotlight.py --layer 2 --neuron 384 --topk 20
    python neuron_spotlight.py --layer 10 --neuron 1024 --topk 20 --dataset pile

Ref: Elhage et al. (2022) "Toy Models of Superposition" and Goh et al. Neuroscope
     both inform the visual inspection methodology here.
"""

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from datasets import load_dataset
from transformer_lens import HookedTransformer
import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ---------------------------------------------------------------------------
# project-local import - context_sensitivity_score.py lives next to us
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).parent))
from context_sensitivity_score import compute_css  # noqa: E402

RESULTS_DIR = Path(__file__).parent.parent.parent / "results" / "neuron_spotlight"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Config / constants
# ---------------------------------------------------------------------------

MODEL_NAME = "gpt2"          # gpt2-small in TransformerLens naming
CONTEXT_LEN = 128            # how many tokens to feed the model at a time
STRIDE = 64                  # sliding-window stride over the corpus
DATASET_N_TOKENS = 500_000   # ~500k tokens from the corpus, manageable on CPU/small GPU
BATCH_SIZE = 16              # sequences per forward pass

# Neuroscope base URL - we'll log a direct link if available
NEUROSCOPE_BASE = "https://neuroscope.io/gpt2-small"


@dataclass
class NeuronActivation:
    """One example: a context window + the activation value at the target position."""
    token_str: str              # the single token at the target position (decoded)
    token_id: int
    activation: float
    context_tokens: list[int]   # full context window (token ids)
    context_str: str            # decoded (may contain special chars - we keep it raw)
    target_pos: int             # position of the maximally-activating token in context
    sequence_idx: int           # which chunk in our dataset slice
    neuroscope_url: str = ""


@dataclass
class SpotlightResult:
    layer: int
    neuron_idx: int
    model: str
    dataset: str
    n_tokens_scanned: int
    top_activations: list[NeuronActivation]
    activation_histogram: list[float]  # sampled activations for distribution plot
    css_score: float                   # from context_sensitivity_score.py
    notes: str = ""


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_token_corpus(
    dataset_name: str,
    tokenizer,
    n_tokens: int,
    context_len: int,
    stride: int,
    seed: int = 42,
) -> list[list[int]]:
    """
    Pull a flat stream of tokens from the dataset, then chunk it with a sliding
    window so we get overlapping context windows.

    Using OpenWebText here because it's what GPT-2 was trained on - more likely
    to surface real learned features vs. OOD behaviour.

    For pile we'd use the Pile subset. Keep it swappable via CLI arg.
    """
    print(f"[data] loading {dataset_name}...")

    if dataset_name == "openwebtext":
        ds = load_dataset("stas/openwebtext-10k", split="train", trust_remote_code=True)
        texts = [row["text"] for row in ds]
    elif dataset_name == "pile":
        # small-ish slice of the Pile validation set - reproducible
        ds = load_dataset("EleutherAI/the_pile_deduplicated", split="validation",
                          streaming=True, trust_remote_code=True)
        texts = []
        for row in ds:
            texts.append(row["text"])
            if len(texts) >= 2000:
                break
    else:
        raise ValueError(f"unknown dataset: {dataset_name}")

    rng = np.random.default_rng(seed)
    rng.shuffle(texts)  # shuffle so we don't bias toward article starts

    flat_tokens: list[int] = []
    for text in texts:
        ids = tokenizer.encode(text, return_tensors=None)
        # TransformerLens tokenizer returns a list of ints
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        flat_tokens.extend(ids)
        if len(flat_tokens) >= n_tokens:
            break

    flat_tokens = flat_tokens[:n_tokens]
    print(f"[data] collected {len(flat_tokens):,} tokens")

    # sliding window chunking
    chunks = []
    for start in range(0, len(flat_tokens) - context_len, stride):
        chunks.append(flat_tokens[start : start + context_len])

    print(f"[data] produced {len(chunks):,} context windows "
          f"(len={context_len}, stride={stride})")
    return chunks


# ---------------------------------------------------------------------------
# Activation extraction
# ---------------------------------------------------------------------------

def get_mlp_post_hook_name(layer: int) -> str:
    """
    In TransformerLens, the hook for post-activation MLP neurons is
    'blocks.{layer}.mlp.hook_post'. This is what we want - the neuron
    activation AFTER the nonlinearity (GELU in GPT-2).

    If we used hook_pre (before GELU) the distribution would be more
    symmetric and less interpretable for top-k work.
    """
    return f"blocks.{layer}.mlp.hook_post"


def extract_top_activations(
    model: HookedTransformer,
    chunks: list[list[int]],
    layer: int,
    neuron_idx: int,
    topk: int,
    batch_size: int,
    device: str,
) -> tuple[list[NeuronActivation], list[float]]:
    """
    Forward pass over all chunks, collect the per-token activation for the
    target neuron, keep the top-k across the whole corpus.

    Returns:
        top_activations: sorted list of NeuronActivation (highest first)
        sampled_activations: flat list of activations for histogram (sampled
                             to keep memory sane)

    NOTE: We score every token position in every chunk, not just the last one.
    That means the same token could appear in multiple context windows with
    different upstream context - which is exactly the point of this analysis.
    """
    hook_name = get_mlp_post_hook_name(layer)

    # We'll keep a running heap of the top-k (activation, metadata) pairs.
    # Using a list + sort at the end is fine for topk <= 100 and our data size.
    all_top: list[NeuronActivation] = []
    sampled_acts: list[float] = []
    sample_every = 50  # only keep 1-in-50 activations for the histogram

    model.eval()

    n_batches = (len(chunks) + batch_size - 1) // batch_size
    t0 = time.time()

    for batch_idx in range(n_batches):
        batch_chunks = chunks[batch_idx * batch_size : (batch_idx + 1) * batch_size]
        # pad to same length (they should all be context_len already from chunking)
        tokens = torch.tensor(batch_chunks, dtype=torch.long, device=device)

        with torch.no_grad():
            _, cache = model.run_with_cache(
                tokens,
                names_filter=hook_name,
                return_type=None,
            )

        # shape: [batch, seq_len, d_mlp]
        acts = cache[hook_name][:, :, neuron_idx]  # [batch, seq_len]
        acts_np = acts.cpu().float().numpy()

        # collect samples for histogram
        flat = acts_np.flatten()
        sampled_acts.extend(flat[::sample_every].tolist())

        # find positions with highest activation in this batch
        for seq_i in range(acts_np.shape[0]):
            seq_global_idx = batch_idx * batch_size + seq_i
            seq_tokens = batch_chunks[seq_i]

            for pos in range(acts_np.shape[1]):
                act_val = float(acts_np[seq_i, pos])

                # Lazy threshold: only bother constructing the full object if
                # this activation is plausibly in the top-k.
                # We update a running threshold after every 500 examples to
                # avoid scanning the whole list repeatedly.
                if len(all_top) >= topk and act_val <= all_top[-1].activation:
                    continue

                tok_id = seq_tokens[pos]
                try:
                    tok_str = model.tokenizer.decode([tok_id])
                except Exception:
                    tok_str = f"<id={tok_id}>"

                ctx_str = model.tokenizer.decode(seq_tokens)

                entry = NeuronActivation(
                    token_str=tok_str,
                    token_id=tok_id,
                    activation=act_val,
                    context_tokens=seq_tokens,
                    context_str=ctx_str,
                    target_pos=pos,
                    sequence_idx=seq_global_idx,
                )
                all_top.append(entry)
                # keep list sorted and trimmed - cheap for small topk
                all_top.sort(key=lambda x: x.activation, reverse=True)
                if len(all_top) > topk * 3:   # give it some slack before trimming
                    all_top = all_top[:topk]

        if (batch_idx + 1) % 50 == 0:
            elapsed = time.time() - t0
            rate = (batch_idx + 1) * batch_size / elapsed
            print(f"  [{batch_idx+1}/{n_batches}] "
                  f"{rate:.0f} seqs/sec | "
                  f"current min-top-act: {all_top[-1].activation:.4f}" if all_top else "")

    all_top = all_top[:topk]
    return all_top, sampled_acts


# ---------------------------------------------------------------------------
# Context window visualisation helpers
# ---------------------------------------------------------------------------

def _truncate_ctx(ctx_str: str, maxlen: int = 300) -> str:
    if len(ctx_str) <= maxlen:
        return ctx_str
    return ctx_str[:maxlen] + "…"


def print_context_window(entry: NeuronActivation, rank: int) -> None:
    """
    Print a context window with the target token highlighted using ANSI codes.
    Useful when running interactively; for saved output we use the JSON.
    """
    tokens = entry.context_tokens
    decoded = []
    # decode each token individually so we can mark the target
    for i, t in enumerate(tokens):
        try:
            # NOTE: individual token decoding can produce weird whitespace;
            # that's expected and actually informative
            s = repr(chr(t)) if t < 256 else f"[{t}]"
        except Exception:
            s = f"[{t}]"
        decoded.append(s)

    # Mark target position
    target_marker = ">>>" + decoded[entry.target_pos] + "<<<"
    decoded[entry.target_pos] = target_marker

    ctx_display = " ".join(decoded[:entry.target_pos + 10])  # show some context

    print(f"\n  Rank {rank:2d} | act={entry.activation:+.4f} | "
          f"tok='{entry.token_str}' (id={entry.token_id})")
    print(f"  Pos {entry.target_pos}/{len(tokens)-1} in seq {entry.sequence_idx}")
    print(f"  Context snippet: {_truncate_ctx(entry.context_str, 200)}")
    print(f"  Token trace: ...{ctx_display}...")


def neuroscope_url(layer: int, neuron_idx: int) -> str:
    # Neuroscope uses 0-indexed layers and neurons
    return f"{NEUROSCOPE_BASE}/{layer}/{neuron_idx}"


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_activation_distribution(
    sampled_acts: list[float],
    top_activations: list[NeuronActivation],
    layer: int,
    neuron_idx: int,
    out_path: Path,
) -> None:
    """
    Histogram of activation values across the corpus, with the top-k marked.
    Useful for sanity-checking: a dead neuron will show a spike at 0,
    a polysemantic neuron will often have a bimodal distribution.
    """
    fig, ax = plt.subplots(figsize=(8, 4))

    acts_arr = np.array(sampled_acts)
    ax.hist(acts_arr, bins=80, color="#4a90d9", alpha=0.7, label="corpus sample")

    # mark where the top-k sit
    top_vals = [e.activation for e in top_activations]
    for v in top_vals:
        ax.axvline(v, color="#e05c5c", alpha=0.4, linewidth=0.8)

    # a single proxy for the legend
    top_patch = mpatches.Patch(color="#e05c5c", alpha=0.6,
                               label=f"top-{len(top_activations)} activations")
    ax.legend(handles=[ax.get_legend_handles_labels()[0][0], top_patch])

    ax.set_xlabel("Post-GELU activation (neuron)")
    ax.set_ylabel("Count (sampled)")
    ax.set_title(f"L{layer}N{neuron_idx} — activation distribution over corpus")

    # small annotation: mean, std
    ax.text(0.98, 0.95,
            f"μ={acts_arr.mean():.3f}  σ={acts_arr.std():.3f}",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=8, color="#555")

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"[plot] saved to {out_path}")


def plot_top_token_frequency(
    top_activations: list[NeuronActivation],
    layer: int,
    neuron_idx: int,
    out_path: Path,
) -> None:
    """
    Bar chart of which tokens appear most in the top-k.
    If one token dominates → early-layer context-free detector hypothesis.
    If the top-k spans many different tokens → late-layer composition.

    This is a crude first cut; CSS from context_sensitivity_score.py is
    the more principled measure, but the visual is useful for intuition.
    """
    from collections import Counter

    token_counts = Counter(e.token_str for e in top_activations)
    tokens, counts = zip(*token_counts.most_common(20))

    fig, ax = plt.subplots(figsize=(10, 4))
    bars = ax.bar(range(len(tokens)), counts, color="#6ab187")
    ax.set_xticks(range(len(tokens)))
    ax.set_xticklabels([repr(t) for t in tokens], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Count in top-k")
    ax.set_title(f"L{layer}N{neuron_idx} — top token types in max-activating examples")

    # Crude diversity measure: if top-1 token accounts for >50% of top-k,
    # flag it as potentially context-free
    if counts[0] / sum(counts) > 0.5:
        ax.set_title(ax.get_title() + "\n⚠ single token dominates — context-free candidate?",
                     color="#c0392b")

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"[plot] saved to {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Find max-activating token strings for a given MLP neuron in GPT-2-small"
    )
    p.add_argument("--layer", type=int, required=True,
                   help="Transformer layer index (0-11 for GPT-2-small)")
    p.add_argument("--neuron", type=int, required=True,
                   help="Neuron index within d_mlp=3072")
    p.add_argument("--topk", type=int, default=20,
                   help="Number of maximally-activating examples to collect")
    p.add_argument("--dataset", type=str, default="openwebtext",
                   choices=["openwebtext", "pile"],
                   help="Token corpus to scan")
    p.add_argument("--n_tokens", type=int, default=DATASET_N_TOKENS,
                   help="How many tokens to scan (~500k default)")
    p.add_argument("--device", type=str, default="auto",
                   help="'cpu', 'cuda', 'mps', or 'auto'")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_css", action="store_true",
                   help="Skip CSS computation (expensive for many neurons)")
    p.add_argument("--notes", type=str, default="",
                   help="Free-text note to attach to the result JSON")
    return p.parse_args()


def resolve_device(arg: str) -> str:
    if arg != "auto":
        return arg
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    args = parse_args()

    device = resolve_device(args.device)
    print(f"[init] device={device}  layer={args.layer}  neuron={args.neuron}  "
          f"topk={args.topk}  seed={args.seed}")

    # ------------------------------------------------------------------ #
    # Load model
    # ------------------------------------------------------------------ #
    print(f"[model] loading {MODEL_NAME} via TransformerLens...")
    model = HookedTransformer.from_pretrained(MODEL_NAME, device=device)
    model.eval()

    n_layers = model.cfg.n_layers
    d_mlp = model.cfg.d_mlp

    if args.layer < 0 or args.layer >= n_layers:
        raise ValueError(f"--layer must be in [0, {n_layers-1}] for {MODEL_NAME}")
    if args.neuron < 0 or args.neuron >= d_mlp:
        raise ValueError(f"--neuron must be in [0, {d_mlp-1}] for {MODEL_NAME}")

    print(f"[model] n_layers={n_layers}, d_mlp={d_mlp}")

    # Quick sanity: how many parameters does this model have?
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] ~{n_params/1e6:.0f}M parameters")

    # ------------------------------------------------------------------ #
    # Load data
    # ------------------------------------------------------------------ #
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    chunks = load_token_corpus(
        dataset_name=args.dataset,
        tokenizer=model.tokenizer,
        n_tokens=args.n_tokens,
        context_len=CONTEXT_LEN,
        stride=STRIDE,
        seed=args.seed,
    )

    # ------------------------------------------------------------------ #
    # Extract top-k activations
    # ------------------------------------------------------------------ #
    print(f"\n[scan] extracting activations for L{args.layer}N{args.neuron}...")
    t_start = time.time()

    top_activations, sampled_acts = extract_top_activations(
        model=model,
        chunks=chunks,
        layer=args.layer,
        neuron_idx=args.neuron,
        topk=args.topk,
        batch_size=BATCH_SIZE,
        device=device,
    )

    elapsed = time.time() - t_start
    print(f"[scan] done in {elapsed:.1f}s — scanned {len(chunks):,} sequences")

    # ------------------------------------------------------------------ #
    # Compute CSS (optional, can be slow for large models)
    # ------------------------------------------------------------------ #
    css_score = float("nan")
    if not args.no_css:
        print(f"\n[css] computing context sensitivity score...")
        # CSS needs a subset of chunks to stay fast - use 2k sequences
        css_chunks = chunks[:2000]
        css_score = compute_css(
            model=model,
            chunks=css_chunks,
            layer=args.layer,
            neuron_idx=args.neuron,
            device=device,
        )
        print(f"[css] L{args.layer}N{args.neuron} CSS = {css_score:.4f}")

    # ------------------------------------------------------------------ #
    # Print top-k to stdout for quick inspection
    # ------------------------------------------------------------------ #
    print(f"\n{'='*60}")
    print(f"TOP-{args.topk} ACTIVATING EXAMPLES  "
          f"L{args.layer}N{args.neuron} ({MODEL_NAME})")
    print(f"Neuroscope link: {neuroscope_url(args.layer, args.neuron)}")
    print(f"CSS score: {css_score:.4f}  "
          f"(nan = not computed; >0.5 suggests context-sensitivity)")
    print("="*60)

    for rank, entry in enumerate(top_activations, start=1):
        print_context_window(entry, rank)

    # Quick qualitative summary
    unique_tokens = len(set(e.token_id for e in top_activations))
    print(f"\n[summary] {unique_tokens}/{args.topk} unique token types in top-k")
    if unique_tokens <= 3:
        print("[summary] ⚠  very few unique tokens — strong context-free detector candidate")
    elif unique_tokens >= args.topk * 0.8:
        print("[summary] ✓  high token diversity — consistent with context-sensitive composition")
    else:
        print("[summary] ~ mixed — could be a specialised detector or moderate composition")

    # ------------------------------------------------------------------ #
    # Save results
    # ------------------------------------------------------------------ #
    tag = f"L{args.layer:02d}N{args.neuron:04d}"
    out_dir = RESULTS_DIR / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    # Serialise NeuronActivation objects — context_tokens can be large,
    # keep them but truncate context_str to save space
    serialisable_top = []
    for e in top_activations:
        d = asdict(e)
        # context_str can be multi-KB, truncate for JSON but keep token ids
        d["context_str"] = _truncate_ctx(e.context_str, 500)
        d["neuroscope_url"] = neuroscope_url(args.layer, args.neuron)
        serialisable_top.append(d)

    result = SpotlightResult(
        layer=args.layer,
        neuron_idx=args.neuron,
        model=MODEL_NAME,
        dataset=args.dataset,
        n_tokens_scanned=len(chunks) * CONTEXT_LEN,
        top_activations=top_activations,   # will be overwritten below
        activation_histogram=sampled_acts[:5000],  # keep a reasonable sample
        css_score=css_score,
        notes=args.notes,
    )

    result_dict = {
        "layer": result.layer,
        "neuron_idx": result.neuron_idx,
        "model": result.model,
        "dataset": result.dataset,
        "n_tokens_scanned": result.n_tokens_scanned,
        "css_score": result.css_score,
        "notes": result.notes,
        "neuroscope_url": neuroscope_url(args.layer, args.neuron),
        "top_activations": serialisable_top,
        "activation_histogram_sample": result.activation_histogram[:5000],
        "metadata": {
            "context_len": CONTEXT_LEN,
            "stride": STRIDE,
            "topk": args.topk,
            "seed": args.seed,
            "device": device,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
    }

    json_path = out_dir / "spotlight.json"
    with open(json_path, "w") as f:
        json.dump(result_dict, f, indent=2)
    print(f"\n[save] results → {json_path}")

    # ------------------------------------------------------------------ #
    # Plots
    # ------------------------------------------------------------------ #
    plot_activation_distribution(
        sampled_acts=sampled_acts,
        top_activations=top_activations,
        layer=args.layer,
        neuron_idx=args.neuron,
        out_path=out_dir / "activation_distribution.png",
    )

    plot_top_token_frequency(
        top_activations=top_activations,
        layer=args.layer,
        neuron_idx=args.neuron,
        out_path=out_dir / "top_token_frequency.png",
    )

    # ------------------------------------------------------------------ #
    # Markdown summary — acts as a mini case-study note
    # ------------------------------------------------------------------ #
    md_lines = [
        f"# Neuron Spotlight: L{args.layer}N{args.neuron}",
        "",
        f"**Model:** {MODEL_NAME}  ",
        f"**Dataset:** {args.dataset}  ",
        f"**Tokens scanned:** {result_dict['n_tokens_scanned']:,}  ",
        f"**CSS score:** {css_score:.4f}  ",
        f"**Neuroscope:** [{neuroscope_url(args.layer, args.neuron)}]"
        f"({neuroscope_url(args.layer, args.neuron)})  ",
        "",
        "## Qualitative summary",
        "",
        f"- {unique_tokens}/{args.topk} unique token types in top-{args.topk}",
        "- See `activation_distribution.png` for full distribution",
        "- See `top_token_frequency.png` for token breakdown",
        "",
        "## Top-5 activating examples",
        "",
    ]

    for rank, entry in enumerate(top_activations[:5], start=1):
        md_lines += [
            f"### Rank {rank}  (act={entry.activation:+.4f})",
            "",
            f"**Token:** `{repr(entry.token_str)}`  (id={entry.token_id})",
            f"**Position:** {entry.target_pos}/{CONTEXT_LEN-1}",
            "",
            "```",
            _truncate_ctx(entry.context_str, 300),
            "```",
            "",
        ]

    if args.notes:
        md_lines += ["## Notes", "", args.notes, ""]

    md_path = out_dir / "spotlight_summary.md"
    with open(md_path, "w") as f:
        f.write("\n".join(md_lines))
    print(f"[save] markdown summary → {md_path}")

    print(f"\n[done] all outputs in {out_dir}")


if __name__ == "__main__":
    main()