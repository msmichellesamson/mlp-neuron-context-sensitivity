"""
Build contrast sets from WikiText-103 for probing context sensitivity.

Two contrast sets:
  Set A: same target token, 20 different context windows
         → if neuron activations vary, it's context-sensitive
  Set B: different tokens, same context template (slot-filling)
         → if neuron activations vary, it's tracking token identity

The intuition is from Elhage et al. 2022 (toy models) and the
subsequent empirical work on MLP neurons as "memory" vs "computation"
units. Early-layer MLPs seem to fire on token identity; late-layer
MLPs seem to fire on abstract features built from context.

We want to make that claim concrete and measurable.

Seed is fixed throughout so we get the same contrast sets every run.
This matters because WikiText-103 is big enough that random sampling
gives you different results — which made debugging very confusing
before I realized the problem.

Hardware note: dev'd on M2 MacBook Pro, should work anywhere.
"""

import random
import re
import json
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional
from collections import defaultdict

import numpy as np
from datasets import load_dataset


SEED = 42
# Tokens we care about — picked to be common but interesting.
# "bank" because classic polysemy. "run" because high-frequency verb
# with many senses. "##ing" / "ing" to see if morphological context matters.
# Numbers for a potentially context-free baseline.
TARGET_TOKENS = [
    "bank",
    "run",
    "light",
    "left",
    "right",
    "water",
    "fire",
    "table",
    "head",
    "book",
]

# How many distinct contexts per token for Set A
N_CONTEXTS_PER_TOKEN = 20

# Window size (tokens on each side of target, in whitespace-split tokens)
# Keeping it small-ish so we fit in GPT-2's 1024 context window easily.
CONTEXT_WINDOW = 15

# For Set B: how many different tokens to slot into the same template
N_SLOT_TOKENS = 20

# Min context length filter: skip sentences that are too short to give
# meaningful context (less than 2*CONTEXT_WINDOW + 1 tokens)
MIN_CONTEXT_LEN = 2 * CONTEXT_WINDOW + 1

# WikiText-103 is big. We don't need all of it. Sample this many
# documents before filtering.
MAX_DOCS_TO_SCAN = 5000


@dataclass
class ContextSample:
    """Single sample: a token occurrence in context."""
    target_token: str
    # The full context window, whitespace joined
    context: str
    # Left and right context separately — useful for analysis
    left_context: str
    right_context: str
    # Where in the original doc this came from (for reproducibility)
    doc_index: int
    char_offset: int
    # Which contrast set this belongs to
    set_id: str  # "A" or "B"


@dataclass
class ContrastSetA:
    """Same token, many different contexts."""
    target_token: str
    samples: list[ContextSample]


@dataclass
class ContrastSetB:
    """Same context template, different tokens in the slot."""
    template: str  # context with [SLOT] marker
    left_context: str
    right_context: str
    tokens: list[str]
    # One sample per token
    samples: list[ContextSample]


def set_seeds(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)


def load_wikitext(split: str = "train", max_docs: int = MAX_DOCS_TO_SCAN):
    """
    Load WikiText-103. Using HuggingFace datasets because it handles
    caching and the raw download is 500MB.

    We only load `max_docs` examples to keep things tractable.
    The train split has ~1.8M lines but many are empty / headers.
    """
    print(f"Loading WikiText-103 ({split} split, first {max_docs} docs)...")
    dataset = load_dataset("wikitext", "wikitext-103-v1", split=split, trust_remote_code=True)

    # Filter out empty lines and section headers (which start with " = ")
    docs = []
    for item in dataset:
        text = item["text"].strip()
        if not text or text.startswith("="):
            continue
        docs.append(text)
        if len(docs) >= max_docs:
            break

    print(f"  → kept {len(docs)} non-empty, non-header documents")
    return docs


def find_token_occurrences(
    docs: list[str],
    target_token: str,
    max_occurrences: int = 200,
) -> list[tuple[int, int, list[str]]]:
    """
    Find occurrences of target_token as a whole word (not substring).
    Returns list of (doc_index, word_index_in_doc, all_words_in_doc).

    Case-insensitive match because WikiText-103 has inconsistent casing.
    We'll use the original-case version in the final context string.

    NOTE: this is whitespace tokenization, NOT GPT-2 BPE. That's intentional
    for sampling — we don't want to deal with BPE artifacts here. The actual
    model tokenization happens later in the experiment scripts.
    """
    pattern = re.compile(r'\b' + re.escape(target_token) + r'\b', re.IGNORECASE)
    occurrences = []

    for doc_idx, doc in enumerate(docs):
        words = doc.split()
        # Find words matching target (case-insensitive)
        for word_idx, word in enumerate(words):
            # Strip punctuation for matching but keep original
            clean_word = re.sub(r'[^\w]', '', word).lower()
            if clean_word == target_token.lower():
                # Check we have enough context on both sides
                if word_idx < CONTEXT_WINDOW or word_idx >= len(words) - CONTEXT_WINDOW:
                    continue
                if len(words) < MIN_CONTEXT_LEN:
                    continue
                occurrences.append((doc_idx, word_idx, words))
                if len(occurrences) >= max_occurrences:
                    return occurrences

    return occurrences


def build_context_window(
    words: list[str],
    target_idx: int,
    window: int = CONTEXT_WINDOW,
) -> tuple[str, str, str]:
    """
    Extract left context, target, right context.
    Returns (left_str, target_word, right_str).
    """
    left_words = words[max(0, target_idx - window):target_idx]
    right_words = words[target_idx + 1: target_idx + window + 1]
    target_word = words[target_idx]

    return " ".join(left_words), target_word, " ".join(right_words)


def build_set_a(
    docs: list[str],
    target_tokens: list[str] = TARGET_TOKENS,
    n_per_token: int = N_CONTEXTS_PER_TOKEN,
) -> dict[str, ContrastSetA]:
    """
    Set A: for each target token, collect n_per_token distinct contexts.

    We shuffle occurrences before selecting so we don't always get
    the first N occurrences from the dataset (which might share topic).
    """
    contrast_sets = {}

    for token in target_tokens:
        print(f"  Building Set A for '{token}'...")
        occurrences = find_token_occurrences(docs, token, max_occurrences=500)

        if len(occurrences) < n_per_token:
            print(f"    WARNING: only found {len(occurrences)} occurrences for '{token}', "
                  f"need {n_per_token}. Skipping.")
            continue

        # Shuffle so we sample from across the corpus
        random.shuffle(occurrences)
        selected = occurrences[:n_per_token]

        samples = []
        for doc_idx, word_idx, words in selected:
            left_ctx, target_word, right_ctx = build_context_window(words, word_idx)
            full_ctx = f"{left_ctx} {target_word} {right_ctx}"

            sample = ContextSample(
                target_token=token,
                context=full_ctx,
                left_context=left_ctx,
                right_context=right_ctx,
                doc_index=doc_idx,
                char_offset=word_idx,  # word offset, not char, but naming kept for compat
                set_id="A",
            )
            samples.append(sample)

        contrast_sets[token] = ContrastSetA(
            target_token=token,
            samples=samples,
        )
        print(f"    → {len(samples)} samples collected")

    return contrast_sets


def find_template_opportunities(
    docs: list[str],
    candidate_tokens: list[str],
    n_templates: int = 5,
) -> list[tuple[str, str, str, list[str]]]:
    """
    For Set B we need context templates where multiple different tokens
    could plausibly sit. This is tricky to do automatically.

    Strategy: find contexts where ANY of our candidate tokens appear,
    then check which other candidate tokens could also appear there
    syntactically (we approximate this by looking for contexts that
    appear near multiple candidate tokens in the corpus).

    Honestly this is a bit of a hack. The cleaner approach would be
    hand-crafted templates, but I want to keep this data-driven.

    Returns list of (left_ctx, slot_marker, right_ctx, compatible_tokens).
    """
    # Collect left-context "signatures" → tokens that appear there
    # We use just the last 5 words as the left-context key to allow
    # some variation while still matching "similar" positions.
    left_ctx_to_tokens: dict[str, list[tuple[str, str]]] = defaultdict(list)

    for token in candidate_tokens:
        occurrences = find_token_occurrences(docs, token, max_occurrences=300)
        for doc_idx, word_idx, words in occurrences:
            left_ctx, target_word, right_ctx = build_context_window(words, word_idx, window=5)
            # Use last 3 words of left context as signature (more flexible)
            left_words = left_ctx.split()
            if len(left_words) >= 3:
                sig = " ".join(left_words[-3:]).lower()
                left_ctx_to_tokens[sig].append((token, right_ctx))

    # Find signatures where multiple different target tokens appear
    templates = []
    for sig, token_list in left_ctx_to_tokens.items():
        unique_tokens = list({t for t, _ in token_list})
        if len(unique_tokens) >= 4:  # at least 4 different tokens in same context
            # Pick the most common right context for this signature
            right_ctx_counts: dict[str, int] = defaultdict(int)
            for _, rc in token_list:
                # Normalize right context a bit
                rc_normalized = " ".join(rc.split()[:5])
                right_ctx_counts[rc_normalized] += 1

            most_common_right = max(right_ctx_counts, key=lambda k: right_ctx_counts[k])
            templates.append((sig, "[SLOT]", most_common_right, unique_tokens))

    if not templates:
        print("  WARNING: could not find natural template opportunities. "
              "Using synthetic fallback templates.")
        return _synthetic_templates(candidate_tokens)

    # Sort by number of compatible tokens (descending) and return top n
    templates.sort(key=lambda x: len(x[3]), reverse=True)
    print(f"  Found {len(templates)} template opportunities, using top {n_templates}")
    return templates[:n_templates]


def _synthetic_templates(candidate_tokens: list[str]) -> list[tuple[str, str, str, list[str]]]:
    """
    Fallback: hand-crafted templates where many common nouns/verbs slot in.
    These are deliberately generic to test whether the neuron responds to
    token identity vs. context.

    Templates are intentionally ambiguous / generic.
    """
    templates = [
        (
            "The old man stood by the",
            "[SLOT]",
            "and watched the sun go down",
            [t for t in candidate_tokens if t in ["bank", "water", "fire", "table", "head"]],
        ),
        (
            "She decided to",
            "[SLOT]",
            "early in the morning before anyone else",
            [t for t in candidate_tokens if t in ["run", "left", "right", "book"]],
        ),
        (
            "The city needs to",
            "[SLOT]",
            "new regulations to address the growing problem",
            [t for t in candidate_tokens if t in ["table", "left", "right", "book", "head"]],
        ),
    ]
    # Filter out templates with < 2 tokens
    templates = [(l, s, r, tokens) for l, s, r, tokens in templates if len(tokens) >= 2]
    return templates


def build_set_b(
    docs: list[str],
    candidate_tokens: list[str] = TARGET_TOKENS,
    n_slot_tokens: int = N_SLOT_TOKENS,
) -> list[ContrastSetB]:
    """
    Set B: same context template, different tokens in the [SLOT].

    We want to test whether neuron activations track token identity
    when context is held constant. If neuron X fires for "bank" but
    not "water" in the same template, it's tracking token identity.
    """
    print("Building Set B (same context, different tokens)...")
    template_opportunities = find_template_opportunities(docs, candidate_tokens)

    contrast_sets_b = []

    for left_ctx, slot_marker, right_ctx, compatible_tokens in template_opportunities:
        # Cap at n_slot_tokens
        selected_tokens = compatible_tokens[:n_slot_tokens]

        if len(selected_tokens) < 2:
            continue

        samples = []
        for token in selected_tokens:
            full_ctx = f"{left_ctx} {token} {right_ctx}"
            sample = ContextSample(
                target_token=token,
                context=full_ctx,
                left_context=left_ctx,
                right_context=right_ctx,
                doc_index=-1,  # synthetic/template-based
                char_offset=-1,
                set_id="B",
            )
            samples.append(sample)

        template_str = f"{left_ctx} {slot_marker} {right_ctx}"
        contrast_sets_b.append(ContrastSetB(
            template=template_str,
            left_context=left_ctx,
            right_context=right_ctx,
            tokens=selected_tokens,
            samples=samples,
        ))
        print(f"  Template: '{template_str[:60]}...' → {len(selected_tokens)} tokens")

    return contrast_sets_b


def save_samples(
    set_a: dict[str, ContrastSetA],
    set_b: list[ContrastSetB],
    output_dir: Path,
):
    """Save contrast sets to JSON for reproducibility."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Set A
    set_a_path = output_dir / "contrast_set_a.json"
    set_a_data = {}
    for token, cs in set_a.items():
        set_a_data[token] = {
            "target_token": cs.target_token,
            "n_samples": len(cs.samples),
            "samples": [asdict(s) for s in cs.samples],
        }
    with open(set_a_path, "w") as f:
        json.dump(set_a_data, f, indent=2)
    print(f"Saved Set A to {set_a_path}")

    # Set B
    set_b_path = output_dir / "contrast_set_b.json"
    set_b_data = []
    for cs in set_b:
        set_b_data.append({
            "template": cs.template,
            "left_context": cs.left_context,
            "right_context": cs.right_context,
            "tokens": cs.tokens,
            "n_samples": len(cs.samples),
            "samples": [asdict(s) for s in cs.samples],
        })
    with open(set_b_path, "w") as f:
        json.dump(set_b_data, f, indent=2)
    print(f"Saved Set B to {set_b_path}")


def print_summary(set_a: dict[str, ContrastSetA], set_b: list[ContrastSetB]):
    print("\n" + "="*60)
    print("CONTRAST SET SUMMARY")
    print("="*60)

    print(f"\nSet A ({len(set_a)} tokens, {N_CONTEXTS_PER_TOKEN} contexts each):")
    for token, cs in set_a.items():
        # Show one example context for sanity check
        ex = cs.samples[0]
        ctx_preview = ex.context[:80] + "..." if len(ex.context) > 80 else ex.context
        print(f"  '{token}': {len(cs.samples)} samples | ex: '{ctx_preview}'")

    print(f"\nSet B ({len(set_b)} templates):")
    for i, cs in enumerate(set_b):
        tmpl_preview = cs.template[:70] + "..." if len(cs.template) > 70 else cs.template
        print(f"  Template {i}: '{tmpl_preview}'")
        print(f"    Tokens: {cs.tokens}")

    # Quick sanity: check for duplicate contexts in Set A
    for token, cs in set_a.items():
        contexts = [s.context for s in cs.samples]
        n_unique = len(set(contexts))
        if n_unique < len(contexts):
            print(f"\n  WARNING: Set A '{token}' has {len(contexts) - n_unique} duplicate contexts!")

    print("\nSanity check: first Set A sample for 'bank':")
    if "bank" in set_a:
        for i, s in enumerate(set_a["bank"].samples[:3]):
            print(f"  [{i}] ...{s.left_context[-30:]} [{s.target_token}] {s.right_context[:30]}...")


def load_contrast_sets(data_dir: Path) -> tuple[dict, list]:
    """Load previously saved contrast sets. Used by experiment scripts."""
    set_a_path = data_dir / "contrast_set_a.json"
    set_b_path = data_dir / "contrast_set_b.json"

    if not set_a_path.exists() or not set_b_path.exists():
        raise FileNotFoundError(
            f"Contrast sets not found in {data_dir}. Run sample_contexts.py first."
        )

    with open(set_a_path) as f:
        set_a_raw = json.load(f)
    with open(set_b_path) as f:
        set_b_raw = json.load(f)

    # Reconstruct dataclasses
    set_a = {}
    for token, data in set_a_raw.items():
        samples = [ContextSample(**s) for s in data["samples"]]
        set_a[token] = ContrastSetA(target_token=token, samples=samples)

    set_b = []
    for data in set_b_raw:
        samples = [ContextSample(**s) for s in data["samples"]]
        set_b.append(ContrastSetB(
            template=data["template"],
            left_context=data["left_context"],
            right_context=data["right_context"],
            tokens=data["tokens"],
            samples=samples,
        ))

    return set_a, set_b


if __name__ == "__main__":
    set_seeds(SEED)

    # Output goes to data/processed/ relative to project root
    # Assuming this script lives at src/data/sample_contexts.py
    project_root = Path(__file__).parent.parent.parent
    output_dir = project_root / "data" / "processed"

    print(f"Output directory: {output_dir}")
    print(f"Random seed: {SEED}")
    print(f"Target tokens: {TARGET_TOKENS}")
    print(f"Contexts per token (Set A): {N_CONTEXTS_PER_TOKEN}")
    print(f"Context window: ±{CONTEXT_WINDOW} words")
    print()

    docs = load_wikitext(split="train", max_docs=MAX_DOCS_TO_SCAN)

    print("\nBuilding Set A...")
    set_a = build_set_a(docs, TARGET_TOKENS, N_CONTEXTS_PER_TOKEN)

    print("\nBuilding Set B...")
    set_b = build_set_b(docs, TARGET_TOKENS, N_SLOT_TOKENS)

    print_summary(set_a, set_b)

    save_samples(set_a, set_b, output_dir)

    print("\nDone. Next: run src/experiments/context_sensitivity_score.py")