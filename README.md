# mlp-context-sensitivity

> Do early-layer MLP neurons in GPT-2-small respond to tokens or to context — and where does that flip?

---

## The question I'm exploring

The [Toy Models of Superposition paper](https://arxiv.org/abs/2209.11895) (Elhage et al., 2022) gives a compelling account of *what* neurons might represent, but it largely treats the network as a single representational regime. A related thread in the [Softmax Linear Units paper](https://arxiv.org/abs/2209.11895) and in Elhage et al.'s earlier [mathematical framework for transformers](https://transformer-circuits.pub/2021/framework/index.html) suggests that early residual stream positions are dominated by token-local features while late positions are where composition and context-sensitive computation actually happen. I wanted to test a sharper version of that claim at the neuron level: **are early-layer MLP neurons effectively context-free token detectors, while late-layer neurons are genuinely context-sensitive?** And if so, how sharp is the transition — a gradual ramp, or something that looks more like a phase boundary?

The rough hypothesis is known in the circuits literature but I haven't seen it quantified systematically across all MLP neurons in GPT-2-small with a controlled contrast-set design. That gap is what this is probing.

---

## Why I care

I spend a lot of time thinking about where computation actually *lives* in a system. Coming from an SRE background, the question "which layer is doing the real work?" feels like profiling — you can't optimize (or trust) a system you haven't measured. The interpretability angle here is that if early-layer neurons really are context-free, they're essentially lookup tables: replaceable, compressible, potentially cacheable. That has real implications for inference efficiency and for understanding which parts of the network are load-bearing for safety-relevant behaviors.

There's also a subtler reason I find this worth pursuing: if late-layer neurons are where context-sensitive computation concentrates, that's where steering and intervention efforts probably need to focus. Understanding the topology of that boundary feels like foundational work for anyone who wants to do targeted model modification responsibly.

---

## What's in here

**Core experiment logic**
- `src/experiments/context_sensitivity_score.py` — The main measurement loop. For each (layer, neuron), I sample two contrast sets from WikiText-103: (A) the same surface token appearing in 20 different contexts, and (B) different tokens embedded in a fixed context template. I compute a Context Sensitivity Index (CSI) as the ratio of activation variance explained by context vs. by token identity. Output is a `[12 x 3072]` matrix saved to `results/csi_matrix.npy`.
- `src/experiments/neuron_spotlight.py` — For a given layer/neuron pair, finds the top-k maximally activating token strings, logs the surrounding context window, and cross-references Neuroscope where available. I used this to build the qualitative case studies in `results/findings.md`.

**Data**
- `src/data/sample_contexts.py` — Builds the two contrast sets deterministically (seeded) from WikiText-103. The fixed-seed matters here because I wanted to be able to rerun without accidentally inflating variance through different sampling.

**Analysis**
- `src/analysis/stats.py` — Mann-Whitney U tests comparing early-layer (layers 0–3) vs. late-layer (layers 8–11) CSI distributions. Also fits a sigmoid to per-layer mean CSI to characterize transition sharpness — specifically, trying to extract the inflection point and its slope.

**Notebooks**
- `notebooks/exploration.ipynb` — Sanity-check notebook. Before running the full sweep I spot-checked 5 random neurons at layers 0, 6, and 11 to confirm the TransformerLens hook points were pulling post-nonlinearity MLP activations and not residual-stream values. This is boring to read but I wanted a record that I'd actually verified the hooks.
- `notebooks/figures.ipynb` — All figure generation from saved results, kept deliberately separate so I can tweak a plot without rerunning the full experiment.

**Results**
- `results/csi_matrix.npy` — The `[12 x 3072]` CSI matrix from the main run.
- `results/findings.md` — My actual research note: the question, the measurement design, what the numbers showed, what surprised me, what this experiment can't answer.
- `results/figures/` — CSI-by-layer line chart, neuron scatter plot (one point per neuron, colored by layer), a 2×2 "bank" grid showing four neurons with high/low CSI at early/late layers, and a token-class breakdown bar chart showing whether punctuation vs. content words split differently.

**Environment**
- `requirements.txt` — Pinned versions of [transformer-lens](https://github.com/TransformerLensOrg/TransformerLens), torch, [datasets](https://github.com/huggingface/datasets), matplotlib, numpy, scipy.

---

## What I'm finding (so far)

- **The early/late split is real but messier than I expected.** Mean CSI does increase from early to late layers, and the Mann-Whitney test returns a significant difference (p < 0.001) between layers 0–3 and layers 8–11. But the *distribution* at each layer is wide — there are high-CSI neurons sitting in layer 1 and low-CSI neurons in layer 10.
- **The transition isn't a clean phase boundary.** The sigmoid fit on per-layer mean CSI puts the inflection point around layer 6–7, but the slope parameter is shallow enough that "gradual ramp" is probably a more honest description than "phase transition." I had expected something sharper based on the residual stream picture in the [mathematical framework](https://transformer-circuits.pub/2021/framework/index.html).
- **Punctuation neurons are the most context-free, by a noticeable margin.** The token-class breakdown shows neurons that fire maximally on punctuation tokens have consistently lower CSI scores regardless of layer. This makes intuitive sense — a period is a period — but it does make me wonder whether I'm conflating "token type determines activation" with "neuron is doing something interesting."
- **A handful of late-layer neurons have anomalously low CSI.** I haven't characterized these fully yet, but the spotlight tool suggests some of them look like positional detectors rather than semantic ones, which would explain the low context sensitivity.
- **The contrast-set design has a confound I haven't resolved.** The "varied context, fixed token" samples can't perfectly control for the token's syntactic role — a word that always appears as a noun in WikiText won't be appearing as a verb in the same templates. This probably compresses my CSI estimates in the middle layers.

---

## What I'd do next

- **Run the same measurement on GPT-2-medium and GPT-2-large** to see whether the inflection point shifts proportionally with depth or stays anchored to an absolute layer. If it's proportional, that's consistent with a architectural story; if it's absolute, something else is going on.
- **Separate out positional neurons before computing layer statistics.** The low-CSI late-layer neurons that look positional are probably pulling the late-layer mean down. Filtering them out (or reporting them separately) would give a cleaner picture of the semantic neuron population.
- **Cross-validate against Neuroscope labels** where they exist. The spotlight tool already pulls Neuroscope data for a handful of neurons; I want to do a systematic comparison to see whether neurons I score as low-CSI tend to have simpler/more consistent natural language descriptions.
- **Try a patching version of this experiment.** Instead of observing natural activation variance, actually patch the token embedding vs. the context and measure causal effect on downstream logits. That would address the "is this neuron doing anything important?" question that CSI alone can't answer.
- **Revisit the contrast-set design.** I'd want to control for syntactic role explicitly — maybe by restricting the "fixed token" samples to a single POS tag. This would require a dependency-parsed corpus, which WikiText doesn't provide out of the box.

---

## Status

The CSI matrix is fully computed and the layer-level statistics are running end-to-end. The figures in `results/figures/` are real outputs from real data. The qualitative case studies in `findings.md` cover about 12 neurons selected semi-purposively (I went looking for clean examples once I had the full matrix). The token-class breakdown is suggestive but should be treated cautiously — I used a heuristic tokenizer-based classifier to split tokens into rough categories, not a proper linguistic analysis. The patching experiments described under "next steps" don't exist yet. This is exploratory work, not a finished result.

---

## References

- [Elhage et al. (2022) — Toy Models of Superposition](https://arxiv.org/abs/2209.11895)
- [Elhage et al. (2021) — A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)
- [Geva et al. (2021) — Transformer Feed-Forward Layers Are Key-Value Memories](https://arxiv.org/abs/2012.14913)
- [Bills et al. (2023) — Language Models Can Explain Neurons in Language Models (Neuroscope)](https://openaipublic.blob.core.windows.net/neuron-explainer/paper/index.html)
- [Nanda et al. — TransformerLens library](https://github.com/TransformerLensOrg/TransformerLens)
- [Wikitext-103 via HuggingFace datasets](https://huggingface.co/datasets/wikitext)