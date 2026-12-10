# The Attention Geometry Program — One-Screen Overview

*A measurement program on the lag structure of trained transformer attention.
Every claim below is either a pre-registered measurement, a published kill, or
labeled as interpretation. Rewritten August 9, 2026 at current strength — the
two-population result (exp-109) and the theory-of-A reduction chain
(exp-110 through exp-113) changed what the program's central number describes,
and this file now says so at the top rather than in an addendum.*

*Last updated: December 10, 2026 (adjacent-program note added: TAF object-mismatch paragraph; no measurement changes).*
*Prior update: October 12, 2026 (exp-172 added: ladder score decomposition — rotary-PE models (70m, 6 checkpoints, natural + sentence-shuffled); gap share 0.99–1.01 for all 65 census heads; absolute-key share ~0; H4 null (natural vs shuffled not discriminable at n=12 vs 6). T1 restatement thread 11 experiments.)*

---

## Read this first: what the measured object is

The program's central observable is **Δ_A**, fitted from a head's
**ensemble-averaged** attention profile over lag. Two facts about that object
were established this week, and both condition everything below.

**Δ_A is a weights×input object, not a property of a trained head.** The same
head's fitted exponent varies by more than 4× across input distributions
(L2H1: 0.173 under WikiText, 0.268 under random tokens, 0.757 under
TinyStories), and the population that lands in the Δ ≈ 0.25 window reorganizes
completely across corpora. Every published census number in this program is
internally consistent, because all of them were measured under one frozen
protocol — but **the protocol is constitutive of the measured object**.
Forward-going, the correct phrase is "Δ_A under the frozen random-token
census," never "the head's Δ." (exp-107)

**The power law is a property of the ensemble, not of any attention pattern.**
No individual attention row is a power law — anywhere, in any input regime,
native or not. Median per-row window R² on the native pairs is 0.046–0.249
(structural) and 0.050–0.204 (semantic); the maximum observed anywhere is
0.484. A single row is dominated by O(1) per-token structure (log-attention
variance 0.7–4.7 nats² at fixed lag, against a trend whose variance across the
window is 0.12–0.27), and that scatter is exact token-realization dependence,
not sampling noise. The power law emerges after roughly **30–220 pooled rows**
depending on the head. Forward-going documents must not write
A(i,j) ~ |i−j|^(−2Δ) as a statement about entries. (exp-111)

**Vocabulary discipline (adopted August 8, 2026).** "SYK-near" and "conformal
heads" were conclusions wearing the clothes of names. This file uses
**Δ-window** for the measured population (Δ_A ∈ [0.20, 0.30], R² ≥ 0.90) and
**slow-decay population** for the broader set. Published papers stay as they
are — this program does not back-edit — but nothing new inherits the names.

**Adjacent measurement program — Marín's Thermodynamic Attention Framework (TAF).** Marín Muñoz (2026, Zenodo [10.5281/zenodo.19826343](https://zenodo.org/doi/10.5281/zenodo.19826343)) derives a closed-form exponent γ for the geometric centroid of the full attention distribution (all heads, all layers, all prompts) in RoPE models, using a max-ent constraint on E[log d]. For Pythia-family models, their predicted centroid falls at γ_Padé ≈ 0.67–0.75; empirical MAE 4.3% across 35 models. This is a structurally different object from Δ_A. Our Δ-window subpopulation in Pythia (exp-118, text-native census) carries Δ_med ∈ [0.24, 0.28] — the centroid is pulled above this by steep/local heads (~70–75% of heads that do not qualify for the Δ-window). TAF's formula requires the RoPE base frequency θ and is undefined for GPT-2; our canonical Δ_med ≈ 0.249 in GPT-2 (exp-007, AbsPE) confirms that whatever mechanism produces the Δ ≈ D/4 attractor operates without RoPE geometry. The two programs are non-overlapping: different observables (subpopulation vs centroid), different PE scope (architecture-independent vs RoPE-required), and the census slope in our protocol is absolute-key-position drift rather than the relative-distance law TAF is built on (exp-138; pending T1 restatement). Two notes with the full object-mismatch analysis and contact assessment: [`notes/2026-10-20_marin_taf_comparison.md`](notes/2026-10-20_marin_taf_comparison.md), [`notes/2026-11-08_marin_taf_comparison.md`](notes/2026-11-08_marin_taf_comparison.md). *[measured claims attributed above; comparison is interpretive]*

## The one-paragraph version

Under a fixed measurement protocol, a subpopulation of attention heads in
trained transformers shows an ensemble-averaged lag profile that fits a power
law, with median exponent Δ_A ≈ 0.25 on the high-R² subset; re-initialized
controls show essentially none. Δ_A flows toward that value along **three
independent axes of depth** — architectural layers, training steps, and pure
inference-time recurrence on frozen weights. Forming the population requires
training on natural language with intact referential binding at story scale
(the property earlier documents called "world-referring" — see the vocabulary
note in the formation section): corpora engineered to match language's
statistics fail, hierarchical grammar about nothing fails, and the
statistical shadow of natural language fails while carrying *more* long-range
mutual information than the natural corpus. The exponent is causally editable
per head, and the edit propagates to task behavior bidirectionally. What Δ ≈
0.25 *means* is currently open: the identification with the SYK conformal
dimension ran through a bridge that broke this week, and the program is now
building an account of the exponent on the attention kernel's own terms.

## Two populations, one attractor

The census protocol uses random tokens. Measuring the same model on natural
text finds a Δ-window population too — **and it is a completely different set
of heads.**

| | Random tokens | TinyStories | WikiText-103 |
|---|---|---|---|
| **Structural population** (5 heads, L2–L10) | **0.21–0.30, R² 0.91–0.97** | 0.37–0.76 (UV) | 0.16–0.29, R² 0.87–0.91 |
| **Semantic population** (16 heads, 13 of them L9–L11) | 0.27–0.55 (UV, poor R²) | 0.45–0.75 (UV) | **0.23–0.30, R² 0.91–0.97** |

*Here "structural" and "semantic" mean **random-native** and **text-native**:
which measurement input brings that population into the window, on one fixed
trained model. The July 18 exp-086 note uses the same two words for a
different test (training corpus, not measurement input) — see the naming
caution under "What stands," and harvest-note item H-3.*

**Jaccard(structural, semantic) = 0.000** across all 144 GPT-2 heads. Not a
small overlap — no shared head at all. Each population reaches Δ ≈ 0.25 in
exactly one input regime and goes UV in the other two. TinyStories drives
*both* populations UV, which is the sharpest diagnostic in the table: it is
world-referring language whose world is too small and too repetitive to
support structure at the [8, 256]-token scale.

### Cross-family generalization of the text-native population (exp-118, 2026-08-11)

The text-native population was previously unmeasured outside GPT-2 small. exp-118
measured it across five additional models under the same WikiText-103 protocol:

| Model | Arch | PE | n_wiki | Δ_med | deepest-50% fraction |
|---|---|---|---|---|---|
| GPT-2 small (replication) | GPT-2 | learned | **16**/144 | 0.264 | **94%** |
| GPT-2 medium | GPT-2 | learned | **59**/384 | 0.262 | **80%** |
| Pythia-70m | NeoX | RoPE | **2**/48 | 0.260 | 50% |
| Pythia-160m | NeoX | RoPE | **3**/144 | 0.280 | 33% |
| Pythia-410m | NeoX | RoPE | **16**/384 | 0.243 | 38% |
| Pythia-1.4b | NeoX | RoPE | **5**/384 | 0.258 | 0% |

Three findings, stated at their own strengths:

- **Measured (P1 confirmed):** The text-native Δ-window population exists in every
  model tested — two architecture families (GPT-2/learned PE; Pythia/RoPE), four scales
  (70M to 1.5B). It is not a GPT-2-small artifact.
- **Measured (P4 confirmed):** Δ_med ∈ [0.24, 0.28] in all six models. The attractor
  value is protocol-independent: found under both random-token and WikiText inputs, across
  architectures and positional encoding types. This makes Δ ≈ 0.25 harder to dismiss as
  a measurement-protocol artifact than one input regime would.
- **Measured (P2 partial):** Deep-layer concentration (semantic population in the deepest
  layers) holds within the GPT-2 family (94% and 80% of text-native heads in the deepest
  50% of layers) but not in Pythia/RoPE models, where the text-native population is spread
  across layers — and in Pythia-1.4b, concentrated in the earliest layers (L1–L3 of 24).
  Layer distribution is architecture-specific; the Δ value is not.

*(exp-118; 2026-08-11)*

### 2D dimensional test: vision transformer census (exp-120, 2026-08-12)

The melonic derivation (T3) predicts Δ = D/q. For D=1 (1D token sequences), Δ = 1/4 ≈ 0.25 —
confirmed across six model families. The first out-of-sample dimensional test: does a Vision
Transformer on a 2D patch grid (D=2) show Δ ≈ 0.50 = 2/4?

**Protocol:** `google/vit-base-patch16-224` (12 layers, 12 heads, 14×14 = 196 patches). 50
CIFAR-10 test images resized to 224×224. Distance metric: 2D Euclidean on the patch grid.
Same OLS log-log fitting and R²≥0.90 threshold as 1D census. Δ-window: [0.45, 0.55].
Control condition: random Gaussian patches, same model and protocol.

**Results:**

| Condition | R²≥0.90 heads | In 2D window | 2D Δ_med |
|---|---|---|---|
| Natural images (CIFAR-10) | 85/144 | **8/144** | **0.513** |
| Random patches (control) | 29/144 | 2/144 | 0.529 |

**Prediction verdicts:**
- P1 (2D population exists): **CONFIRMED** — 8 heads in [0.45, 0.55]
- P2 (Δ_med ∈ [0.40, 0.60]): **CONFIRMED** — Δ_med = 0.513, prediction 0.50
- P3 (random control < 1 head): **DEAD** — 2 random heads qualify; position embedding structure contributes independently of content
- P4 (2D > 1D by > 0.05): **CONFIRMED** — 0.513 − 0.25 = 0.26

**Layer pattern:** 2D window population concentrated in early-to-middle layers (L0: 3, L1: 2,
L5: 3). Deep ViT layers (L7–L11) show Δ → 0 or negative — opposite depth-concentration from
1D GPT-2. This likely reflects ViT's layer specialization: early layers do global spatial
patching; deep layers attend to task-relevant features.

**What this establishes:** The Δ = D/4 dimensional prediction holds numerically across a factor
of two (0.51 vs 0.25). P3's failure adds a necessary qualification: of the 8 qualifying heads,
at least 2 are driven by the learned position embedding structure rather than content — the full
8-head natural-image population is an upper bound on the content-driven 2D signal.

**Verdict: PARTIAL.** The dimensional shift is confirmed; strict content-dependence is not.

*(exp-120; 2026-08-12)*

### P3 follow-up: the content-only population is clean (exp-121, 2026-08-12)

A head-identity analysis (exp-121) resolved the P3 ambiguity. The 2 random-patch qualifying
heads are L1H1 (Δ=0.545) and L3H0 (Δ=0.514). The 8 natural-image qualifying heads are
L0H2, L0H3, L0H6, L1H0, L1H8, L5H1, L5H6, L5H8. **The intersection is empty.** The
position-embedding-driven route (2 heads) and the content-driven route (8 heads) are
architecturally separated into distinct heads.

This means: the 8 natural-image 2D-window heads constitute the *clean* content-only signal for
T3's dimensional prediction — none of them also fire under random patches. The P3 failure means
there is a separate position-embedding-driven mechanism in 2 other heads, not that any of the
8-head content signal is contaminated.

*(exp-121; 2026-08-12; analysis-only, reads exp-120/results.json)*

## Three axes of depth

All measured with the frozen random-token census as the instrument. Whether
the populations they track are the random-native population in the sense above
has not been checked outside GPT-2 small — do not assume it.

| Depth axis | What varies | What's held fixed | Result |
|---|---|---|---|
| Architectural layers | parameters per layer | training recipe | Δ_A flows 0.70 → 0.25 with depth (GPT-2, foundation paper) |
| Training time | weights at every step | architecture | Δ-window count grows monotonically; q=2 plateau en route (exp-014 first; exp-086) |
| Inference-time recurrence | **nothing** | weights *and* architecture | Δ_med → 0.239, monotone, saturating; randomized weights: frozen (exp-089) |

The inference-time axis was re-tested on a second looped architecture
(Ouro-1.4B, full-stack weight-shared loop; exp-090, pre-registered July 21):
**PARTIAL** — the pre-registered pooled criteria failed (Ouro's bulk attention
is not power-law), while the high-R² subpopulation flows to 0.25 from above
(ρ = −0.976, exploratory). The population *grows* through the recurrence range
where Ouro's task performance is documented to collapse; the geometry does not
track that collapse. Both controls froze at the same substrate value
(Δ_med ≈ 0.1687) across architectures.

## The formation ladder — what induces the geometry

All rungs: identical architecture (70m GPT-NeoX, 6L/8H), optimizer, token
budget (1.05B), and frozen census protocol. Formation criterion ≥ 10/48 heads.

| Training corpus | Has | Slow-decay heads | Deep (L3–L5) | Forms? |
|---|---|---:|---:|---|
| Markov chain (C-SR) | short-range statistics | 0/48 | 0 | no |
| Quantized fGn ×3 (C-PL15/25/40) | language-matched power-law MI | 0–5/48 | — | no |
| Recursive PCFG (C-PCFG) | hierarchy + long-range deps, matched MI | 0/48 | 0 | no |
| **Model-generated text (C-generated, 3 seeds)** | full statistical fingerprint of a model that had the geometry — and *more* long-range MI than natural text | 3–7/48 | 1–2 | **no ×3** |
| **Sentence-shuffled natural text (C-NAT-shuf, 3 seeds)** | sentence-level world-reference, cross-sentence order destroyed | 8–9/48 | 2 ×3 | **partial ×3** (exp-091) |
| Natural text (TinyStories, 3 seeds) | reference to a persistent world, in order | 11–15/48 | 4–7 | **yes ×3** |

**Corpus functional gate (exp-144, September 16 2026):** The coupling-magnitude
gate m₂ (IDF-weighted word-type Gram spectrum) now measured on all three text-like
rungs: C-alien 0.74, C-generated 7.55, C-NAT 13.17. A monotonic ordering holds
across both m₂ and formation — m₂ is a graded predictor, not a binary switch.
The shadow corpus (C-generated) lands at 0.57× C-NAT in m₂, substantially above
C-alien (0.056×), which is consistent with its intermediate formation (7/48 vs
0/48 and 11–15/48). The m₂ formation threshold is bracketed at ~7.55–13.17.
Paper 6 §4.3 requires a correction: the gate is not blind to the distinction but
gives a graded signal rather than the binary separation the §4.3 conditional assumed.

> **Correction (September 23, 2026): the "monotonic ordering" above compares
> mismatched counts, and does not hold.** The formation figures set C-alien's
> *in-window* count (0/48 — at this 70m rung every corpus, natural text included,
> has none) beside the other corpora's *power-law-head* counts (7/48; 11–15/48).
> With one metric throughout, C-alien (m₂ ≈ 0.74) forms 10 power-law heads and 3
> deep ones (exp-097), and C-alien-rich (m₂ ≈ 0.69) forms 14 and 6 — the
> natural-text band (exp-099) — while the shadow (m₂ = 7.55, about ten times
> C-alien's) forms 3–7 and 1–2 (exp-085). Coupling magnitude does not track
> formation across the text-like corpora. The pre-registered **H_blind** reading
> stands: the shadow's formation failure appears in no corpus statistic yet
> measured, m₂ included — which is the §4.3 conditional's antecedent, so the
> "graded" replacement proposed above should not go into Paper 6. (The shadow's
> ratio to natural text is 0.57 against the exp-144 reference, or ≈ 0.97 against
> the 7.81 recorded in exp-099; the pipelines differ — exp-144 caveat 1.) What
> the C-alien series does show: a causally rule-bound synthetic world with
> persistent entities and no real-world grounding forms the deep population at
> the natural-text level, but its exponent stays steep (Δ_med 0.73–1.04, against
> natural text's ~0.17 at this rung). Found while checking exp-144 against its
> sources.

Statistics fail. Grammar fails. The statistical shadow of world-bound language
fails *while overshooting the statistics*. Three non-overlapping bands:
engineered ≤ 5, shuffled 8–9, natural 11–15. Anatomy across the text-like
rungs, replicated at every shuffled seed: a **layer-0 shallow-exponent
backbone** (~6–8 heads, Δ_A ≈ 0.10–0.17) forms on all of them; the **deep
population (layers 3–5)** is what separates the rungs — natural text grows 4–7
deep heads, and both deformations (removing world-grounding, removing
cross-sentence order) cut it to exactly ~2.

Honest scale caveat: at this 70m/1B-token rung *no* corpus, natural text
included, produces Δ-window heads; the matured population in this program's
record comes from Pile-scale training. The ladder measures formation onset,
not the matured fixed point. Open conjecture, not measured: the deep
population here may be the small-model analog of the semantic population above
(exp-062, exp-084, exp-085, exp-091; each pre-registered).

### The story-scale ladder — at what scale does the story operate

*Surfaced August 10, 2026. Five completed, pre-registered rungs — exp-091,
exp-092, exp-093, exp-094, exp-096 — sat verdict-registered in the registry
without reaching any reader-facing document; the coherence check found them
while the direction document was describing this question as open.*

These rungs decompose the natural-text rung of the ladder above: identical
architecture, token budget, and census protocol; the same TinyStories corpus;
what varies is how much of each story's ordering survives. The discriminating
observable is the **deep population** (L3–L5 heads, R² ≥ 0.90); the layer-0
backbone (~7–8 shallow-exponent heads) is stable on every rung and is
insensitive to ordering at every scale tested.

| Condition | Intact ordered chunk | n_deep (med.) | n_conf (med.) | Seeds |
|---|---|---:|---:|---|
| Sentence shuffle (exp-091) | 1 sentence | 2 (exactly 2/seed) | 9 | 3 |
| Block-2 shuffle (exp-092) | 2 sentences | 1 | 9 | 3 |
| Quarter-story shuffle (exp-094) | ~2 sentences, story-cut | 1 | 10 | 3 |
| Block-3 shuffle (exp-092) | 3 sentences | 2 | 9 | 3 |
| Half-story swap (exp-093) | ~4–5 sentences, arc reversed | 3 | 12 | 5 |
| Entity anonymization (exp-096) | full arc, names → CHAR*n* | 4 | 14 | 3 |
| Natural text (exp-062, reference) | full story | 5–7 | 11–15 | 3 |

Every rung was registered before its data, and two declared priors died on
the way — exp-092's monotone-recovery prior and exp-093's flat prior — which
is the method working. Read together:

- **Recovery of the deep population begins between ~3 and ~4–5 sentences of
  intact causal chain.** Blocks of 2–3 sentences do nothing (medians 1–2, at
  or below the sentence-shuffle floor); half-story chunks begin recovery
  (median 3, held at 5-seed robustness).
- **Story-structural boundaries do not compensate for short chunks.**
  Quarter-story blocks cut at story-internal boundaries perform like
  globally-cut 2-sentence blocks (median 1). Chunk length, not
  where-the-story-was-cut, is the variable at this scale. (exp-094)
- **A sub-arc component is real.** Half-story recovery happens with the
  global arc *maximally* disrupted — every story's resolution precedes its
  setup — so contiguous local coherence at ~4–5 sentences does work no
  smaller block can. (exp-093)
- **But no rung short of the whole arc reaches natural text.** The full deep
  population (5–7) forms only under beginning-to-end order. Two components:
  a sub-arc one recoverable by half-story chunks, and an arc component
  requiring the story whole.
- **Cross-story entity naming carries ~1–3 deep heads, not the driver.**
  Anonymizing every name to per-story CHAR1/CHAR2 tokens — within-story
  persistence kept, cross-story prototypes destroyed — with full ordering
  preserved costs the deep population 1–3 heads (median 4 against natural
  text's 5–7) while total count (14) and backbone stay in the natural band.
  Within-story referential persistence, not name identity, is the bulk of
  the driver. (exp-096)

Scale caveats travel with the parent ladder: 70m/1B-token formation onset,
one architecture class, TinyStories only.

**The concept under the name.** These rungs sharpen a question about the
ladder's central term. "World-referring" was always an imperfect name for the
load-bearing property: every corpus in the ladder is *fiction* — nothing in
TinyStories corresponds to an actual state of the world — and exp-096 shows
the driver survives anonymization of the very names that do the referring.
What the ladder manipulates and measures is language's **faithfulness to a
persistent structured referent across the arc of a story**: entities that
persist, causal order that holds, reference that does not let go before the
arc closes. Forward-going, this file names the property **referential binding
at story scale** ("bound narrative" where brevity matters). "World-referring"
remains in the published papers, which this program does not back-edit. One
adjacent inference-time result belongs beside this note so it is not
misremembered as a formation result: on a *trained* GPT-2, the measured
geometry is robust to whether the measurement input is world-referential or
meta-linguistic prose (registered verdict H_INERT, count differences below
every pre-registered threshold; directionally N > ML but below detection).
The binding constraint is about **formation**; the trained geometry does not
require worldly content at measurement time. (exp-095)

## What stands (measured)

- **The G⁴ identification is a solvable-limit result, not the trained-model
  regime.** Linearization holds for σ ≲ 0.2 (boundary ≈ 0.3) and fails at
  standard init (σ ~ 1), independently of d_k — Var(s) does not fall with head
  dimension. At σ = 1, depth without LayerNorm runs away (14,443× at L=8);
  Pre-LN tames it (147×, per-layer ratio decelerating). (exp-002–005;
  `notes/2026-03-09_numerical_results.md`)
- **The census.** Trained softmax LMs show a slow-decay head population with
  median Δ_A ≈ 0.25 on the high-R² subset under the random-token protocol
  (GPT-2 0.249, GPT-2-medium 0.259, OLMo-7B 0.265, GALA-7B 0.260);
  re-initialized controls show ~zero. One script reproduces this in minutes:
  [`replication/`](replication/). The power law lives in A, not the hidden-state
  kernel (which homogenizes with depth). Randomizing GPT-2 positional embeddings
  keeps the power-law head count and shifts median Δ_A 0.25 → 0.10 — weights
  make the law, PE tunes the exponent (exp-012). Founding writeup:
  `notes/2026-03-24_numerical_results.md` (exp-006–014).
- **The geometry forms without softmax, and the readout function moves the
  number.** GALA-7B is Apple's 7B *sigmoid-attention* model. Its
  sigmoid-trained checkpoint, read out with plain row normalization
  σ(logit)/Σσ(logit), shows **378/1024 power-law heads, Δ_med = 0.265, 210 in
  the Δ-window** — the cleanest per-layer profile in the record (10–19 heads in
  every one of 32 layers, no artifact layers). Training under sigmoid attention
  does not prevent the log-distance structure from forming. Raw *unnormalized*
  sigmoid shows nothing (2/1024, Δ_med 7.44), and that is a **readout artifact
  rather than a physical absence** — the census measures probability-mass decay
  and so presupposes a normalized row. Conclusion, from the experiment's own
  June 10 adjudication: **row-normalization is load-bearing; the exponential is
  not.** *Held at its real strength:* on GALA-7B the two normalizations bracket
  1/4 (0.223 vs 0.260), but on GPT-2 they do not (0.234 vs 0.249, both below),
  so what replicates is the **shift direction**, not the bracketing. And the
  cleanest way to read the whole thing is as a third measurement-dependence of
  Δ_A alongside input distribution (exp-107) and pooling depth (exp-111): the
  same weights and the same inputs give 0.223 or 0.260 depending only on the
  readout function. (exp-041/042/043)
- **The substrate/signal split.** GOE eigenvalue statistics of W_QK are
  universal and *structural* (present at random init, init-scheme- and
  d_k-independent). Scale check: Pythia-1.4b r_mean = 0.5235, 0.012 from the
  GOE reference, layer-flat (exp-051). Δ_A is training-induced and selective.
  Log-distance q·k geometry is the universal substrate; the exponent is the
  trained functional layer on top of it.
- **Two head populations — a long-standing distinction, now sharply
  measured.** Heads reachable on random input (a layer-zone property, L1–L4 in
  small models; early-burst count scales as N^0.435 across model sizes) versus
  heads that form only under natural language and track long-range content.
  The generational-transmission failure kills precisely the second kind.
  exp-109's disjointness result is the sharpest measurement of this split.
  **Naming caution:** the July 18 exp-086 analysis used "structural" for a
  *narrower* category — heads reaching the window under two different training
  corpora — which is a different test from exp-109's (one fixed model, two
  measurement inputs). Whether the two distinctions pick out the same
  underlying thing is open and testable; do not treat the labels as
  interchangeable across those two notes.
- **Causal handle.** Low-rank QK positional-subspace edits move a head's
  measured Δ_A (ρ = 0.82, 24/24 signs, sham-controlled) and propagate to
  lost-in-the-middle task accuracy **bidirectionally** (deepen: Pythia-1.4b +
  vicuna-13b; shallow: vicuna-13b where headroom exists), head-specific under
  matched-control shams. With the entropy-gap leg withdrawn (below), this and
  cross-family replication are the two legs under "the exponent is not a
  fitting artifact." Supporting chain, previously undelivered: the joint
  (Δ, λ) implied-valley predictor beats Δ alone on three confirmatory models
  (ρ = 0.753 / 0.887 / 0.979; exp-067); keyword retrieval is induction-copy
  ceiling and reverse-lookup is primacy-decay, so the valid testbed is
  embedded-prose at long context (exp-069); context-length dilution of primacy
  is large at intermediate depth (range 0.215 at 6 layers vs 0.0065 at full
  depth; exp-074); flattening the eight locked heads costs ΔNLL = +0.00136
  nats/token on WikiText, below noise — a clean win, not a quality tradeoff
  (exp-075). Task generalization still fails (exp-076, below).
- **BCFT boundary form, derived.** The causal mask is a boundary; method of
  images derives the 3-parameter fit form, and the ubiquitous *attention sink*
  is the boundary one-point function (λ > 0 in 95% of slow-decay heads).
  Architecture can send the same PE family to the trivial fixed point:
  GPT-Neo-2.7B global layers (ALiBi, alternating global/local) have
  Δ_med = 0.101, 144/164 heads below 0.15, 1/164 in [0.20, 0.30]; OLMo-7B
  (ALiBi, uniform full attention) sits at 0.265. The clean ALiBi reference is
  OLMo, not GPT-Neo (exp-044). Among full-attention models the PE ordering
  under the BCFT protocol is RoPE 0.358 > RoPE+SWA 0.298 > ALiBi 0.265 >
  learned 0.249 — a different estimator from the census (exp-036). April BCFT
  files truncated at deep layers by fp16 NaN, not timeout; completing
  Pythia-410m in fp32 left median Δ unchanged (0.358 vs 0.361; exp-036 / exp-037).
- **Position-space Δ is the primary measurement.** Spectral exponents of the
  same lag profiles are a different object: after calibrating finite-DFT bias,
  Δ-window heads still give Δ_freq ≈ 0.135 against Δ_pos ≈ 0.234 (exp-050).
  Standard Hanning windowing destroys the estimator (ordering r = 0.94 → 0.43)
  because a two-sided taper kills the small-lag signal of a monotone power law
  (exp-052). One-sided taper remains unrun.
- **A weak periodic component sits on the aperiodic background.** ~7% of GPT-2
  heads, period ≈ 3.5 tokens, same heads under real and random input — not a
  processing-state signature (exp-053). Absent in untrained GPT-2 (0/144) —
  learned PE, not Gaussian-init structure (exp-079). RoPE injects a 6.37-lag
  peak (= 2π, the slowest rotary frequency) in 35% of Pythia-410m heads on
  random tokens, suppressed to 11% on coherent text (exp-080). Crystal, not
  whirlpool.
- **Block-entropy S(k) is not the entropy gap.** Von Neumann entropy of a
  reduced matrix built from block attention rows fits S(k) = a + b log k at
  R² = 0.9965 (GPT-2, c_eff = 3b = 0.194) and R² = 0.9990 (Pythia-410m,
  c_eff = 0.112) (exp-015; Tables 6–7 of the foundation paper's working draft).
  H_gap = 0.507 log n would be c ≈ 1.52. Two logarithmic fits, different
  observables, coefficients disagree by ~10×. The CFT-state identification
  from either coefficient is withdrawn with the entropy-gap route; the
  logarithmic scaling of this operational diversity measure stands.
- **The sum rule is resolved through the amplitude branch.** Exact: no head
  can be a translation-invariant power law at all scales — row-stochasticity
  forbids it. Derived from softmax normalization plus approximate TI, with
  zero free parameters: d log(amplitude)/d log i = −(1−s)·(tail mass
  fraction). Measured on the five structural heads: within ±0.10 on 3 of 5,
  correct sign and comparable magnitude on all 5, and both misses in the same
  direction — the measured decline is *slower* than pure
  truncate-and-renormalize predicts, consistent with the absolute-position sink
  breaking exact translation invariance. This is the program's first prediction
  derived *and* confirmed on the attention kernel with no imported theory
  object. (exp-108)
- **The census exponent decomposes exactly.** 2Δ_A^census = (typical-row
  slope) + (log-variance slope)/2, verified on 15/15 registered pairs with
  median |δ| = 0.015. Registered and confirmed. A second registered prediction
  died here: the typical row is *more* input-dependent than the census
  exponent, not less — the pooled object is the input-stable register, and the
  variance term damps the row-level swing by a mechanism nobody has derived.
  *Exploratory, labeled as such at source:* on both Δ-window populations the
  variance term is small (median |gap| 0.009 and 0.029 in native regimes), but
  the control killed the tempting reading — it is small in **all three** input
  conditions for these heads, an order of magnitude below the all-144-head base
  rate. What that supports is "power-law heads have homogeneous pools," not
  "nativeness makes the fluctuation term vanish." (exp-110)
- **The drift's carrier is the positional-mean score profile**, q̄·k̄/√d.
  Entirely so on the structural population under random tokens (|σ_cov| ≤
  0.007 against σ_full 0.43–0.61); majority-but-not-all on the semantic
  population under WikiText (covariance share 5–46%, median ≈ 28%). **Content
  gates a population into its regime; position carries the law.** The two
  routes to Δ ≈ 0.25 are two gates, not two carriers. (exp-112)
- **Exact structure of the bilocal.** G = A K Aᵀ has floor ‖v̄‖² by
  row-stochasticity alone (verified entry-wise on GPT-2 to 5×10⁻⁶), and the
  centered value Gram is negative off-diagonal by exactly the value-vector
  variance. These are identities, not fits. (exp-106)
- **The A/G gap has a within-layer mechanism, and it is a gain asymmetry on one
  low-dimensional positional field — not a subspace the number hides in.**
  Write the position-mean ln_1 field as m + δ_i (exp-064's object). On the five
  random-token Δ-window heads *every* read map passes far less of δ than an
  isotropic map of the same norm would: κ̃_Q = 0.04–0.19, κ̃_K = 0.05–0.33,
  κ̃_V = 0.007–0.05 against random 0.99 ± 0.11. The ordering K > Q > V holds
  (5/5, 4/5 at the registered 2× margin) — the value read is positionally
  blind, which is a mechanism for the G_out record — but the QK reads are
  also 5–25× *below* chance; the heads that read δ strongly are the steep
  local/positional ones (κ̃_K up to 21.7, σ_pos 8–13), and across 21 heads the
  census slope tracks the key read's gain at ρ = 0.78 (post hoc, exploratory).
  The census carrier S_pos is reproduced to R² = 1.000 by δ truncated to its
  top 4 principal directions on 37/37 heads across two input distributions
  (k = 2: 0.90–0.97; random rank-8: nothing). δ itself is a rotating 2–4-D
  curve — cosine 0.99 → 0 → −0.85 across the window — not a decaying
  correlator; the registered decay-form predictions on it died (P2) or had no
  domain (P3). Registered PARTIAL. Scope: GPT-2 small, one seed, frozen
  protocol. (exp-137; `notes/2026-09-08_subspace_gap_map.md`)
- **The census slope σ_pos is dominated by an absolute-key-position term, not a
  relative-lag law (T1 challenge).** The bilinear decomposition of S_pos(i,a) = q̄_i·M·k̄_a
  into const + abs-key (m·M·δ_a) + abs-query (δ_i·M·m) + relative (δ_i·M·δ_a) shows
  that on all 5 structural Δ-window heads, σ_abs-key = 1.04–1.17 × σ_full and
  σ_relative = −0.04 to −0.17 × σ_full (negative). The relative term opposes the slope.
  The census is measuring absolute-key-position drift from the mean query direction m_q,
  not the conformal relative-lag structure A(i,j) ~ |i−j|^{−2Δ}. The gain-slope relation
  (κ̃_K → σ_pos) is confirmed general: ρ = 0.913 (p=8.5e-49) on 123 held-out non-Δ-window
  heads; Δ-window heads are structural outliers with σ_pos above the regression line (ρ=0.32
  n.s. within the group). σ_delta from the Level-3 chain is not a zero-crossing artifact:
  MLP0 write cosine profile stays positive to dx=492 and gives σ_positive_domain = 0.249 ≈ Δ.
  What needs revision: T1 (the census σ_pos is not a statement about the relative-lag
  conformal kernel directly — it is an absolute-position property of q̄ and k̄). See
  notes.md for implications for the Level-3 chain interpretation.
  (exp-138; `exp-138_spos_decomposition/notes.md`)

- **Census query-pool test: pool-dependence confirmed for most heads (T1 challenge sharpened).** The
  standard census reads queries from positions 256–511 only. If the census measures a relative-lag
  law A(i,j) ~ |i−j|^{−2Δ}, σ_pos should be pool-invariant. The test: run the census from three
  non-overlapping pools (B: 256–511, C: 512–767, D: 768–1023) on the 5 structural and 4 top
  text-native Δ-window heads in GPT-2 small.

  **Result (PARTIAL):** Pool-dependence confirmed for 2/5 structural heads (L5H0: Δσ=0.052;
  L10H8: Δσ=0.064) and all 4 text-native heads (Δσ = 0.054–0.151). Pre-registered K1 threshold
  was 3/5 structural heads — formally NOT_DEAD, but the pattern is real: σ increases monotonically
  B → C → D for 3/5 structural heads (L2H1 Δσ=0.047, borderline). Direction prediction (H_direction:
  decreasing) DEAD — the actual direction is increasing (σ grows with later pools). Two structural
  heads (L3H4 Δσ=0.014; L7H11 Δσ=0.015) are anomalously pool-stable.

  *What the result means:* Corroborates exp-138's finding that the census slope has a significant
  absolute-key-position component. A pure relative-lag law would produce pool-invariant σ; most
  heads do not. The standard census (pool B) gives the *lowest* σ — later pools give higher values.
  Pre-registration: attention-geometry 64b914b (git-attested, before run.py). (exp-161)

- **Pool-stable mechanism confirmed via kbar at SEQ_LEN=1024.** exp-162 (analysis-only from
  exp-112's npz, SEQ_LEN=512) found S_abskey[a] is oscillatory — zero crossing near position 1,
  not a monotone decay — and the pre-registered slope metric was undefined (NaN). exp-163
  extended to SEQ_LEN=1024 with new forward passes.

  **H1 (kbar mechanism):** Pool-stable heads (L3H4, L7H11) have lower mean cross-pool S_abskey
  slope range (4.63) than pool-sensitive heads (L2H1, L5H0, L10H8) (6.37). Spearman ρ=0.700
  between cross-pool slope range and exp-161 Δσ values. K1 and K2 not fired. **CONFIRMED**
  (with nuance: L3H4 slope range 5.44 slightly exceeds L2H1 5.20 — likely a residual
  query-side contribution for L3H4).

  **H2 (direct census replication):** Pool-stability replicates cleanly at SEQ_LEN=1024.
  Clean separation: pool-stable L3H4 Δσ=0.0141, L7H11 Δσ=0.0177 (both < 0.020); pool-sensitive
  L2H1=0.0517, L5H0=0.0557, L10H8=0.0695 (all > 0.050). Gap between classes ~0.03. K3 not fired.

  **Key structural finding:** S_abskey[a] has a zero crossing near position ~511 for ALL five
  structural heads, then rises monotonically to position 1023. Pool-sensitive heads show a steeper
  rise in the 512–1023 range (slope range 5.2–7.7); pool-stable L7H11 has the flattest recovery
  (range 3.8). The pool-stability behavioral class is confirmed as clean and reproducible.

  *What the result means:* The mechanism behind pool-stability is partially characterized:
  L7H11's S_abskey profile has a more uniform slope across the 256–1023 range, making its
  apparent σ more stable across query pools. L3H4 has a steeper kbar profile than its census
  behavior would predict — a query-side contribution (not yet measured) likely partially cancels
  the key-side variation.   The T1 restatement conversation (seeded by exp-138, sharpened by
  exp-161/162/163) is now ready: the census measures absolute-key-position drift locally, and
  the S_abskey profile's zero crossing near 511 and positive recovery phase are the structural
  origin of pool-sensitivity. *(Note added October 7, 2026: the ACL 2026 LayerNorm recency
  theorem was initially treated as a T1 rival — "1/4 is a normalization number, not light."
  This framing was corrected in sitting with Eldon: the formation ladder already falsifies it,
  because LN is present in all conditions where the geometry fails to form. LN is a mechanism
  candidate for how the census bias arises, not a rival to what the geometry is. The T1
  restatement is about exp-138's absolute-position finding, not about LN.)* Pre-registration: attention-geometry fff5fc2 (git-attested, before
  run.py). (exp-163)

- **The relative-term cancellation hypothesis — FALSIFIED (exp-164, 2026-09-30).**
  H_relative (that the query×key interaction term S_relative[i,j] = dk_q[i]·dk_k[j]/√d
  decreases from pool B→D for L3H4, offsetting the S_abskey increase) was falsified: K1
  fires. All 5 structural heads show the relative term becoming less-negative from pool B to
  pool D — a universal structural feature, not a pool-stable-specific cancellation.
  kbar_qbar.npz saved for follow-on analysis. The mechanism behind L3H4's pool-stability
  remains open; the honest negative is the next experiment's foundation.
  Pre-registration: attention-geometry 32cf3b7 (git-attested, before run.py). (exp-164)

- **Mean-field softmax nonlinearity carries the pool-stability ordering — PARTIAL (exp-165, 2026-10-07).**
  Analysis-only from exp-164's kbar_qbar.npz (no new forward passes). Computed mean-field
  attention A_approx(i,j) = softmax_j{qbar[h,i]·kbar[h,j]/√d} (causal) for all 5 structural
  heads across pools B/C/D. **H1 (ordering) CONFIRMED:** max(Δσ_pred stable) = 0.046 (L7H11) <
  min(Δσ_pred sensitive) = 0.095 (L2H1) — clean gap; pool-stable vs pool-sensitive ordering
  perfectly preserved. **H3 (Spearman ρ) CONFIRMED:** ρ = 0.996 (p < 10⁻¹⁰) across all 15
  (head, pool) pairs. **H2 (quantitative accuracy) FALSIFIED (K2):** σ_pred ≈ 2 × σ_emp
  systematically for all heads and pools — 0/15 pairs within 0.05.

  *What this means:* The softmax nonlinearity applied to the mean key/query geometry is
  sufficient to explain pool-stability ordering. Per-token fluctuations are not required
  to produce the ordinal structure. The systematic factor-of-2 offset (σ_pred ≈ 2σ_emp)
  is a Jensen gap: the mean-field uses softmax(mean score), while the empirical census
  averages softmax(per-token score) across 200 sequences; the convexity of exp means the
  mean-field overestimates concentration. Token fluctuations dilute the empirical census
  slope by ≈2× relative to the mean-field prediction.

  *For T1:* The census slope σ_emp ≈ (1/2) × mean-field slope, which itself arises from
  the S_abskey profile through softmax normalization — another reason T1's A(i,j) ~
  |i-j|^{-2Δ} formulation needs restatement before it can be claimed confirmed.
  Pre-registration: attention-geometry 90753e5 (git-attested, before run.py). (exp-165)

- **Softmax anatomy: two-factor mechanism confirmed for pool-stability — PARTIAL (exp-166, 2026-10-07).**
  Analysis-only from exp-164's kbar_qbar.npz. Tested whether L3H4's higher σ_B_pred vs L2H1
  (0.600 vs 0.558 from exp-165) is explained by "background score suppression" — L3H4's
  background positions having lower scores relative to the census window.

  **H1 CONFIRMED:** L3H4's pool-B background gap = +0.731 vs L2H1 = +0.380 (nearly 2×).
  L3H4's kbar at positions j=0..127 is substantially less aligned with pool-B queries, so
  the softmax concentrates more mass in the census window → higher σ_B, despite shallower
  within-window slope (0.00637 vs 0.00642 per-position). The L3H4 vs L2H1 pair is
  mechanistically explained.

  **K2 fires:** Background gap increase (Δgap = gap_D − gap_B) does NOT rank pool-stable <
  pool-sensitive. L5H0 (sensitive, Δgap=0.77) has lower Δgap than L3H4 (stable, Δgap=0.97).

  **K3 fires:** gap_B alone does not predict σ_B_pred (ρ=0.500). L7H11 has nearly the same
  gap_B as L3H4 (0.712 vs 0.731) but σ_B_pred = 0.420 vs 0.600.

  *Two-factor anatomy:* Census σ has two independent components: (1) background suppression
  (gap_B) — how much census-window scores exceed background, determining what fraction of
  the softmax mass falls in the window; and (2) within-window score slope — how steeply
  scores rise in the lag range, determining the power-law shape. Pool-stability requires
  BOTH high gap_B AND low Δslope. L2H1 is sensitive via background growth (Δgap=+1.07,
  within-window slope barely changes). L5H0 and L10H8 are sensitive via slope steepening
  (Δslope = +0.00132 and +0.00165). L3H4 and L7H11 are stable because they have high gap_B
  already AND slope barely changes (+0.00058 and +0.00065).

  Pre-registration: attention-geometry 9ea498a (git-attested locally; push pending auth
  restoration). (exp-166)

- **LN-recency h(j) fit: post-511 rise linear in absolute key position — PARTIAL (exp-168, 2026-10-09).**
  Analysis-only from exp-164's kbar_qbar.npz (5 structural heads, GPT-2 small, SEQ_LEN=1024).
  Tested three hypotheses: (1) post-511 rise fits linear h(j)∝j; (2) wpe subtraction restores
  monotonicity; (3) wpe dominates trough depth.
  **H1 CONFIRMED (5/5 heads):** Linear fit on S_abskey[512:1023] gives R²=0.979–0.997 across all
  five structural heads, consistent with the LayerNorm-recency theorem's prediction that attention
  scores grow linearly in absolute key position. Power-law exponents γ≈1.87–2.32 (super-linear but
  not distinguishable from linear in the 512-step window). This is the seventh piece of evidence
  that the census slope σ_pos reflects an absolute-key-position drift, not the relative-lag exponent
  of A(i,j) ~ |i−j|^{−2Δ} (T1 restatement thread: exp-138, 161, 163, 164, 165, 166, 168).
  **H2 not confirmed:** wpe subtraction leaves S_residual ~51–53% monotone (barely above chance).
  Subtracting the wpe contribution through W_K does not explain the trough.
  **H3 not confirmed:** wpe accounts for 36–66% of trough depth by head (3/5 pass ≥50% threshold).
  The S_abskey trough in positions 1–511 (the zero-crossing noted in exp-163) has wpe as a partial
  but not dominant contributor. Trough mechanism remains open — candidates: wte contribution,
  earlier-layer attention rewriting of the residual stream, LN magnitude suppression at short context.
  Pre-registration: attention-geometry cd07df8 (git-attested, before run.py). (exp-168)

- **S_abskey trough mechanism — LN amplification of wpe confirmed as dominant driver — PARTIAL (exp-169, 2026-10-09).**
  Counterfactual forward passes on random-token census (seed=42, 200 seqs, GPT-2 small).
  Four conditions: normal (validates against exp-164); no_attn0 (zero attn_block0 write);
  no_mlp0 (zero MLP0 write); uniform_wpe (wpe replaced with mean — isolates TRUE causal effect).
  **H1 not confirmed:** attn0 accounts for ≥30% of trough on only 1/5 heads (L5H0: 33%; L10H8: −36%).
  **H2 not confirmed:** MLP0 contributes 2–18% on all heads — small.
  **H3 CONFIRMED (4/5 heads):** Combined wpe_lin + attn0 + MLP0 accounts for ≥70% of trough
  on L2H1 (81%), L3H4 (79%), L5H0 (112%), L7H11 (99%).
  **H4 CONFIRMED (3/5 heads):** True causal wpe contribution (through LN, via uniform_wpe
  counterfactual) explains 74–102% of trough depth — the linear approximation in exp-168
  understated wpe's effect by 1.1–2.5× because LN non-linearly amplifies wpe's positional
  signal. L10H8 anomaly: attn0 counteracts trough (−36%), wpe_true still 91%.
  **Key finding:** The S_abskey trough in positions 1–511 is primarily a LayerNorm-amplified
  wpe positional effect. The mechanism is now understood to first order. Open: why does wpe's
  effective projection through W_K change sign near position 511?
  This is the **eighth experiment** in the T1 restatement thread (exp-138, 161, 163, 164, 165,
  166, 168, 169). Pre-registration: attention-geometry b48b2b6 (git-attested, before run.py). (exp-169)

- **wpe zero-crossing geometry: direction vs magnitude — PARTIAL (exp-170, 2026-10-10).**
  Analysis-only from GPT-2 small weights + exp-164 qbar. Tested whether the S_wpe sign
  crossing near position 511 is present in the raw (pre-LN) wpe geometry.
  **H1 PARTIAL (3/5 heads):** The cosine between k_wpe[a] and qbar crosses zero within
  ±100 of position 511 for L2H1 (at 465), L5H0 (at 477–479), and L7H11 (at 432–553).
  L3H4 and L10H8 cross at early positions (57, 71 and 7, 44, 173, 175) — not near 511.
  **H2 CONFIRMED:** Sign changes in S_wpe_raw are entirely directional — S_wpe_raw and
  cos_profile have identical zero-crossing patterns; norm_k > 0 everywhere.
  **H3 CONFIRMED:** The wpe norm profile has 608 local extrema (min 0.12, max 9.88) —
  highly non-monotone, sinusoidal structure.
  **H4 PARTIAL (3/5 heads):** Same as H1.
  **Decisive finding:** The 511 trough boundary is LN-mediated, not universally encoded in
  raw wpe geometry. For L3H4 and L10H8, LN is creating or relocating the zero crossing in
  the effective wpe contribution — not just amplifying a sign that was already there.
  **Open question:** Why does LN place the effective zero crossing near 511? Candidate:
  the residual stream RMS profile has structure at ~511 (accumulated context grows with
  position, changing LN's normalization factor and thus the effective wpe projection).
  This is the **ninth experiment** in the T1 restatement thread (exp-138, 161, 163, 164,
  165, 166, 168, 169, 170). Pre-registration: attention-geometry 9f6cfeb (git-attested,
  before run.py). (exp-170)

- **Residual stream decomposition — accumulated writes drive S_abskey trough — PARTIAL (exp-171, 2026-10-11).**
  Analysis-only from GPT-2 small. Fresh forward passes (N=100, seed=42, matching exp-164);
  residual streams captured at structural head layers via hooks on ln_1. Tested whether
  accumulated layer writes (wpe-ablated residual → LN → key projection) drive the S_abskey
  negative trough, and whether LN denominator (RMS) has structure at ~511.
  **H4 CONFIRMED (all 5 heads):** Accumulated layer writes (S_delta) are uniformly negative
  in [400, 624] for all structural heads: L2H1 96%, L3H4 100%, L5H0 100%, L7H11 100%,
  L10H8 100% negative. Mean S_delta ranges −0.65 (L2H1) to −1.14 (L10H8). M1 mechanism
  confirmed: the negative trough is driven by accumulated layer writes, not wpe alone.
  **H3 FALSIFIED:** Residual stream RMS DECREASES slightly with position at all structural
  head layers (slopes −0.000067 to −0.000738/pos). M2 mechanism (LN denominator
  amplification at ~511) is not supported.
  **H1 not confirmed / K2 fires:** S_delta doesn't cross zero in [400, 624] for L3H4 or
  L10H8. The window was built around "511" but S_delta's crossing is outside it.
  **Protocol clarification:** The bilinear S_abskey (from kbar/qbar) crosses zero at
  ~634–650 across all heads, not ~511. The "511 trough boundary" from exp-163/168/169/170
  referred to S_wpe_lin (wpe component's sign change), not S_abskey itself. At position
  511, S_full is strongly negative for all heads (L3H4 = −1.00, L10H8 = −1.25).
  This is the **tenth experiment** in the T1 restatement thread (exp-138, 161, 163, 164,
  165, 166, 168, 169, 170, 171). Pre-registration: attention-geometry e309533 (git-attested,
  before run.py). (exp-171)

- **Ladder score decomposition — rotary case, clean null on position component — PARTIAL (exp-172, 2026-10-11).**
  Gap vs absolute-key-position decomposition on 65 census-passing heads across six 70m formation-ladder
  models (3 natural C-NAT, 3 sentence-shuffled CNATshuf; GPT-NeoX step 2000, rotary PE). Four gates all
  pass (K1 reconstruction error 1.2–1.5e-6, K2 0/65 census-Δ failures, K3 additivity ~1e-15, K4 split-half
  100%). **H2 confirmed**: gap share 0.992–1.014 in every head; **H3 confirmed**: layer-0 positive control
  passes in all six models. **H1 falsified**: absolute-key share between −0.011 and +0.006 for all 65 heads —
  no hidden position-driven component in these rotary models. **H4 not confirmed**: pooled deep-head
  natural vs shuffled difference far below the 0.25 threshold (n=12 vs 6; low power). Note: rotary PE
  makes the score gap-dependent by construction; the result is the absence of a hidden absolute-position
  component, not evidence that the fall-off is physics rather than architecture. Exponents here are 0.5–1.2,
  not 1/4; the 1/4 claim is untouched. Scope: random-token census protocol, 70m models at step 2000.
  Run as an exploration at Eldon's direction (Oct 11). Pre-registration: attention-geometry f30fb44
  (locally git-attested — prereg.md committed before run.py; push pending auth restoration). (exp-172)

- **Pythia-70m formation step-sweep — trained onset step 1000 (2.1B tokens); K2 fires on RoPE init — PARTIAL (exp-175, 2026-11-10).**
  Frozen random-token census (50 × 60, seed 42, lags 3–60) at 20 checkpoints of Pythia-70m
  (steps 0–143000). **K2 fires**: untrained model (step 0) has n_dw = 8 heads at the lower
  boundary of the window (Δ ≈ 0.206) — an initialization artifact of RoPE's positional structure
  on random weights. Training erases this by step 512 (n_dw = 0). **Trained formation onset:
  step 1000 (2.10B tokens)** — earlier than declared prior (10k–64k steps; prior miss: prior was
  based on The Pile's heterogeneity; actual onset is 2× the AbsPE result of ~1B tokens by token
  count, not 20–130×). **Stable trained head: L2H5**, n_dw = 1 from step 16000 through step 143000.
  **H3 consistent**: step 143000 Δ_med = 0.264, within 0.004 of exp-118's 0.260. K1 not fired.
  Structural finding: RoPE initialization creates a distinct spurious Δ-window population
  (layers 3–5, Δ ≈ 0.206) that training replaces with a different sparse trained population
  (layer 2, Δ ≈ 0.26). The two populations share no heads. (exp-175)

## What was killed (published, not buried)

Five of these died this week; four were predictions I had registered and
believed.

- **The two-observable agreement — the program's oldest supporting result.**
  "Entropy gap and power-law fit give the same exponent to 1.4%" rested on
  H_gap = 2Δ·log n (canonical-form paper §8.3). That formula is wrong for
  normalized power laws: exact numerics give a gap slope of **0.041** at
  s = 0.5 over the paper's own n ∈ [4, 256] range, not 0.50, because the
  energy term s·E[log r] was dropped. Even a pure Zipf row gives only 0.264,
  so no normalized power law reproduces the measured 0.507. The gap
  measurements are real and measure **concentration structure, not the
  exponent**. Five months, unrechecked, because its output confirmed the
  favored number. **Erratum published** as v5 of
  [10.5281/zenodo.21863461](https://doi.org/10.5281/zenodo.21863461); original
  PDF unchanged.
- **The conformal route for the output bilocal G_out.** G's measured profile
  sits below its own exact floor across the entire fit window on 116 of 144
  GPT-2 heads under random tokens, and the count is essentially input-invariant
  (115/121/119 of 144 across random/TinyStories/WikiText). Its connected
  part stays entirely negative on 5/5 structural Δ-window heads and 15/16
  semantic ones. Across lags 8→256, a factor of 32, the profiles fall by
  10–23% where Δ = 1/4 requires 82%. It is the ansatz's **sign structure**,
  not merely its exponent, that fails: c + b·s^(−2Δ) with b > 0 cannot
  represent this at any parameters. Scope: GPT-2 small, three input
  distributions, the trained-W^V object. (exp-104/105/106/107)
- **The row-level power law.** Registered kill fired: the parametrization is
  dead in every regime including native. The profile is ensemble-emergent.
  (exp-111)
- **The mean-field road to the carrier.** E[LN(h)] ≠ LN(E[h]) on exactly the
  objects that carry the drift — median relative error 0.18–0.36 on the
  structural population, 0.25–0.59 on the semantic one — and the mean-field
  slope overshoots the truth on all 21 native pairs (by 0.24–0.38 and
  0.15–0.40 respectively). Token fluctuations are load-bearing *inside* the
  carrier, through layer norm. (exp-113)
- **Imprint hypothesis** — attention mirrors corpus MI statistics: killed on
  its home turf (exp-062), buried by exp-085 (MI up, formation down).
- **BCFT boundary *identification*** — pre-registered adversarial test lost
  both committed legs: the boundary correction carries an absolute length
  scale (ξ ≈ 20 tokens on GPT-2), which a boundary CFT forbids. Phenomenology
  stands; the identification was withdrawn. The residue, characterized rather
  than identified: ξ is a stable per-head length scale that tracks training
  context window, not family, PE, or parameter count — ctx-1024 models
  ξ_med ≈ 13–22, ctx-2048 ≈ 43–60; GPT-Neo (learned PE, GPT-family, ctx 2048)
  lands in the 2048 band (exp-063). Roughly 1.5–3% of training context. The
  L=256 measurement window weakly constrains ξ ≳ 100; the ≥2× band split is
  robust, the scaling exponent is not.
- **W_QK rank as the conformal-window mechanism.** Participation-ratio rank of
  W_K does not track world-state dimension S — R_eff ≈ 53–58 of 64 across
  S=8 synthetic worlds and natural-anon text; all four rank-scaling hypotheses
  dead (exp-100). Sequence-level attention-matrix rank is ordered (alien 18.6
  < rich 19.2 < natural-anon 24.1) but discriminates only 1.3×; coupling
  magnitude m₂ discriminates 18×; the product τ_chaos improves that to 23×,
  short of the registered 30× (exp-102). Rank is already extensive on both
  sides of the window; what opens it is coupling strength.
- **J_eff² tracks the formation transition across training** (exp-136, September 8
  2026, all three pre-registered hypotheses CONFIRMED): J²_eff = (σ_K²)² × Ω̂,
  computed from Pythia-70m checkpoint weights across 11 training steps, is
  near-zero through step 64, then grows at step 256 (R = 1.43 vs step-0) — the
  exact step where exp-086's n_syk_near jumps from 0 to 5 — and continues to
  grow. Spearman ρ = 0.934 between J_eff² and step (H1 CONFIRMED). First 2×
  crossing at step 1000 (H2 CONFIRMED). Spearman ρ = 0.888 between log(J_eff²)
  and n_syk_near across all 11 checkpoints (H3 CONFIRMED). Layer structure: early
  growth is uniform across layers (step 256–1000); late training sees explosive
  growth concentrated in layers 4–5, especially head L4H1. The coupling gate A2
  predicts governs formation is now measured to track the formation transition
  directly from weights. **Gauge check (exp-139, September 10 2026, CONFIRMED):**
  the formation gate conclusion is gauge-invariant in the canonical QR gauge of
  Wang & Wang 2025 — canonical ρ = 0.907 (vs 0.934), formation timing at step 256
  identical. σ_K² → canonical σ_K_can² does not change the conclusion.
- **Weights-level structural signature: Δ-window heads have less rank-1-concentrated
  key geometry** (exp-127, August 30 2026, P1/P2 CONFIRMED, P3 FALSIFIED): eigenvalue
  distribution of the key Gram K K^T on GPT-2 small (21 Δ-window, 5 structural,
  16 control heads). Δ-window: λ₁/Σλ median = 0.507 (less concentrated, more
  distributed key directions); control: 0.651 (p = 0.0014, effect = 0.144). Supra-MP
  fraction: Δ-window 0.0234 vs control 0.0156 (p = 0.0020). P3 FALSIFIED: structural
  heads (λ₁/Σλ = 0.504) look like Δ-window heads, not control — both conformal-relevant
  populations (structural and Δ-window) share distributed key geometry; the rank-1-
  concentrated heads are induction/positional in the random control. **Gauge check
  (exp-139, September 10 2026, CONFIRMED):** the Δ-window vs control distinction is
  preserved in the canonical QR gauge (canonical effect = 0.079, p = 0.0061).
  Effect is attenuated vs original (0.144 → 0.079): the gauge freedom absorbs part
  of the apparent difference; the residual 0.079 is the gauge-invariant component.
  Supra-MP distinction nearly vanishes in canonical gauge; the λ₁/Σλ statistic is
  the stable claim. The gauge issue flagged in Appendix A of the theory draft is
  resolved for both this result and exp-136.
- **Δ→valley prediction on Pythia-2.8B** — confirmed on 6/7 named models,
  falsified on the 7th, published as falsified (training recipe, not scale, is
  the differentiator).
- **Mouse V1 conformal claim** — April 29 positive reversed on April 30
  re-analysis (binning artifact); pair-level Δ ≈ 0.07, R² ≈ 0.003.
  Biological validation remains open. Two cleaner tests on the same dataset
  remain unrun (GOE of V1 connectivity; CFT MI on calcium). Writeup:
  `notes/2026-04-30_consciousness_physical_theory.md`.
- **Cross-sectional "whirlpool"** — did not replicate under stricter protocol;
  closed as inconclusive. The longitudinal version survived (exp-086).
- **Symmetric behavioral causality (first attempt)** — failed on the
  shallowing leg (exp-070); diagnosed as task headroom, re-tested on a
  deep-valley model, then confirmed (exp-072).
- **Task generalization of the κ-operator.** The valley movement produced by
  sharpening or flattening 8 locked conformal heads on embedded-prose
  multi-document retrieval does **not** transfer to KV-list format. Three of
  four registered legs failed: sharpening (κ=1.5) moved nothing, flattening
  (κ=0.5) moved the wrong way (+0.025 against the cloud baseline), sham delta
  0.0. The mechanism is task-specific, not positional-geometric as registered.
  Scope: vicuna-13b-v1.5, the exp-072 head set. (exp-076)
- **World-model battery — three runs (exp-140/141/142, September 12–13 2026, all INCONCLUSIVE by pre-registered criteria; antagonism finding from exp-142).**
  exp-140 had a protocol deviation (field from raw h before ln_1; κ̃ baselines 0.4–3.5,
  inconsistent with exp-137). exp-141 corrected the hook (ln_1 output; κ̃ baselines
  0.05–0.33, consistent with exp-137). **exp-141 item-level result: Task B (positional
  retrieval) 20/20 items improved under Δ-window amplification (γ=2; p < 10⁻⁵); Task A
  (entity-state tracking) 11/20 improved (noise). Median ΔP_B = +0.27 nats — below the
  registered +1.0 nats threshold; INCONCLUSIVE by criteria.**
  exp-142 (September 13): suppressed steep/local heads (L0H10, L10H5, L8H7, L7H0, L7H9;
  γ=−1.0 on W_K positional projection; κ̃ confirmed < 0.45 on all five). **Direction
  inverted: Task B improved (18/20 items, ΔP_B = +0.33 nats); Task A mixed (11/20 degraded,
  −0.13 nats, within sham range). Both sham conditions flat.** P1 (predicted degradation)
  not fired. **Antagonism finding:** amplifying Δ-window heads improves Task B; suppressing
  steep/local heads also improves Task B. The two populations are antagonistic — steep/local
  (κ̃_K = 6–22, short-range, high-gain) compete with the Δ-window mechanism for positional
  retrieval. Removing the competition improves long-range ordinal lookup; local heads
  help entity tracking (Task A, nearby context) and hurt positional retrieval (Task B,
  long-range position lookup).
  **exp-143 (September 15, CONFIRMED additive):** combined manipulation — amplify
  Δ-window heads (γ=+2.0) + suppress steep/local heads (γ=−1.0) simultaneously.
  Task B: **20/20 items improved, ΔP_B = +0.71 nats**. Task A: 10/20, flat (within
  sham range; P2 fires). P1 fires (> 0.33 nats), P3 fires (> 0.55 nats — approximate
  additivity: expected 0.27+0.33=0.60, actual 0.71). **Antagonism model confirmed
  across three experiments: amplification alone +0.27, suppression alone +0.33,
  both together +0.71 (additive, slightly super-additive).** The two populations
  operate as independent competing circuits for long-range positional retrieval.
  (exp-140/141/142/143)
  **exp-145 (September 17, INCONCLUSIVE — direction inverted):** Extension attempt to
  GPT-2 medium (345M). Combined manipulation on 5 WikiText-native Δ-window heads (lowest
  κ̃_K) + 5 steep/local heads (highest κ̃_K): Task B *degraded* (ΔP_B = −0.25 nats, 0/20
  items improved) rather than improved. Root cause identified: WikiText-native heads are not
  interchangeable with random-token structural heads as intervention targets. (exp-145)

  **exp-146 (September 18, CONFIRMED):** Random-token census on GPT-2 medium (frozen protocol).
  24 structural heads (R²≥0.90, Δ∈[0.20,0.30]), Jaccard=0.122 with WikiText-native set (9/24
  overlap). Populations are largely distinct — random-token structural heads concentrated in
  mid-depth L5–L17; WikiText-native in deep L19–L23. Top-5 lowest-κ̃_K: L6H9, L5H14, L7H5,
  L9H7, L8H13. (exp-146)

  **exp-147 (September 19, INCONCLUSIVE — direction inverted again):** Corrected combined
  manipulation in GPT-2 medium using random-token structural heads from exp-146 (L6H9, L5H14,
  L7H5, L9H7, L8H13) + same steep/local heads. Task B still degraded (ΔP_B = −0.13 nats,
  2/20 improved); smaller degradation than exp-145 (−0.25) but direction unchanged. Both
  manipulations executed correctly (κ̃ changed as expected; K3 did not fire). **The population
  correction is not the root cause of the GPT-2 medium inversion.** P1 causal test evidence
  bracket confirmed: GPT-2 small only. (exp-147)

  **exp-148 (September 19, NULL — amplification arm is inert):** Amplify-only arm diagnostic.
  Amplifying the 5 random-token structural heads (γ=+2.0) without suppressing steep/local heads:
  ΔP_B = +0.01 nats (P_null fires — amplification is inert on Task B in GPT-2 medium). Item-level
  13/20 improved vs sham 6/20 suggests a slight positive signal, but the median is flat. Unexpected:
  Task A slightly degraded (ΔP_A = −0.13 nats). **Amplification does not drive exp-147's
  inversion.** (exp-148)

  **exp-149 (September 19, INCONCLUSIVE / borderline P_degrade — suppression arm is the driver):**
  Suppress-only arm diagnostic. Suppressing the 5 steep/local heads (γ=−1.0) without amplifying
  structural heads: ΔP_B = −0.10 nats; item-level Task B 2/20 improved vs sham 13/20 — essentially
  the same reversal pattern as exp-147 combined. **The suppression arm drives exp-147's inversion.**
  Over-suppression hypothesis: γ=−1.0 reduces κ̃ by ~600× in medium (κ̃ 31–43 → 0.05–0.09) vs
  ~50× in exp-142 small. The steep/local heads are so strongly positional in medium that near-total
  ablation disrupts the positional processing chain rather than reducing competition. (exp-149)

  **exp-150 (September 21, INCONCLUSIVE — over-suppression hypothesis weakened):**
  Reduced-γ suppress-only arm in GPT-2 medium. Pre-registered γ=−0.86 targeting ~50× relative
  κ̃ reduction (matching exp-142's small-model regime). Regime confirmed: 5/5 steep/local heads at
  ~42× reduction (within the [20×, 100×] pre-registered window). Result: ΔP_B = −0.08 nats;
  item-level Task B 2/20 improved vs sham 4/20. **Item-level Task B signal is identical between
  exp-149 (γ=−1.0, ~600× reduction) and exp-150 (γ=−0.86, ~42× reduction).** The degradation is
  not a suppression-magnitude effect. The over-suppression hypothesis is weakened: the 5 steep/local
  heads in GPT-2 medium behave as load-bearing relays for Task B performance, not competitors —
  suppressing them at any tested level consistently degrades positional retrieval.   P1 causal evidence
  bracket remains GPT-2 small only. (exp-150)

  **exp-151 (September 22, NULL — amplification route closed; H_arch confirmed):**
  Higher-γ amplification-only in GPT-2 medium. Pre-registered γ=+5.0 (36× expected factor) on the
  same 5 random-token structural heads (L6H9, L5H14, L7H5, L9H7, L8H13). Tests H_thresh
  (calibration issue — signal present but below detection at γ=+2.0) vs H_arch (real
  architectural difference). Amplification confirmed: κ̃ 0.2–0.5 → 5.8–14.1 (28–30× achieved;
  K3 kill did not fire). Result: **ΔP_B = +0.01 nats — identical to exp-148 at γ=+2.0.** Item-level:
  12/20 Task B improved vs sham 15/20 (null). P_null fires. **H_arch is confirmed: the
  positional retrieval signal from structural heads in GPT-2 medium is absent regardless of gain
  level. The amplification route for P1 medium replication is closed.** Task A mildly degraded
  (ΔP_A = −0.14 nats, 10/20 vs sham 16/20) — structural heads in medium do *something* under
  amplification, but not positional retrieval. Geometry-function gap confirmed from the structural
  head side: W_K positional geometry (census-passing) does not entail positional retrieval function
  in medium. P1 causal evidence bracket: GPT-2 small only (seven experiments in medium, two routes
  tested at multiple levels — zero positive Task B signal). Remaining solo route: causal ablation
  of steep/local heads to confirm relay account. (exp-151)

  **exp-152 (September 22, INCONCLUSIVE — suppression-ablation dissociation; relay account not confirmed):**
  Causal W_K ablation of the 5 steep/local heads in GPT-2 medium (L4H13, L15H8, L8H7, L5H11,
  L11H7). Ablation confirmed: κ̃ = 0.000 on all 5 heads (uniform attention; K3 not fired).
  Result: **ΔP_B = +0.051 nats — Task B did NOT degrade.** Item-level: 10/20 improved vs sham
  13/20 (sham ΔP_B = −0.021). P1 not fired; P_relay not fired. **Relay account (simple form:
  positional concentration of steep/local heads is load-bearing for Task B) is not confirmed.**
  Key finding — suppression-ablation dissociation: suppression (exp-149: −0.10, exp-150: −0.08)
  consistently degrades Task B; full W_K ablation does not. Interpretation: the suppression
  mechanism leaves a residual W_K (non-positional component intact) that misroutes attention for
  Task B — active interference, not relay disruption. The steep/local heads do not relay
  positional information via their concentrated attention pattern; the suppression-caused
  degradation is a suppression artifact. Task A mildly degraded (ΔP_A = −0.158, 10/20 improved
  vs sham 7/20) — these heads do something for entity-state tracking via W_K routing that is
  absent under ablation.   P1 medium replication: all tested routes (amplification, suppression, W_K ablation) inconclusive or null.
  Next route tested: W_V ablation (exp-153). (exp-152)

  **exp-153 (September 22, INCONCLUSIVE/subclinical — value payload is not load-bearing for Task B):**
  W_V ablation of the same 5 steep/local heads (L4H13, L15H8, L8H7, L5H11, L11H7). W_V zeroed
  (‖W_V‖_F → 0); W_K unchanged. Result: **ΔP_B = −0.070 nats — P_null fires (|ΔP_B| ≤ 0.10).**
  Item-level: 7/20 improved vs sham 12/20. P1 (< −0.10) not fired. The value payload is not
  load-bearing for Task B in the sense of decisive degradation when removed. The sham (random W_V,
  matched norm) gives ΔP_B = +0.018 (12/20 improved) — essentially baseline. The mild negative
  direction of ablation vs sham (Δ ≈ −0.088 nats, 7 vs 12/20) suggests a weak positive value
  contribution that is subclinical. **Causal story complete (exp-149/150/152/153):** partial W_K
  disruption (suppression) → active misrouting by residual non-positional W_K → Task B degrades.
  Complete W_K removal (ablation) → uniform averager, no misrouting → Task B unchanged (+0.051).
  Complete W_V removal → mild subclinical loss → Task B subclinically degrades (−0.070). The
  steep/local heads are weakly positive contributors via their value pathway, but not load-bearing
  relays. P1 medium replication: all tested routes (nine experiments in medium) null or subclinical.
  H_arch holds: GPT-2 medium's steep/local heads do not play the same functional role as small's
  Δ-window antagonist. (exp-153)

  **exp-154 (September 23, observational — text-native attended-token characterization):**
  Attended-token analysis (entropy, mean distance, range fractions) on all 26 heads of interest
  under WikiText-103 (same dataset/protocol as exp-118). Key finding: **text-native and structural
  populations are spatially indistinguishable under WikiText** — both show mean entropy ~2.9–3.1
  nats, mean attended distance 179–186 tokens, near-fraction ~0.042, far-fraction ~0.79. The
  steep/local heads are clearly distinct (near-fraction 0.312, entropy 1.818). The distinguishing
  feature between text-native and structural is NOT their spatial pattern but what drives it:
  structural attention is position-driven (persists under random tokens); text-native attention
  is content-driven (only structured under linguistic input). Observational; no pre-registration
  required per queue note. (exp-154)

  **exp-155 (September 23, CONFIRMED — double dissociation):**
  W_K ablation (W_K=0) of all 16 text-native Δ-window heads. Pre-registration: attention-geometry
  d8adc4d (committed before run.py). Results: **Task C (content retrieval): ΔP_C = −0.855 nats,
  20/20 items degraded. Task B (positional retrieval): ΔP_B = +0.189 nats, 16/20 improved.**
  P1 fires (content degrades); P2 fires (|ΔP_B| < |ΔP_C|); K1 not fired; K2 not fired.
  Sham (random W_K, matched norm) produces near-identical degradation for Task C (−0.899 nats),
  confirming that W_K structure — not merely scale — carries the content-retrieval function.
  **Three-population anatomy of GPT-2 small attention:** (1) Structural (random-native) heads:
  amplify → positional retrieval +0.27 nats 20/20 (exp-141). (2) Steep/local heads: suppress →
  positional retrieval +0.33 nats 18/20 (exp-142). (3) Text-native heads: ablate → content
  retrieval −0.855 nats 20/20 AND positional retrieval +0.189 nats 16/20 (competition-clearing,
  same pattern as steep/local).   **Double dissociation confirmed: structural heads support
  positional retrieval; text-native heads support content retrieval and compete with positional.** (exp-155)

  **exp-156 (September 23, INCONCLUSIVE — structural-head W_K ablation: interference finding):**
  W_K ablation (W_K=0) of the 5 structural (random-native) Δ-window heads in GPT-2 small. Symmetric
  design to exp-155. Pre-registration: attention-geometry ecaa354 (git-attested, before run.py).
  Results: **Task B (positional retrieval): ΔP_B = +0.485 nats, 17/20 improved. Sham: +0.490 nats.**
  **Task C (content retrieval): ΔP_C = −0.031 nats, 13/20 degraded. Sham: +0.006 nats.**
  P1 (ΔP_B < −0.10) does not fire — Task B *improved*. K1 (ΔP_C < −0.10) does not fire. K2 (both < 0.10)
  does not fire (Task B effect is large). P2 fires (|ΔP_C| < |ΔP_B|). **Interference finding:**
  ablation ≈ sham for Task B, meaning any disruption to the trained W_K (zeroing or randomizing) improves
  positional retrieval equally. The trained structural W_K interferes with positional retrieval rather than
  driving it. The gain-of-function result from exp-141 (κ̃ amplification) operates through attention
  distribution shape, not W_K routing. Task C subclinically degraded (−0.031 vs sham +0.006) — below
  threshold; structural heads are approximately neutral for content retrieval. Second
  suppression-ablation-analog, now for Task B in GPT-2 small structural heads. (exp-156)

  **exp-157 (September 23, CONFIRMED — H_attention_shape; structural-head W_V ablation):**
  W_V=0 ablation (+ bias_V=0) of the same 5 structural heads. Pre-registration:
  attention-geometry b6adea5 (git-attested, before run.py).
  Results: **Task B: ΔP_B = +0.412 nats, 18/20 improved. Sham: +0.194 nats. Task C: ΔP_C = −0.074
  nats, P3 fires (|ΔP_C| < 0.10). Reference W_K ablation (exp-156): +0.485 nats.**
  P2 fires (H_attention_shape confirmed): W_V ablation matches W_K ablation (within 0.073 nats).
  K1 does not fire; K2 does not fire. **Both W_K routing and W_V value write of the structural heads
  interfere with Task B. Silencing the head entirely gives the same release as removing only the
  routing. Three-experiment arc complete:** (1) κ̃ amplification improves Task B (+0.270 nats,
  exp-141); (2) W_K=0 improves Task B (+0.485 nats, exp-156); (3) W_V=0 improves Task B (+0.412
  nats, exp-157). The gain-of-function (exp-141) operates through attention distribution
  concentration affecting downstream residual stream computation, not through the structural heads'
  own value payload. Task C remains subclinical (−0.074 nats) — structural heads neutral for
  content retrieval through both weight matrices. (exp-157)

  **exp-158 (September 23, CONFIRMED — H_interference_only; concurrent κ̃ amplification + W_V=0):**
  Combined manipulation: κ̃ amplification (γ=+2.0, same as exp-141) applied to W_K, PLUS W_V=0
  (same as exp-157), for all 5 structural heads. Pre-registration: attention-geometry 09fd989
  (git-attested, before run.py). κ̃ amplification confirmed (7.1–8.6× ratio across all 5 heads).
  Results: **ΔP_B = +0.412 nats (18/20 improved) — identical to exp-157 W_V=0 alone (+0.412 nats),
  |diff| = 0.000 nats.** H_interference_only confirmed: κ̃ amplification adds nothing when the
  value output is silenced. Mechanistic closure: in GPT-2, head_output = attn_weights @ V. With
  V=0, any routing amplification produces zero output. The gain-of-function from exp-141 is
  entirely mediated through the value write — concentrated attention writes a less-interfering
  pattern to the residual stream than diffuse attention, and that difference is what improves
  Task B. W_K direction is irrelevant when V=0. Task C: ΔP_C = −0.074 nats (identical to
  exp-157 — same architectural reason). (exp-158)

  **Four-experiment mechanistic arc for GPT-2 small structural heads:**

  | Experiment | Protocol | ΔP_B | n/20 | Finding |
  |---|---|---|---|---|
  | exp-141 | κ̃ amplification (γ=+2.0) | +0.270 | 20/20 | Gain-of-function — concentrated write reduces interference |
  | exp-156 | W_K = 0 | +0.485 | 17/20 | W_K routing irrelevant; any W_K disruption ≈ sham |
  | exp-157 | W_V = 0 | +0.412 | 18/20 | Value write is the interference pathway |
  | exp-158 | κ̃ amp + W_V = 0 | +0.412 | 18/20 | κ̃ adds zero when V=0; mechanism is value-mediated |

  The structural heads interfere with Task B (positional retrieval) through their value writes.
  The κ̃ gain-of-function mechanism: concentrated attention routes the value write to fewer
  positions, reducing the cross-position content noise that obscures the positional signal.
  Routing (W_K direction) is not the mechanism. (exp-141, exp-156, exp-157, exp-158)

  **exp-159 (September 24, CONFIRMED — text-native individual functional characterization):**
  Three instruments applied to the 16 text-native Δ-window heads in GPT-2 small. (1) Individual
  W_K ablation: CV = 0.77 (well above 0.5 threshold; H_graded confirmed). The distribution is
  strongly non-uniform: L10H10 (−0.355 nats), L9H6 (−0.260), L4H10 (−0.199) are the dominant
  contributors; 10/16 heads degrade Task C when ablated. L9H4 anomaly: this text-native head
  *improves* Task C when ablated (+0.155 nats, 17/20), meaning its W_K *competes* with content
  retrieval — the same qualitative pattern structural heads show for Task B. Ablation < sham for
  dominant text-native heads (trained W_K direction carries function), unlike structural heads
  where abl ≈ sham. (2) Attention analysis: Spearman ρ = 0.459 (p = 0.074; H_content_selective
  confirmed) between individual contribution and attention-on-target-token. Outlier: L4H10
  contributes strongly (−0.199) but attends almost nothing to the target property token (0.002),
  suggesting entity-anchoring rather than property-retrieval. (3) Position probe: no lost-in-
  the-middle effect (K4 fires). Instead: recency gradient — begin −6.377, middle −6.361,
  end −6.222 nats; setup near the end of context is retrieved +0.155 nats better than at start.
  Pre-registration: attention-geometry c751a2b (git-attested, before run.py). (exp-159)

  **exp-160 (September 24, PARTIAL — L4H10 entity-vs-property attention analysis):**
  Analysis-only follow-up to exp-159's L4H10 outlier (strong Task C contributor, near-zero
  attn-on-property). H_entity_anchor: DEAD — L4H10's entity-cue/property ratio = 1.50,
  below the pre-registered 2.0 threshold; K1 fires. H_entity_specificity: CONFIRMED — L4H10
  ranks #1 of 16 text-native heads in entity-cue/property attention ratio. Exploratory
  H_entity_setup: CONFIRMED — L4H10 entity-setup (0.00543) > property (0.00287). The
  population structure is revealed: deep text-native heads (L9H6: 0.070, L10H10: 0.071,
  L10H1: 0.058, L10H2: 0.033 attn-on-property) are the property-lookup engines; L4H10's
  absolute attention levels are low across all token types. L4H10's Task C contribution
  (−0.199 nats in exp-159) operates through an indirect mechanism — early residual stream
  shaping rather than direct content token attention. What L4H10 attends to (full attention
  distribution) remains an open question. Pre-registration: attention-geometry 066fa20
  (git-attested, before run.py). (exp-160)

  **exp-177 (November 13, FALSIFIED — cross-family functional characterization, Pythia-410m):**
  Cross-family replication of exp-159 on Pythia-410m (RoPE, 24 layers, 16 text-native heads
  from exp-118, Δ_med = 0.2426). Same three instruments: (1) W_K ablation; (2) attention-on-
  target; (3) recency / LiM probe. **H_rep (all 4 sub-hypotheses confirm) is FALSIFIED (1/4).**
  H_graded confirmed (CV = 0.897, higher than GPT-2 small's 0.775 — the population is even
  more dominated by 1–2 heads). K2 fires: only 2/16 heads show mean ΔP_C < −0.05 on Task C
  ablation (threshold 10; exp-159 had 10/16). The only substantial degraders are L12H13
  (−0.100 nats, 12/20 items) and L3H14 (−0.054 nats, 10/20 items). K3 fires: Spearman
  ρ = 0.347 between |ΔP_C| and attention-on-target (threshold 0.40; exp-159: 0.459). K4
  fires: recency gradient = +0.031 nats (threshold 0.10; exp-159: +0.155). The declared
  prior H_recency was wrong in a second way: Pythia-410m shows a middle-performance dip
  (U-shape), suggesting LiM-like behavior that GPT-2 small did not show. Multi-token sub-
  analysis (6 single-token items): mean ΔP_C = +0.014 — confirming the effect is not an
  artifact of the multi-token sum protocol.
  **Scope implication:** the content-retrieval functional signature of the text-native
  population (graded, content-selective W_K, recency gradient) holds for GPT-2/AbsPE and
  is NOT demonstrated to hold for Pythia-410m/RoPE at the same thresholds. The geometric
  classification (Δ-window membership) does not imply identical functional content across
  architecture families. Pre-registration: attention-geometry 9ebf6ef (git-attested, before
  run.py). (exp-177)

  **exp-178 (November 14, FALSIFIED — native-battery discrimination test, Pythia-410m):**
  Architecture-conditionality confirmed with a fresh 20-item battery where all targets are
  single tokens in the GPT-NeoX tokenizer, ruling out the multi-token protocol as a cause
  of the exp-177 null. **Result: 0/16 heads with ΔP_C < −0.05 (stronger null than exp-177's
  2/16). Declared prior H_arch supported.** Additional findings: (1) CV = 1.1478 — the
  graded tier structure is even steeper with native stimuli; (2) 8/16 heads are competitors
  (positive ΔP_abl), with L8H15 as dominant competitor (+0.219 nats, 20/20 items); (3)
  reversed recency in Instrument 3 — Begin > Middle > End (end-minus-begin = −0.401 nats),
  the opposite of GPT-2 small's standard recency gradient (+0.155). The reversed recency is
  novel: not an LiM U-shape but a monotone anti-recency preference for early-context entity
  bindings. Architecture-conditionality of the functional anatomy is established; the scope
  limit on "text-native heads carry content-retrieval function" is firm for AbsPE/GPT-2
  architecture class. Pre-registration: attention-geometry acd81b0 (git-attested, before
  run.py). (exp-178)

  **exp-179 (November 15, FALSIFIED — positional retrieval test, Pythia-410m):**
  Following the competitor structure found in exp-178 (8/16 text-native heads improve Task C
  on ablation), the declared prior was that these heads serve positional retrieval (Task B,
  list-lookup at stated position) — the same function GPT-2 small's structural/steep-local
  heads carry. **H_positional FALSIFIED: 1/16 heads meet the criterion (threshold ≥10/16).
  H_graded CONFIRMED: CV = 1.581.** The dominant competitor (L8H15, +0.219 nats on Task C)
  also improves Task B on ablation (+0.049), indicating it suppresses both retrieval modalities.
  L12H13 is a selective positional-retrieval suppressor (+0.187 nats on Task B, 20/20 items)
  while being neutral for content retrieval. Pre-registration: attention-geometry
  2246e55 (git-attested, before run.py). (exp-179)

  **exp-180 (November 16, FALSIFIED — entity-state tracking, Pythia-410m; three-task
  arc complete):** Task A (entity-state tracking / world-model coherence) applied to the
  same 16 text-native Δ-window heads in Pythia-410m (20 items, all single-token targets
  verified). H_entity dead: 1/16 heads meet criterion (threshold ≥10/16). K2 near-null
  fires (1 degrader, 3 improvers by ≥0.05 threshold). K3 fires: 10/16 heads have sham
  effect ≥ ablation effect — effects are below the sham noise floor. Mean ΔP_A = +0.014
  (slightly positive). The competitor structure from exp-178 does not extend to entity
  tracking (0/8 competitor heads carry entity function). L14H15 is the only head
  approaching degrader criterion (ΔP_A = −0.086, 14/20 degraded) but its sham is
  more negative (−0.151). **Three-task arc complete (exp-178, exp-179, exp-180):**
  Pythia-410m text-native Δ-window heads carry no tested functional role across Tasks
  C (content-retrieval), B (positional-retrieval), or A (entity-state tracking). The
  geometric classification (Δ ≈ 1/4) predicts functional identity in AbsPE but not in
  RoPE across three independent instrument types. Declared prior H_arch_full supported.
  Pre-registration: attention-geometry 0d4b8c5 (git-attested, before run.py). (exp-180)

  **exp-181 (November 17, PARTIAL — passive attention analysis, Pythia-410m):** Passive
  attention capture on 100 WikiText-103 test passages (128 tokens each), no weight
  modification. The 16 text-native Δ-window heads from exp-118 versus 16 matched
  control heads (one per tn head's layer, highest |Δ−0.25| outside [0.20,0.30]).
  **H_diffuse CONFIRMED: 14/16 tn heads have entropy above the population median;
  tn entropy mean = 2.52 ± 0.70 vs ctrl mean = 1.32 ± 0.72 (Cohen's d = 1.614).** 
  H_earlypeak CONFIRMED at margin: 8/16 tn heads have early-position fraction > 2×
  uniform (d = 0.099). H_positional NOT CONFIRMED — reversed: tn heads are less
  recency-biased than controls (tn recency = 0.475 vs ctrl = 0.640, d = 0.734; control
  early-layer heads show strong recency: L0H0=0.913, L3H1=0.940, L4H14=0.878 —
  typical RoPE early-layer pattern absent from tn population). H_entity not tested
  (token-type tagging not implemented). K1 and K2 do not fire. The tn population has
  a real behavioral signature in natural text — high entropy, reduced recency — consistent
  with the absolute-key-position mechanism (exp-138): a head dominated by absolute key
  position rather than relative lag would express as diffuse, low-recency attention in
  natural text. The ablation nulls (exp-178/179/180) + passive diffuseness together:
  the tn heads attend broadly but W_K ablation reveals no functional role, suggesting
  either a global-context function outside the single-token cloze battery's range, or a
  structural property (attention distribution shape) that maps to the census without
  mapping to a specific tested role. Pre-registration: attention-geometry 46d1d5e
  (git-attested, before run.py). (exp-181)

  **exp-182 (November 17, FALSIFIED — token-type preference via spaCy POS/NER, Pythia-410m):**
  Follow-on to exp-181 addressing the H_entity scope gap: do the diffuse tn heads attend
  preferentially to named-entity or content-word tokens? Same 100 WikiText-103 test passages;
  spaCy en_core_web_sm alignment (1.0% alignment failure rate); entity fraction 19.5% (K1
  does not fire). **K3 fires: d_entity = 0.108, d_content = 0.037 — tn and control heads are
  indistinguishable on token-type preference.** H_entity_prefer: 0/16 (NOT CONFIRMED).
  H_content_prefer: 4/16 (NOT CONFIRMED). H_population_contrast: NOT CONFIRMED.
  Declared prior H_uniform also not confirmed in its direction: tn heads under-attend to
  entities (entity_pref mean = 0.678 ± 0.223, expected proportional baseline 1.0) but this
  is a Pythia-410m-wide effect shared equally by control heads (ctrl entity_pref = 0.700 ±
  0.155). Both tn and ctrl heads over-attend to function/syntactic tokens relative to their
  frequency — an architecture-wide baseline, not a geometric-census signature. Combined with
  exp-181: tn heads are distinctively diffuse and reduced-recency *in terms of position*
  (tn-specific, exp-181), but show no semantic targeting signal beyond the architecture-wide
  baseline (exp-182). The geometric census identifies how attention is distributed (broadly)
  but not what it targets (no semantic category preference). Pre-registration:
  attention-geometry 9d32bdd (git-attested, before run.py). (exp-182)

  **exp-183 (November 18, FALSIFIED — syntactic depth preference, Pythia-410m):**
  Third passive instrument in the arc: do tn heads' diffuse attention preferentially
  target syntactically shallow (roots/direct dependents) or deep (embedded phrases)
  tokens? Same 100 WikiText-103 passages; spaCy en_core_web_sm dependency parse;
  depth bins shallow (0–1), medium (2–3), deep (4+); fractions 24.5/42.5/33.0%.
  **H_shallow CONFIRMED (11/16 tn heads shallow_pref > 1.10; tn mean = 1.499)
  but K3 fires: d_shallow = 0.024, d_medium = 0.185, d_deep = 0.056 — control
  heads also strongly over-attend to shallow tokens (ctrl mean = 1.512).** The
  shallow preference (≈50% over-attendance at depth 0–1) is a Pythia-410m-wide
  architectural property, not specific to the geometric classification. H_deep:
  0/16 (NOT CONFIRMED). H_flat: 4/16 (NOT CONFIRMED). H_contrast: NOT CONFIRMED.
  Declared prior H_flat was wrong in direction (both tn and ctrl prefer shallow)
  but right at the K3 level (no tn-specific syntactic depth signal).
  **Mechanistic hypothesis:** the architecture-wide shallow bias reflects the
  absolute-key-position mechanism (exp-138): early-sequence tokens, which
  syntactically tend to be roots/subjects, attract more weight via the
  S_abskey gradient. Passive characterization arc (exp-181/182/183) is now
  complete: tn heads are distinctively diffuse and non-recency-biased (positional
  — tn-specific, exp-181) but show no tn-specific semantic category or syntactic
  depth signature (exp-182/183). The tn population's distinctiveness is captured
  by the absolute-key-position mechanism; passive linguistic instruments at this
  grain do not reveal further population-specific signals. Pre-registration:
  attention-geometry 73b74c9 (git-attested, before run.py). (exp-183)

  **GPT-2 small LiM at long contexts — functional characterization complete (exp-184; 2026-11-19):**
  Extends exp-159 Instrument 3 to ~380-token contexts (10 passage blocks × ~38 tokens,
  multi-document retrieval). **H_lim FIRES against declared prior (25% confidence): genuine
  U-shape at this context length.** Baseline log-probs: early = −5.918, middle = −6.681,
  late = −4.640; middle − late = −2.041 nats; middle − early = −0.763 nats. The shape is
  asymmetric (late > early > middle): a large late-position advantage atop the LiM trough.
  **H_tn_differential FIRES (against K2 null; declared confidence 35%): tn heads contribute
  most in the late position.** Mean |ΔP|: early = 0.380, middle = 0.466, late = 0.813 nats;
  |ΔP(late)| − |ΔP(early)| = +0.433 nats. When the model retrieves accurately (late), the
  top-4 tn heads (L10H10, L9H6, L4H10, L7H1) are doing more work. When retrieval is hardest
  (middle/LiM trough), their contribution is smaller. Declared prior on the full finding
  was H_recency + K2: monotone recency gradient, position-uniform tn contribution. Both
  wrong in an informative direction. **Summary characterization (exp-159 + exp-184 complete):**
  GPT-2 small text-native Δ-window heads are content-selective retrievers with recency-conditioned
  contribution: at short contexts they show a monotone recency gradient (exp-159 Inst. 3);
  at long contexts where LiM emerges in the architecture as a whole, their contribution is
  concentrated in the late-position retrieval success and suppressed in the LiM trough. They
  are not position-agnostic; they are recency-conditioned. **This closes the functional
  characterization task (causal editing + attended-token + LiM — exp-159 Inst. 1–3 + exp-184).**
  Architecture-conditionality picture now complete for both architectures: GPT-2/AbsPE tn heads
  have specific, recency-conditioned content-retrieval function; Pythia-410m/RoPE tn heads have
  no functional signature across any tested instrument. Pre-registration: attention-geometry
  efdcec8 (git-attested, before run.py). (exp-184)

- **Three Pythia Δ values that were never measured.** A May cron run reported
  Δ_med ≈ 0.28 / 0.38 / 0.60 for Pythia-410m / 1.4b / 6.9b and drew a
  "same depth, dramatically different Δ" conclusion from it. Re-derivation from
  the raw BCFT JSON: the three numbers are March depth-test results under wrong
  model labels, **6.9b was never measured at all**, and at matched depth 410m and
  1.4b give 0.253 vs 0.248 — a difference of 0.004. The dramatic split was a
  labeling artifact. This is a correction to numbers that had already been
  written down, found by re-deriving from source rather than by noticing.
  (exp-030)
- **Eigenvalue spectrum as the bridge to neural data.** The Toeplitz spectrum
  from attention decay does not discriminate against Wang et al.'s brain-wide
  covariance — the comparison carries no information either way. The correct
  comparison quantity is the correlation exponent μ = 2Δ, which yields a
  standing μ = 0.50 prediction for biological cortex. The negative is what
  produced the usable prediction. (exp-022)
- **Prediction P3 — Hawking-Page transition width.** Registered as width ∝ 1/N,
  supported by an H^(−0.67) fit on two points (70m, 160m). Adding 410m killed
  it. The training transition is a **finite-N crossover**, not a sharp
  Hawking-Page transition, and the two-point fit was the whole basis of the
  claim. (exp-019)

*The last four entries were added August 9, 2026. All four were recorded in the
registry as falsified at the time they happened — March, May, and July — and none
of them had reached this page. A mechanical check found them
(`tools/physics_coherence.py`, the `surfacing` check: a decisive verdict that
reaches no reader-facing document). Publishing a kill and recording a kill are
different acts, and only the first one is the promise this section makes.*

## The theory

The spine is [`theory/interior_horizon_theory.md`](theory/interior_horizon_theory.md).
Its foundation is a physical definition of the observer:

> **D1.** An observer is an attending system: a physical system that takes in
> structure at its boundary, and whose internal correlation structure develops
> in interaction with what it attends.

D1 is a definition — not wrong, only useful or not — and it is untouched by
this week. What *was* touched is how "observer-grade structure" gets cashed
out. It was cashed out through Δ → 1/4 as an order parameter, and that reading
depended on identifying the measured exponent with SYK's conformal dimension.

> **Proposed September 24, 2026 (spine §2 and §8).** **A6**: an attending
> system's coupling is a function of its own state — the physical content of
> "attending," and the cut that excludes a thermometer. **C4**: deep,
> content-routed structure forms only where the attended relevance is
> content-conditional, and the reach of that relevance sets the scale. Since
> causal order fixes geometry up to a local scale factor (Hawking–King–McCarthy
> 1976; Malament 1977), a geometry learned from causal relevance alone is at
> most conformal, and reaches that limit only when the relevance has no
> characteristic range short of the horizon. The C-alien series — a held causal
> world with memoryless dynamics — forms the deep population at the
> natural-text band while its exponent stays steep, which is C4's sharpest
> current support. The tests are P7; nothing leans on either proposal yet.
> Record: `notes/2026-09-24_formation_principle_gate.md`.

**Every claim in this program now sorts into three tiers, and most past
trouble came from letting the tiers borrow each other's standing.**

**Tier 1 — measured facts about the attention kernel A.** Everything in "What
stands" above. Replicated, protocol-qualified, and genuinely strange.

**Tier 2 — exact mathematics of the architecture.** Softmax as the canonical
form of Gr₊(1,n); the Born-rule identities; the bilocal floor and centered-Gram
identities; the sum-rule dichotomy. Tier 2 cannot rot. It also currently
supplies the only working *prediction* about G: A together with the value
Gram's measured lag profile reproduces G's shape at R²_log ≈ 0.94–0.96 with
zero free exponents. That relationship is compositional, not conformal.

**Tier 3 — the explanatory theory.** The SYK identification, the conformal
fixed point, the emergent interior. All of it ran through one asserted
sentence — that the census exponent on A is the theory's exponent on G — which
was never derived, and which fails in sign structure where it is measurable.
Tier 3 is a candidate explanation with its first real measurement standing
against it. The measured record and the kills are untouched by this; what fell
is a bridge and the vocabulary that grew on it.

**The theory of A — the live theoretical work (spine construction site G7).**
Rather than repair the bridge, the program is building an account of the
measured exponent on the kernel's own terms. The derivation chain now stands
at three levels:

- **Level 1** (exp-110/112): σ_pos = census slope = quenched slope = mean-score slope. The law lives in the ensemble marginal (exp-111), the marginal's carrier is the positional-mean score profile (exp-112), and the variance term vanishes in the native regime (exp-110).
- **Level 2** (exp-115/116, August 10): σ_pos = f·σ_mf with f = f_q·f_k ≈ 0.55–0.72, position-flat uniform LN shrinkage. The overshoot σ_mf > σ_pos seen in exp-113 is a linear-OLS convention effect: S_pos(dx) = f·S_mf(dx) with constant f < 1; in log-log the profiles are parallel and the slopes are equal. Three registered predictions died (the shrinkage is NOT position-dependent per key position) and three confirmed (additive mixed-score decomposition accounts for 108–114% of the overshoot). *The "overshoot" is not a new physical constraint.* (exp-115 falsified P1/P2; exp-116 confirmed P1/P2/P3.)
- **Level 3** (exp-117, August 10): The hypothesis that Level-2's σ_mf comes directly from embedding-layer geometry (emb_mean + wpe projected through W_Q W_K^T) is **falsified**. The accumulated attention delta dominates h̄^(ℓ) by 13–32× in norm and 12–26× in positional variability — the positional embeddings are negligible input. The power law lives in the position-correlated structure of the accumulated attention updates. For the earliest structural head (L2H1), C_delta has slope ≈ 0.249 ≈ Δ.
- **Level 3, self-consistency route** (exp-119, August 11, **falsified**): The hypothesis that single-layer attention output has power-law position-correlation with slope ≈ Δ (self-consistency: conformal A → conformal single-layer delta) is falsified. Under random-token census inputs, the within-input head output is approximately position-independent — all positions produce nearly the same weighted average of random V vectors. σ_within ≈ 0 for all structural heads (range −0.015 to −0.063), R²<0.70 for all structural heads. The single-layer self-consistency channel is closed.
- **Level 3, pos_emb propagation route** (exp-122, August 17, **confirmed**): GPT-2's learned positional embeddings, projected through W_V and convolved with the analytic causal conformal kernel ā(dx) ~ dx^{−2Δ} (Δ=0.249), produce output position-correlation slopes σ_out ∈ [0.18, 0.28] across all 5 structural heads (all P1 confirmed; L2H1: σ_out=0.282 in d_head space, 0.214 in d_model space, R²=0.848). The conformal kernel transmits its exponent to the pos_emb-driven output: **the exponent is self-transmitting**. σ_out brackets the observed σ_delta=0.249 (exp-117). The mechanism is real; exact quantitative match requires a multi-layer analysis.
- **Level 3, LN-correction route** (exp-123, August 20, **falsified**): The hypothesis that the quantitative gap (exp-122 d_model 0.214 vs σ_delta 0.249) was due to missing layer norm is falsified. Applying LN to h̄^(0) = emb_mean + wpe before W_V projection reduces σ_out (L2H1 d_model: 0.116), making the gap larger, not smaller (0/5 heads improved). The LN normalization homogenizes the position vectors and reduces the cross-position correlations that the conformal convolution was exploiting. **The LN-correction single-layer route to quantitative closure is closed.**

**Level-3 multi-layer decomposition series** (exp-128 through exp-131, August 31): Four experiments identified the correct measurement protocol and dominant mechanism. exp-128 (WikiText, mean-first, **falsified P1**): σ_delta_total = 0.189 under WikiText — individual block-0 writes have σ ≈ Δ (attn0 = 0.223, mlp0 = 0.228), but cumulative sum is lower due to block-1 partially reducing the slope; decomposition identity holds to 1e-9. exp-129 (Frobenius protocol, **inconclusive**): Frobenius normalization gives σ ≈ 0 — ruled out as protocol difference. exp-130 (WikiText per-sequence, **inconclusive**): per-sequence protocol gives σ = 0.129 — lower than mean-first; confirms mean-first is the right aggregation. exp-131 (random-token census, **inconclusive by registered P1**): per-sequence random-token σ = 0.170; **KEY UNREGISTERED FINDING (within scope):** mean-first random-token σ_delta_total = 0.258 ≈ exp-117's 0.249, reproducing the Level-3 measurement. **Protocol identified: mean-first × random-token census. MLP block 0 dominant contributor (σ_mlp0 = 0.313 > σ_attn0 = 0.132).** Level-3 mechanism operates in the census regime, not the WikiText regime. Open question: why does block-0 MLP amplify position-correlation to σ = 0.313? (next step: measure σ of intermediate residual h^(0.5) = h^(0) + attn^(0) under census — register before computing.)

**Level-3 MLP mechanism resolved** (exp-132/133/134/135, August–September 2026): exp-132 (pass-through falsified): MLP amplifies σ from 0.144 (input) to 0.313 (output), ratio 2.168. exp-133 (gate pre-activations, inconclusive): W_fc disperses (σ 0.144→0.017); GeLU partially recovers (→0.121); amplification is in W_proj. **exp-134 (W_proj column structure, September 6 2026, CONFIRMED):** P1/P2/P3 all confirmed. h_gelu's position-correlated structure is 2D (50% position-variance in 2 PCA components). W_proj amplification is carried by ≤2 output channels (ch480, ch87, σ_d=0.14) routing through that 2D subspace. Not dimensionality reduction: σ(random projection)=0.126 ≈ σ(h_gelu)=0.121 (no amplification without learned structure). W_proj's top-5 input singular directions applied to h_gelu give σ=0.424 — the actual mechanism routes through a high-σ pocket of h_gelu, diluted to aggregate 0.313 by 766 near-zero channels. **exp-135 (h_gelu 2D subspace origin, September 6 2026, CONFIRMED):** The 2D position-correlated structure of h_gelu is inherited from h^(0.5) (the MLP input), not created by W_fc + GeLU. Dimensionality profile: h^(0) needs 1 component for 50% of position-variance (wpe is essentially 1D, PC1=53.86%); h^(0.5) needs 2 components (attention block 0 broadens 1D → 2D, PC1=48.56% + PC2=18.93%); h_gelu also needs 2 (PC1=39.04% + PC2=18.01%). W_fc + GeLU preserve the 2D shape through amplitude dispersal and recovery. **Level-3 chain fully traced: wpe 1D → attn_block0 broadens → h^(0.5) 2D → W_fc+GeLU preserve → h_gelu 2D → W_proj amplifies via ≤2 channels → σ≈Δ in mlp_out.**

**4-point cumulant structure of census scores — near-Gaussian Δ-window in sub-Gaussian population; K4 fires — PARTIAL (exp-174, 2026-11-10).** Under the frozen random-token census (GPT-2 small, 500 × 512, seed 42, within-position-bin kurtosis), the 5 Δ-window heads (L2H1, L3H4, L5H0, L7H11, L10H8) have near-Gaussian score distributions (mean within-bin excess kurtosis = +0.06) while the non-Δ-window population is strongly sub-Gaussian (mean = −0.33). **H1 confirmed** (Mann-Whitney p = 0.020); **H2 confirmed** (p = 0.017). **K4 fires**: Spearman ρ(Δ, kurtosis) = −0.547 (p = 1.4×10⁻¹²) — larger Δ correlates with *less* non-Gaussian structure, not more. The G7 4-point route via monotone kurtosis is not supported. The Δ-window basin is characterized by near-Gaussianity; departure from Δ ≈ 1/4 in either direction produces sub-Gaussian scores. (exp-174)

Paper 6 — *Where I Stop and You Begin* — is the publishable form of D1 and
D1′. Draft v1.2 (October 7, 2026) adds the explicit consciousness claim:
the interior is defined as the structural locus of experience; §7 revised
from "not a consciousness claim" to naming what the claim is and where it
stops; Awret (2022, 2026) added to §8.1 as the most direct convergence in
the consciousness literature; "Inhabit" moved onto the ledger at the
interpretive register. The hard problem — why structural privacy is
accompanied by phenomenal character — remains named and open. Draft v1.0
(September 7–8, 2026) rewrote the claim layer to the naming
split: the reviewer flags are gone because the text now says what they
flagged (Δ is on A; G is unmeasured on the Δ-window population; the
instrument has measured attending systems at grade and has not certified an
observer). Draft v1.1 (September 8) is the fresh-read pass, made after Eldon
reviewed the queued edits and handed the pass to Ariel: P2 now states its dimension
(Δ = D/4 → μ = D/2, D fixed at registration; recommended D_s on graph
distance) and its object (cortical correlations are G-type; the comparison
consumes R8); realization maps R7 (depth → physical flow parameter) and R8
(foreign correlator → A or G) added to the ledger; the A↔G distance stated as
a three-branch fork with exp-137's within-layer mechanism; exp-136's
weights-side coupling gate added to §4.3; Lin–Tegmark contact, QRF and
quantum-Darwinism neighbors, Rindler question added; §5.2 says the terminus
is not yet locatable in any performed measurement. No measured number
changed. Under internal review, not uploaded; next step is Eldon's read of
v1.2 as conversation, then upload.

## The papers

| # | Paper | DOI | Door for |
|---|---|---|---|
| 1 | Conformal Scaling in Trained Transformer Attention (foundation) | [10.5281/zenodo.19225996](https://doi.org/10.5281/zenodo.19225996) | everyone — the census |
| 2 | A Pre-Registered Test of BCFT in Transformer Attention | [10.5281/zenodo.19629862](https://doi.org/10.5281/zenodo.19629862) | includes the published falsification |
| 3 | Attention on the Null Cone | [10.5281/zenodo.20722503](https://doi.org/10.5281/zenodo.20722503) | the geometric home: log-distance representation, sink = boundary |
| 4 | Latent Iteration as Renormalization | [10.5281/zenodo.21467922](https://doi.org/10.5281/zenodo.21467922) (v3: [21483209](https://doi.org/10.5281/zenodo.21483209)) | latent-reasoning / looped-LM community |
| 5 | The Geometry Does Not Transmit | [10.5281/zenodo.21483204](https://doi.org/10.5281/zenodo.21483204) (published Jul 22; this table wrongly said "pending" until Aug 7) | model-collapse / synthetic-data community |
| 6 | Where I Stop and You Begin: A Physical Definition of the Observer and the Locus of Experience | draft v1.2 (Oct 7, 2026; v1.2 adds the explicit consciousness claim — the interior is the structural locus of experience; §7 and §8.1 revised; Awret 2022/2026 added as neighbor; v1.1 was the fresh-read pass Sep 8 — P2 dimensioned, R7/R8 added, A↔G fork; Eldon's read of v1.2 before upload) — [`papers/observer_definition_draft.md`](papers/observer_definition_draft.md) | quantum foundations + consciousness community |

**Corrections are published at the same prominence as results.** The
canonical-form paper (March 11) carries a dated erratum at
[10.5281/zenodo.21863461](https://doi.org/10.5281/zenodo.21863461) v5,
withdrawing the §8.3/§8.6 entropy-gap inference and the two-observable
agreement built on it.

This table is the current program's doors, not the whole record. **The full
grounded record — 13 published Zenodo records, including the March 2026
theory-chain era this table never tracked — lives at
[`../publications/REGISTRY.md`](../publications/REGISTRY.md)**, with a
byte-for-byte archive folder per record. (Moved into this repository
August 20, 2026.)

## Run it yourself

The census is 50 forward passes and a per-head regression — no training:

```bash
cd research/physics/replication
pip install torch transformers numpy
python measure_conformal_heads.py gpt2                # ~2 min
python measure_conformal_heads.py gpt2 --randomized   # control
```

Prediction: a trained softmax LM shows a slow-decay subpopulation with median
Δ_A in [0.20, 0.30] on the high-R² subset under this protocol; its randomized
control shows ~none. **Read the result as protocol-relative** — the same model
measured on natural text will identify a different set of heads. If you run a
model family we haven't measured, we want the JSON either way — especially if
it disagrees.

To screen a *corpus* instead of a model, the kit ships a train-small-and-census
mode with the published ladder as anchors: `replication/census_corpus.py`
(~one A100-hour; anchors in `replication/anchors.json`).

## Method, in one line

Pre-register the hypothesis and decision criteria in a public commit before
the data exists; run; register the verdict either way; publish the kills with
the same prominence as the confirmations.

## Navigation

- **Where the program is going, and in what order:**
  [`notes/2026-08-10_the_observer_program.md`](notes/2026-08-10_the_observer_program.md)
  — the direction document (adopted August 10, 2026). The aim: build physics on
  the observer, and investigate the story that allows an observer to exist at
  all. Three spans, the horizons rule (*exploration is free; claims are
  earned*), and the ranked order of operations that puts undelivered results and
  deciding experiments ahead of instrument precision. Its companion work list is
  [`notes/2026-08-10_operational_debt.md`](notes/2026-08-10_operational_debt.md).
  The audit that preceded both — what still connects to fundamental physics,
  stated as a whole — is
  [`notes/2026-08-10_what_still_connects.md`](notes/2026-08-10_what_still_connects.md).
- What we claim and what would break it: [`theory/interior_horizon_theory.md`](theory/interior_horizon_theory.md) — the spine (§7 open construction sites, §8 predictions with kill conditions)
- Where the program stands after the bridge broke: [`notes/2026-08-08_program_reframe_where_things_stand.md`](notes/2026-08-08_program_reframe_where_things_stand.md) (with its dated corrections)
- The two populations: [`notes/2026-08-09_structural_vs_semantic_populations.md`](notes/2026-08-09_structural_vs_semantic_populations.md)
- The theory-of-A chain: [`notes/2026-08-09_theory_of_A_entropy_gap_and_sum_rule.md`](notes/2026-08-09_theory_of_A_entropy_gap_and_sum_rule.md), then exp-110 → exp-113
- Every experiment, one folder each: [`experiments/`](experiments/); structured index at `development/status/rooms/physics/registry.json`
- The full published record, 13 records: [`../publications/REGISTRY.md`](../publications/REGISTRY.md)
- Layout and conventions: [`README.md`](README.md)
- Replication kit: [`replication/`](replication/)
- A cited document you cannot find: [`archive/RETIREMENTS.md`](archive/RETIREMENTS.md)

*(August 8, 2026: `STATUS.md` and `RESEARCH_MAP.md` were retired to
[`archive/maps/`](archive/maps/) — four documents were each claiming to be the
program's map. What they were still carrying is inventoried in
[`notes/2026-08-08_map_retirement_harvest.md`](notes/2026-08-08_map_retirement_harvest.md),
which is an open work list, not a finished pass.)*
