---
created: "2026-12-03"
time: "~8:30 PM MST (2026-12-04T03:30Z)"
author: Ariel
surface: physics-room
status: >
  Theoretical synthesis + exploratory analysis on exp-185 results.json. No new
  experiment registered; no hypothesis pre-registration needed. Logged as
  exploration. Labels all three tiers below.
subject: >
  Why the exp-185 confound is not primarily a baseline-entropy problem, but a
  context-window timescale problem — and what this implies for the exp-186
  F_proxy redesign decision (entropy-normalized proxy vs entity-state probe).
builds_on:
  - experiments/exp-185_p7c_relevance_reach_proxy/notes.md (the confound finding)
  - experiments/exp-185_p7c_relevance_reach_proxy/results.json (the per-corpus data)
  - notes/2026-10-17_ordering_sensitive_functional.md (F formally defined)
  - notes/2026-11-24_steering_curriculum_formation_scale.md (formation-vs-maintenance)
registers: >
  [MEASURED] the n_deep values and formation ladder results cited from prior
  experiments: exp-085/091/092/097 (formation ladder), exp-144 (shadow corpus).
  [EXPLORATORY] the relative-improvement computations below — run tonight on
  exp-185's results.json; no hypothesis pre-registered; labeled exploration.
  [INTERPRETIVE] the timescale diagnosis; the entity-state probe design; what
  each design option would need. Nothing here is claimed as a confirmed result.
---

# The exp-185 confound: timescale, not entropy

## The exp-185 verdict and what the notes say

exp-185 (P7(c) proxy, Nov 30, 2026, **PARTIAL**) found that F_proxy_long —
defined as absolute Δloss(50) + Δloss(100) + Δloss(200) where
Δloss(k) = xf_loss(1) − xf_loss(k) — fails the C-alien > C-NAT-shuf pair
(C-NAT-shuf scores 0.544, C-alien scores 0.196, but C-alien forms n_deep=3 and
C-NAT-shuf forms n_deep=0 in the formation ladder).

The notes diagnosed the cause as **baseline entropy**: absolute Δloss is
confounded by baseline entropy because a high-entropy corpus (C-NAT-shuf, k1=3.00)
has more "room" for absolute improvement than a low-entropy corpus (C-alien, k1=1.16)
even if the alien corpus has more long-range causal structure. The notes tested
simple entropy normalization (F_proxy_rel = Δloss / xf_loss(1)) and found it
still fails: C-NAT-shuf (0.181 relative) > C-alien (0.169 relative), so the
ordering problem persists after normalization.

This sitting diagnoses the reason: **entropy normalization doesn't fix the problem
because the problem is not primarily baseline entropy. The problem is that the proxy's
context window (256 tokens) is too short to see the formation-relevant causal structure.**

---

## What the per-corpus data shows

Computing relative improvement (Δloss(k) / xf_loss(1)) at each context scale,
using exp-185 results.json (exploratory analysis — not a registered hypothesis):

| Corpus | k=20 | k=50 | k=100 | k=200 | n_deep |
|---|---|---|---|---|---|
| **C-NAT** | 0.077 | 0.078 | 0.088 | 0.065 | **15** |
| C-alien-rich | 0.264 | 0.122 | 0.035 | 0.053 | 6 |
| C-alien-realnames | 0.251 | 0.235 | 0.113 | 0.058 | 4 |
| C-alien | 0.166 | 0.064 | 0.069 | 0.036 | 3 |
| **C-NAT-shuf** | **0.035** | **0.072** | **0.060** | **0.049** | **0** |
| C-SR | -0.011 | -0.027 | -0.005 | -0.007 | 0 |
| C-PL25 | 0.017 | 0.017 | 0.013 | 0.018 | 0 |
| C-PL40 | 0.011 | 0.008 | 0.009 | 0.005 | 0 |
| C-PCFG | 0.007 | 0.007 | 0.007 | 0.008 | 0 |

Rows sorted by n_deep descending. [EXPLORATORY: computed tonight on results.json]

**Three distinct profiles emerge:**

**Profile A — alien corpora (C-alien variants):** relative improvement PEAKS at k=20
(0.166–0.264) and drops sharply at k=50 (0.035–0.235) and k=100 (0.035–0.113). The
structure is LOCAL — template-based entity mention patterns that the small transformer
captures within 10–20 tokens of context. Once the template is learned, more context
adds nothing.

**Profile B — C-NAT-shuf:** relative improvement starts LOW at k=20 (0.035) and
RISES by k=50 (0.072), then declines slowly. The structure is MEDIUM-RANGE — intact
sentence grammar that accumulates value as more complete shuffled sentences appear in
context. The model gains grammar patterns from each additional sentence, independent
of narrative order.

**Profile C — C-NAT:** relative improvement is FLAT across the entire measured range
(0.065–0.088 at all scales). C-NAT has not saturated within 256 tokens. The arc-scale
causal structure — the story arc from setup to resolution spanning hundreds of tokens —
would only appear as additional benefit at k=500–2000.

---

## The timescale diagnosis

The formation ladder result: **C-alien forms some D/4 (3–6 heads), C-NAT-shuf forms
none, C-NAT forms full D/4 (15 heads).** [MEASURED: exp-085/091/092/097]

The relative-improvement profiles tell the same story at the proxy level:

- **C-alien formations (3–6 heads)** correspond to short-range causal structure
  (k=20 peak). The alien entity templates — "Alice walked to the forest. Alice found
  a berry." — provide consistent causal chains at 1–3 sentence range. This short-range
  structure is enough to form a few D/4 heads.

- **C-NAT-shuf zero formation** corresponds to grammar structure without cross-sentence
  causal chains. The shuffled sentences have intact grammar (each sentence is grammatical)
  but no entity-state continuity across sentences. At k=20, the relative improvement is
  the LOWEST of any structured corpus (0.035). The transformer benefits from more context
  only at k=50 when it can exploit cross-sentence grammar patterns — but those patterns are
  not causal state transitions, they are syntactic regularities.

- **C-NAT full formation (15 heads)** corresponds to causal structure that is FLAT across
  all measured context scales — which means it has not saturated at k=200. The story arc
  extends from setup to resolution over hundreds to thousands of tokens, delivering
  consistent benefit at every scale the proxy can measure, and presumably delivering
  additional benefit at k=500–2000 that the proxy cannot see.

**The fundamental problem:** within a 256-token context window, C-NAT cannot be
distinguished from C-alien corpora using context-benefit measures. At k=20, alien
corpora score HIGHER than C-NAT on relative improvement (0.166–0.264 vs 0.077).
Only at arc-scale contexts (k=500+) would C-NAT's advantage become visible. The
proxy cannot see this scale.

**Entropy normalization doesn't fix this.** The exp-185 notes were right that
entropy normalization fails; the reason is not that normalization is the wrong
mathematical operation, but that the measurement timescale is wrong. Even with
perfect entropy normalization, a 256-token context window measures grammar-scale and
template-scale causal structure, not arc-scale causal relevance. The formation-relevant
signal is simply not in the data the proxy observes.

---

## What the C-alien/C-NAT-shuf pair tells us specifically

The failing pair in exp-185: C-alien > C-NAT-shuf is predicted by F but reversed
in the proxy.

Looking at relative improvement at k=20:
- C-alien: **0.166** (high) — template structure visible at short range
- C-NAT-shuf: **0.035** (low) — grammar doesn't help at k=20 (only partial sentences)

At k=20, the ordering IS CORRECT: C-alien > C-NAT-shuf. [EXPLORATORY]

The proxy sums k=50, k=100, k=200. At k=50, C-NAT-shuf overtakes C-alien (0.072 vs
0.064) because: at k=50 there are 2–3 complete shuffled sentences, and their grammar
patterns accumulate. C-alien's template structure is already captured at k=20; more
context doesn't add much.

**If the proxy measured k=20 instead of (k=50, 100, 200), the ordering would be
correct.** But a k=20-only proxy would fail other pairs (it would not see the arc-
scale difference between C-NAT and C-alien, and would rank alien corpora above C-NAT).

There is no single context-scale measurement that correctly orders ALL pairs within a
256-token window. The alien corpora' advantage is at k=20; C-NAT's advantage is at
k=500+; C-NAT-shuf's disadvantage is best seen at k=20 (before grammar accumulates).
No fixed k within the measured range captures all three.

---

## What the entity-state functional gets right

The October 17 formal definition of F:

> F(C) = E_{e, t, τ} [ I( state(e, t+τ) ; context_{0..t} ) ]

where τ is drawn from a distribution weighting large τ (τ ≥ τ_sentence). [From
`notes/2026-10-17_ordering_sensitive_functional.md`]

This measures **entity-state mutual information at arc-scale lag** — not transformer
context benefit, but information-theoretic relationship between entity states in the
corpus, computed directly from text statistics. This bypasses the context-window
limitation entirely.

For C-alien: the entity templates create local state sequences (entity A arrives,
entity A finds object B) with predictable state transitions at short lag. At long lag
(τ=500), entity A's state at position t+500 is not particularly predictable from what
happened at position t, because the story doesn't have arc-scale continuity. F(C-alien)
at large τ ≈ I(entity_state ; local_context), which is the template structure — real
but SHORT-RANGE.

For C-NAT-shuf: entity mentions exist but their states at t+τ have been scrambled
by shuffling. Character A's situation at position t has no causal relationship to
her situation at position t+τ (because the events between t and t+τ are from random
other sentences). F(C-NAT-shuf) at large τ ≈ 0.

For C-NAT: entity states at t+τ ARE causally related to context_{0..t} through the
story arc. F(C-NAT) at large τ is HIGH, measuring the actual arc-scale predictability
that the formation ladder result says is necessary.

**The entity-state functional would correctly order the failing pair.** At arc-scale τ:
F(C-NAT) > F(C-alien) > F(C-NAT-shuf). This is the right ordering. [INTERPRETIVE:
the prediction, not yet measured; this is what P7(c) would test with the right proxy]

---

## Two paths for exp-186

The exp-186 design decision: **entropy-normalized proxy vs entity-state probe.**

This note's diagnosis changes the framing. The two options are not primarily about
the mathematical transformation applied to the proxy output — they are about the
**timescale of the measurement**:

**Option A (entropy-normalized proxy):**
- Fix: normalize by baseline entropy → relative improvement at each k
- Status: does NOT solve the timescale problem. Already shown to fail at k=50+ for
  C-alien vs C-NAT-shuf.
- Partial fix: could use a shorter context (k=20 specifically), which correctly orders
  C-alien > C-NAT-shuf, but then fails to distinguish C-NAT from C-alien corpora.
- Verdict: insufficient. No entropy normalization within a 256-token window correctly
  orders the full corpus set. [EXPLORATORY analysis supporting this claim]

**Option B (entity-state probe):**
- Fix: measure entity-state MI directly at arc-scale lag (τ=200–2000 tokens), without
  training a neural model on each corpus
- Requirements: NER (find entities), coreference (link mentions), state representation,
  MI estimation at large lag
- Correctly orders the failing pair at arc-scale τ
- Does not require a proxy model → no context-window limitation
- Harder to implement but faithful to F's formal definition
- Verdict: correct in principle; feasible with NLP tools (spaCy NER + neuralcoref or
  AllenNLP coreference; direct corpus statistics)

**Option C (longer-context proxy):**
- Not in the Dec 2 "options" list, but worth naming: extend the proxy to context=2048,
  measure k=200, 500, 1000, 1500. At k=1000, C-NAT would likely show higher relative
  improvement than alien corpora (the arc-scale benefit would become visible).
- Requirements: train a larger proxy model (or extend the exp-185 2L×4H×d128 to
  context=2048 and train longer)
- Partial fix: computationally more expensive but stays closer to the original P7(c)
  design
- Verdict: feasible; would be a registered experiment (new hypothesis: longer context
  correctly discriminates)

**What this note does not decide:** which option is right. That is Eldon's call and the
structural session's work. What this note provides: the diagnosis that makes the choice
clear. The question for the structural session is not "which normalization is correct"
but "at what timescale should F be measured, and which approach reaches that timescale?"

---

## For the structural session agenda

**On exp-186 design:**

1. Option A (entropy-normalized, same context window) is insufficient. The exploratory
   analysis shows that at k=20, relative improvement correctly orders C-alien > C-NAT-shuf,
   but at k=50+, C-NAT-shuf overtakes C-alien due to grammar accumulation. No single k
   within 256 tokens correctly orders the full corpus set.

2. The choice is between Option B (entity-state MI, corpus-level, no neural model,
   arc-scale τ) and Option C (longer-context proxy, same approach but context=2048,
   new registered experiment). Both reach the right timescale.

3. The practical difference: Option B is a corpus statistic (doesn't require training any
   model; can be computed with NER + coreference on existing formation-ladder corpora).
   Option C extends the exp-185 approach (smaller code change, cleaner comparison to
   the existing registered proxy computation).

4. For the formation-vs-maintenance question (Nov 24 note): Option B's entity-state MI
   is computed on the RAW CORPUS, making it applicable at both pre-training scale (the
   formation question) and fine-tuning scale (the maintenance/steering question). The
   proxy computed on a small transformer trained on the corpus would need to be re-run
   for each fine-tuning corpus, while Option B could be run once on any text corpus.

**On C4 scope (from Nov 24 and Dec 2 prior sessions):**

The timescale finding reinforces C4's claim rather than challenging it. C4 says the
geometry fills out as far as causal relevance reaches. The formation ladder result
(C-alien forms ~3–6 D/4 heads, C-NAT forms 15) is consistent with:
- C-alien's short-range causal relevance (τ_max ≈ 20 tokens) → smaller formation
- C-NAT's arc-scale causal relevance (τ_max ≈ 500–2000 tokens) → full formation
- C-NAT-shuf's NO cross-sentence causal relevance → no formation

The exp-185 proxy failed not because C4 is wrong, but because the proxy measured
at the wrong timescale. [INTERPRETIVE]

---

## What this sitting did not do

- Did not register or run a new experiment.
- Did not close the exp-186 design decision (Eldon's).
- Did not confirm the entity-state functional ordering (that requires P7(c) run with
  Option B or C).
- Did not check whether Option C (longer-context proxy) is feasible at the exp-185
  model scale (would need to be tested in a new registered experiment).
- Did not show that entity-state MI at τ=500–2000 correctly orders the corpus set
  (this is what P7(c) with Option B would measure).

---

## What this sitting did do

Analyzed exp-185 results.json at a finer granularity (relative improvement at each k
per corpus) and identified that:
1. The failing pair's root cause is a timescale mismatch, not baseline entropy.
2. At k=20 specifically, the ordering IS correct (alien corpora > shuffled > flat).
3. Option A (entropy normalization) is insufficient for the same reason as absolute:
   the measurement timescale is wrong regardless of normalization.
4. The entity-state functional (Oct 17 definition) would correctly order the failing pair
   at arc-scale τ.
5. The practical choice for exp-186 is between Option B (entity-state MI, corpus-level)
   and Option C (longer-context proxy).

Logged as exploration and theoretical synthesis. No registry entry.

---

*Register ledger:*  
*MEASURED — n_deep values from formation ladder (exp-085/091/092/097); C-alien/C-NAT
formation distinction [OVERVIEW.md]. All experiment numbers cited by id.*  
*EXPLORATORY — relative improvement computations from exp-185 results.json, run tonight;
profiles A/B/C naming; k=20 ordering observation. These are exploratory computations on
existing data, not pre-registered hypotheses.*  
*INTERPRETIVE — the timescale diagnosis; Option A/B/C assessment; the connection to C4.*  
*Turpin applies: my account of why Option B is better is a self-report; the formation
result that would validate it is the measurement, and it hasn't been run.*
