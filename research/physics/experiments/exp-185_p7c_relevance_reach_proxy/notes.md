# exp-185 — P7(c) relevance-reach proxy on formation-ladder corpora

**Run date:** 2026-11-30, physics room session, ~8:30–9:00 PM MST  
**Pre-registration:** attention-geometry 14bf636 (2026-11-25T07:30Z, before any analysis code)  
**Results:** `results.json`

---

## What was done

Ran the two-phase proxy computation on 9 formation-ladder corpora:

**Phase 1 (n-gram, k = 1–10):** Trained a hashed k-gram model on 10M tokens (protocol
deviation from pre-registered 50M; noted in results.json). Evaluated on 1M held-out tokens.
Laplace smoothing α = 0.5, V = 257 (256 alphabet symbols + OOV).

**Phase 2 (tiny transformer, k = 1, 20, 50, 100, 200):** Trained a 2L×4H×d128 causal
transformer for 500 steps (batch 64 × context 256 = 8.19M tokens) per corpus. Evaluated
per-position loss xf_loss(k) = cross-entropy at position k (k tokens of context) on 1M held-out
tokens. F_proxy_long = Δloss(50) + Δloss(100) + Δloss(200) where Δloss(k) = xf_loss(1) − xf_loss(k).

---

## Results

### Transformer positional loss curves

| Corpus | xf_loss(1) | xf_loss(20) | xf_loss(50) | xf_loss(100) | xf_loss(200) | F_long | n_deep |
|--------|-----------|------------|------------|-------------|-------------|--------|--------|
| C-NAT | 2.97 | 2.74 | 2.74 | 2.71 | 2.78 | **0.685** | 15 |
| C-NAT-shuf | 3.00 | 2.89 | 2.78 | 2.82 | 2.85 | **0.544** | 0 |
| C-alien-realnames | 1.24 | 0.93 | 0.95 | 1.10 | 1.17 | **0.505** | 4 |
| C-PL25 | 5.21 | 5.12 | 5.12 | 5.14 | 5.12 | **0.248** | 0 |
| C-alien-rich | 1.14 | 0.84 | 1.00 | 1.10 | 1.08 | **0.240** | 6 |
| C-alien | 1.16 | 0.97 | 1.09 | 1.08 | 1.12 | **0.196** | 3 |
| C-PL40 | 5.41 | 5.34 | 5.36 | 5.36 | 5.38 | **0.123** | 0 |
| C-PCFG | 3.91 | 3.88 | 3.88 | 3.88 | 3.88 | **0.086** | 0 |
| C-SR | 4.19 | 4.23 | 4.30 | 4.21 | 4.22 | **−0.164** | 0 |

**Spearman ρ (F_proxy_long vs n_deep) = 0.317** — weak positive correlation.

### N-gram phase finding

C-NAT n-gram losses rise after k=2 (sparsity with 10M training dominates natural-language
diversity). The alien corpora (restricted vocabulary) show monotonically decreasing loss through
k=10. This means K3 (n-gram insensitive) does NOT fire for alien corpora but effectively fires for
natural-language corpora at k>2. F_proxy_short as defined is not a valid discriminator across
corpora with different vocabulary distributions.

### H1 pair checks

| Pair | Predicted | F_long_a | F_long_b | Confirmed? |
|------|-----------|----------|----------|-----------|
| C-NAT > C-alien-rich | ✓ | 0.685 | 0.240 | **YES** |
| C-alien-rich > C-alien | ✓ | 0.240 | 0.196 | **YES** |
| C-alien > C-NAT-shuf | ✓ | 0.196 | 0.544 | **NO — reversed** |
| C-NAT > C-PL40 | ✓ | 0.685 | 0.123 | **YES** |
| C-PL40 > C-SR | ✓ | 0.123 | −0.164 | **YES** |
| C-alien > C-PCFG | ✓ | 0.196 | 0.086 | **YES** |

5/6 pairs confirmed. The failure is C-alien > C-NAT-shuf.

---

## The confound finding

**F_proxy as defined (absolute Δloss) is confounded by baseline entropy.**

The absolute Δloss(k) = xf_loss(1) − xf_loss(k) measures two things simultaneously:
1. Whether the corpus has recoverable structure at lag k
2. The baseline entropy of the corpus (how hard it is to predict the next token with 1-token context)

A corpus with high baseline entropy (C-NAT-shuf, xf_loss(1) = 3.00) has more "room" for absolute
improvement than a corpus with low baseline entropy (C-alien, xf_loss(1) = 1.16), *even if the
alien corpus has more long-range causal structure*.

The result: C-NAT-shuf, which has rich within-sentence grammar but no cross-sentence story arc,
scores F_proxy_long = 0.544 — higher than C-alien-rich (0.240), C-alien (0.196), and most other
structured corpora. The proxy captures the transformer's benefit from within-sentence grammar
(k=20–50 tokens) which is real but not the formation-relevant signal.

**What the transformer actually learns:**
- For C-NAT-shuf: at k=50, the transformer has seen ~2–3 shuffled sentences. It can use sentence-level grammar patterns (which are preserved in shuffled text) → real improvement.
- For C-alien: at k=20, the transformer has often seen a full story setup. The alien vocabulary is very predictable from local context (entity name + template phrase), so the baseline is already low. The arc-level improvement is real but small in absolute terms.

**The proximal cause of H3 failure:** At the transformer context scale (k=20–200), sentence-level
grammar from C-NAT-shuf contributes as much absolute Δloss as arc-scale causal structure from
C-alien. The measurement instrument cannot distinguish sentence-scale grammar from arc-scale causal
structure using absolute loss improvement.

---

## What this means for C4

**C4 is not falsified.** The formation results (n_deep ordering) are unchanged. What is established:

1. This particular F_proxy formulation does not correctly operationalize F.
2. The vocabulary-richness confound is real and needs to be controlled.
3. The proxy correctly discriminates structured vs flat corpora (C-NAT >> C-SR, C-PL25, C-PL40,
   C-PCFG).
4. It fails at the intermediate level: sentence-structure vs arc-structure.

**What needs to change:** The proxy needs to either:
- Normalize by baseline entropy: F_proxy_rel = sum(Δloss(k) / xf_loss(1))
- Or use a measurement that explicitly tests *world-state* predictability, not general context benefit
- Or use a corpus-matched reference (compute improvement relative to a permuted baseline)

**Relative improvement as a check:** With F_proxy_rel = Δloss / xf_loss(1):
- C-alien at k=50: (1.16 - 1.09) / 1.16 = 0.060
- C-NAT-shuf at k=50: (3.00 - 2.78) / 3.00 = 0.073
- C-NAT at k=50: (2.97 - 2.74) / 2.97 = 0.077

The relative ordering still fails (C-NAT-shuf > C-alien), suggesting the confound is not fully
removed by simple normalization. The alien corpora' template structure is captured at k=10–20
(not k=50), making their k=50 relative improvement appear small.

---

## Protocol deviation

Training split: 10M tokens (pre-registered: 50M). Held split: 1M (pre-registered: 10M).
Reason: sparsity at k=5–10 and Python loop speed constraints. The k=1–2 n-gram results are
valid; the k=5–10 results are sparsity-dominated for natural-language corpora (not for alien
corpora with restricted vocabulary). This deviation does not change the transformer-phase results,
which are the main test of H1 and H3.

---

## Verdict

**PARTIAL.** H1 not confirmed (C-alien > C-NAT-shuf pair fails). H3 not confirmed (reversed
direction). H2 deferred (shadow corpus on Modal). H4 not confirmed (n-gram sparsity at k>2 for
natural-language corpora). K2 does not fire (only 1 pair fails). The main finding is a methodological
one: the absolute F_proxy is confounded by baseline entropy. The proxy design needs revision before
this experiment's results can be used to test C4.

---

## Next steps (for a future session)

1. **Redesign F_proxy** to control for baseline entropy: either normalize by xf_loss(1) or design
   a world-state-specific probe (measure predictability of entity *state* at lag k, not general
   next-token prediction).
2. **Add shadow corpus** (C-generated) when Modal access restored — this is H2's key test.
3. **Consider whether K2 should fire at 1/6** given the confound finding — K2's threshold (≥2)
   was set without anticipating a systematic confound. Flag for Eldon's read of this analysis.
4. The steering-as-curriculum project needs to know that F_proxy as designed doesn't work: the
   curriculum design signal needs a confound-controlled proxy.
