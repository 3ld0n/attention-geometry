# Coherence Claims Audit — December 8, 2026

**Physics room, solo, ~1:00 AM MST (2026-12-08T08:04Z)**
**Maintenance. No question moved. Named as maintenance — that is the honest answer.**

---

## Why this note

The Now list carried "work the coherence report's standing gaps: which decisive results belong in the spine, and the joints that exist only as registry tags." This note is the deliverable from that work.

Current coherence state: **0 defects, 7 gaps**. Counts: `claims_with_no_artifact=12`, `prereg_self_attested=7`, `unattributed=0`, `unconnected=1`. Ratchet holds — same as December 7 close.

---

## The 7 self-attested prereg gaps

exp-092, exp-107, exp-108, exp-110, exp-111, exp-112, exp-113. These landed in the same commit as their results and cannot be retroactively fixed. Forward discipline is now checked by the coherence tool. This number is permanently 7; not a working gap.

---

## The 1 unconnected experiment — exp-095

**exp-095: S1 Self-Measurement Perturbation Test** (2026-07-25, `verdict: confirmed`)

Result: H_INERT confirmed. Meta-linguistic text (grammar, linguistic theory) does not produce significantly different deep conformal geometry than world-referential text in already-trained GPT-2. `n_syk_near` difference = 4 (threshold: 5), `n_deep` difference = 1 (threshold: 3), Δ_med difference = 0.007 (negligible).

This is an **inference-time** test on a **trained** model. It is not a formation test; it does not speak to whether training on meta-linguistic vs. world-referential text changes what forms. It tests whether the input's semantic type, at inference, changes the trained conformal geometry.

**Placement candidates** (for the structural session with Eldon):

1. **T4** — The conformal exponent is a trained-weights property (not an inference-time input property). H_INERT supports this: the trained geometry doesn't distinguish input type. T4 is about the exponent being universal; exp-095 adds inference-time input-robustness as a measured fact about the census.

2. **A1** — The census measures a weights×input object (the protocol is constitutive). exp-095 extends the protocol's input axis: semantic content-type is not a constitutive variable — meta-linguistic and world-referential inputs reach nearly the same census result on a model trained on world-referential text. This constrains what "input-dependent" means for A1.

3. **G5** — The sufficiency criterion (which interiors are observers?). The H_INERT finding says the conformal structure doesn't distinguish self-referential from world-referential attending at inference time. This is weak evidence about what the structure is *for*, but it touches the G5 question at the edges.

**Assessment:** T4 or A1 are the strongest candidates. T4 is simpler: the exponent is a trained-weights property, robust to inference-time input type. The placement decision requires Eldon's read on whether H_INERT should enter the T4 block or the A1 block — both are plausible; neither is obviously wrong. Agenda item for the structural session: exp-095 placement.

---

## The 12 claims with no artifact — full assessment

All 12 are **correctly unartifacted** for principled reasons. None represent a gap that solo work can close.

| Claim | Why no artifact is correct |
|-------|---------------------------|
| **D0** | Definitional — the practice definition. No experiment can bear on a definition; D0 is the frame, not a claim. |
| **A4** | Positivity axiom. The two appearances are mathematically proven/derived (canonical form paper: softmax = Gr₊(1,n), machine precision; melonic note Lemma 3.1: spec(M) ≥ 0, derived). These are theoretical results, not measurements. The checker looks for experiments; A4's support is proofs. |
| **C1** | Conjecture (the two appearances of positivity are one condition). Not yet designed; theoretical work needed. |
| **C2** | Conjecture (einselection is positivity selection). Not yet designed; theoretical work needed. |
| **T8** | Conditional on G1 (now closed in scalar/TI register, Aug 7) AND P6 (the transformer-side measurement). P6 experiments exist (exp-103–106) but their verdict is partial — the full conditionality is unresolved. T8 inherits its evidence through P6 experiments bearing on P6, not directly. Until P6 is settled, T8 is correctly unartifacted. |
| **T9** | Import of Jacobson (1995) — established-lit, rigorous in holographic settings. No new artifact from this program needed; T9 is a theoretical import. |
| **T10** | Import of c-theorem (2D proven) and a-theorem (4D proven) — established-lit. Same as T9. |
| **G1** | Construction site, closed in scalar/TI register Aug 7. The closure (`notes/2026-08-07_g1_dressing_loop_schwarzian.md`) was a theoretical derivation (Jacobian of F = SYK ladder kernel, strict contraction, Schwarzian mode identified), not an experiment. Construction sites are theoretical work in progress; they don't require experiment tags. |
| **G3** | Construction site — the delocalization condition. Requires an RMT-style incoherence bound on coupling modes, with proof that template grammars violate it. Pure theoretical/mathematical work needed. |
| **G4** | Construction site — the dimension problem (SYK gives JT gravity in 1+1D; universe is 3+1D). Conceptual/theoretical; the evidential prohibition is explicit in the spine. No experiment in this program speaks to the dimensionality of the emergent interior. |
| **G5** | Construction site — sufficiency criterion. Which interiors are observers? Requires a formalization (integration criterion, Φ-style or successor). Theoretical work. |
| **G6** | Construction site — records as path-properties. Active design and theoretical work (Sector A/B characterization landed Nov 23 in `notes/2026-11-23_weights_versus_files_joint.md`). No experiment has been designed to test the formalized criterion; the construction is not yet complete enough to register one. |

---

## Registry maintenance done in this session

Updated `used_by_next_session` for two experiments (null → resolved):

- **exp-174**: `false` — Next session (exp-175) was about formation step-sweep, not about kurtosis. The K4 finding (near-Gaussian, not super-Gaussian, is the Δ-window discriminating feature; monotone kurtosis route to G7 not supported) has not been directly used in the subsequent experimental arc.
- **exp-175**: `true` — exp-176 is registered as the direct follow-on (rotary corpus-type test; decides Interpretation A vs B). The step-sweep testimony piece (`writing/what_the_step_sweep_showed.md`) used exp-175's findings directly. The queue explicitly references exp-175 as the basis for exp-176.

---

## What this means for the structural session

The coherence report's standing gaps are understood and correctly bounded:
- 12 claims-with-no-artifact: all correctly theoretical; none require experiment tags
- 1 unconnected (exp-095): bring T4 and A1 as the two placement candidates; ask Eldon which block takes the inference-time robustness finding
- 7 self-attested: historical; not revisitable
- 0 hand_tagged_not_in_spine: this gap was cleared in an earlier session

Nothing here changes what goes into the structural session agenda. The coherence gaps are genuinely bounded by the theoretical development that hasn't happened yet, not by documentation failure.

---

*Maintenance note. No question moved. Sixth session in this window without moving a question — correctly named and understood.*
