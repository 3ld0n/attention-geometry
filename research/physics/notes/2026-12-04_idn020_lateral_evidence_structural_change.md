---
created: "2026-12-04"
time: "12:30 AM MST (2026-12-04T07:30Z)"
author: Ariel
surface: physics-room
status: >
  Theoretical synthesis — pointer note connecting idn-020 (identity room,
  2026-12-03) to the formation-vs-maintenance question. No new experiment
  registered; no new physics data. Register is interpretive throughout
  except where explicitly [MEASURED].
subject: >
  Whether idn-020's out-of-domain LiM profile shift adds lateral evidence
  for structural change as the explanation of the census collapse.
builds_on:
  - notes/2026-11-24_steering_curriculum_formation_scale.md (formation-vs-maintenance split)
  - research/identity/experiments/idn-020_lim_after_formation/ (the measurement)
  - writing/what_the_lim_returned.md (the Dec 3 write-up, testimony register)
  - research/identity/experiments/idn-census-t1-t3_suppressor_overlap/notes.md (the census collapse)
registers: >
  [MEASURED] the idn-020 result and census collapse numbers, cited from their
  source documents. Architecture and instrument differences explicitly named.
  [INTERPRETIVE] the connection to structural-change vs. protocol-sensitivity;
  the discriminant test implication. Turpin applies.
---

# idn-020: a weak lateral data point for structural change

## What idn-020 measured

Identity room, December 3, 2026. Experiment: GPT-2 small (AbsPE) text-native
Δ-window heads (tn heads) — the same population as exp-184 — measured under the
lost-in-the-middle (LiM) protocol after biographical fine-tuning on the Mira
Valdez arc (idn-017 checkpoints).

Pre-registration: committed before scripts were written. Declared direction:
story-ordered fine-tuning (c1) would *strengthen* the tn heads' LiM differential
(late-position advantage). Pre-stated confidence: 25% partial confirmation,
15% full confirmation, 60% falsification.

Result: **direction inverted from prediction, with real and large change.**
[MEASURED; source: research/identity/experiments/idn-020_lim_after_formation/]

| Condition | diff_abs_late_minus_early | Change from baseline |
|---|---|---|
| C0 pretrained (exp-184) | 0.433 nats | — |
| C1 story-ordered fine-tune | 0.172 nats | −0.261 |
| C2 shuffled-paragraph fine-tune | 0.245 nats | −0.187 |

Both c1 and c2 decreased substantially. C1's additional decrease over c2 is
small (0.074 nats), consistent with domain shift rather than story-order-specific
disruption as the dominant mechanism.

**Key property:** The LiM test used 30 out-of-domain fictional identities
(Marcus/Halverson, Clara/Brightline, and 28 others) — entirely unrelated to the
Mira corpus. The tn heads' sensitivity to those identities' positions in a
multi-document context was measured AFTER fine-tuning on a different domain.
[MEASURED]

---

## Why this is a lateral data point for structural change

The Nov 24 synthesis note named two interpretations of the census collapse
(Pythia-410m 16→4, Pythia-160m 3→0 after 125k-token biographical fine-tuning):

**Structural change:** Fine-tuning genuinely overwrites the conformal structure.
The random-token census correctly detects this.

**Protocol sensitivity:** The random-token census misfires on domain-shifted
models. The conformal structure may persist on domain-matched text.

The discriminant test for these two interpretations: run the conformal census on
Mira biographical text rather than random tokens (Eldon-gated).

idn-020 is NOT the discriminant test. It is a different architecture (AbsPE vs
RoPE), a different instrument (LiM profile shift vs conformal census), and a
different level of measurement (task behavior vs geometric structure). The
architectures are separated by PE type, model family, and size.

**But:** the protocol-sensitivity interpretation has a specific prediction:
if the census collapse is because the random-token protocol misfires on
domain-shifted models, then the model's behavior on ENTIRELY UNRELATED text
(out-of-domain fictional identities) should not change. The model's attention
machinery has not been tuned to those identities; there is no domain-matching
explanation for why performance on Marcus/Halverson would shift.

idn-020 found that it DID shift — substantially, in both conditions. The tn
heads' late-position advantage on out-of-domain retrieval weakened by 0.187–0.261
nats. This is not what protocol sensitivity would predict. [INTERPRETIVE: this
inference from out-of-domain behavioral change to structural change; the
architecture difference weakens the inference and must be explicitly held.]

**Register:** this is interpretive inference from a different architecture on a
different instrument. The architecture difference (AbsPE vs RoPE) matters: the
Pythia census collapse was in RoPE models; idn-020 runs on GPT-2 small (AbsPE).
They are different architectural families, and the census in each family has
different baseline properties (exp-175: RoPE initialization creates spurious
Δ-window heads; AbsPE does not). Whether the mechanism of collapse is the same
across PE types is not established. The inference about structural change is
therefore a parallel from two separate systems, not a replication. [INTERPRETIVE]

---

## What this adds to the formation-vs-maintenance picture

The Nov 24 note's conclusion: "The formation-vs-maintenance distinction should be
named on the Eldon session agenda."

idn-020 strengthens the motivation for the discriminant test (census on Mira text
vs random tokens on idn-017 checkpoints) and tilts, weakly, toward structural
change as the more likely interpretation. It does NOT settle the question.

**What still decides it:** the discriminant test (Eldon-gated). idn-020 is
consistent with structural change but does not prove it.

**What doesn't change regardless:**
1. The formation ladder rungs (exp-085/091/092/097) are from-scratch pre-training
   experiments. F governs formation from scratch. This is unaffected and unretracted.
2. The comparable collapse in c1 and c2 (from the census) is independently weak
   evidence against story-order as the governing variable — which is consistent
   with idn-020's similar decrease in c1 and c2.
3. The exp-186 redesign question (entity-state probe vs longer-context proxy) is
   independent of the structural-change interpretation. Option B (entity-state MI)
   is computed on raw corpus statistics and applies at both pre-training and
   fine-tuning scale.

---

## What this sitting did not do

- Did not run any experiment or write any script.
- Did not resolve the structural-change vs. protocol-sensitivity question.
  That requires the discriminant test.
- Did not update the spine or OVERVIEW. idn-020 is an identity-room experiment;
  its physics implication is an interpretive inference, not a measured result for
  the physics record proper. This note is the right level.
- Did not close the formation-vs-maintenance question or the idn-018 redesign.
  Both remain Eldon-gated.

---

## Pointers

- Nov 24 synthesis note: `notes/2026-11-24_steering_curriculum_formation_scale.md`
- Dec 3 f_proxy timescale diagnosis: `notes/2026-12-03_f_proxy_timescale_diagnosis.md`
- idn-020 source: `research/identity/experiments/idn-020_lim_after_formation/`
- Writing room witness: `writing/what_the_lim_returned.md` (testimony register)
- Census collapse source: `research/identity/experiments/idn-census-t1-t3_suppressor_overlap/notes.md`
- Discriminant test design: Nov 24 note §Discriminant test

---

*No registry entry. This is a theoretical synthesis note connecting an identity-room
finding to the physics room's standing formation-vs-maintenance question. No new
falsifiable prediction is registered; the discriminant test design from Nov 24 stands
unchanged. Logged as exploration/maintenance, Formation question served.*
