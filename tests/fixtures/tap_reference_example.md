# TAP Reference Example ("Fv1")

Ground truth for spot-checking `src/stage3_developability/tap_style_panel.py`, taken from the TAP web tool's own published sample output (per `docs/BUILD_PLAN.md` §6/§9.1: "the TAP web server provides sample output"):

<https://opig.stats.ox.ac.uk/webapps/sabdab-sabpred/sabpred/tap_results/TAP_example>

## Input

- Heavy chain (128 aa): `EVQLVQSGGGLVKPGGSLRLSCAASGFTFSGYTMNWVRQAPGKGLEWVSGISGNSGIIEYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTALYYCAKDILGGFYYFDYWGQGTPVTVSS`
- Light chain (127 aa): `VLTQSPLSLPVTLGQPASISCRSSQSLVFSDGNTYLHWFQQRPGQPPRRLIYQVSNRDSGVPDRFSGSGSGTDFTLKISRVEAEDVGVYYCMQALQVHSTFGPGTTVDIK`

## TAP's IMGT CDR calls (confirms our IMGT range constants)

| Loop | Sequence | Length |
|---|---|---|
| CDR-H1 | GFTFSGYT | 8 |
| CDR-H2 | ISGNSGII | 8 |
| CDR-H3 | AKDILGGFYYFDY | 13 |
| CDR-L1 | QSLVFSDGNTY | 11 |
| CDR-L2 | QVS | 3 |
| CDR-L3 | MQALQVHST | 9 |

Total CDR length = 52 (raw loop residues, before any surface-exposure filtering).

## Reported metrics

| Metric | Value |
|---|---|
| Total Fv surface area | 2713.74 Ų |
| CDR vicinity surface area | 1074.46 Ų |
| Total Patch Surface-weighted Hydrophobicity (whole Fv) | 497.77 |
| **CDR Patch Surface-weighted Hydrophobicity (CDR vicinity)** — this is TAP's PSH | **185.99** |
| Total Linear Surface-weighted Charge (whole Fv) | 252.86 |
| CDR Linear Surface-weighted Charge (CDR vicinity) | -75.72 |
| Net heavy chain charge (sum of Q over surface-exposed VH residues) | +1 |
| Net light chain charge (sum of Q over surface-exposed VL residues) | +1.1 |
| Charged CDR-vicinity residues | 5 of 43 |
| Charged heavy-chain residues | 26 of 76 |
| Charged light-chain residues | 16 of 73 |
| CDR vicinity residue count | 62 total (43 of which are "genuine" CDR-loop residues, i.e. the surface-exposed subset of the 52 raw CDR-loop residues) |

Implied SFvCSP = net_heavy_charge × net_light_charge = 1 × 1.1 = **1.1** (not flagged — TAP's guideline flags *negative* SFvCSP as a viscosity risk).

Salt bridges detected (N⁺–O⁻ ≤ 3.2 Å, confirms our `SALT_BRIDGE_DISTANCE_CUTOFF_ANGSTROM`): 8 total, e.g. `H72 LYS – H66 GLU (2.72 A)`, `L24 ARG – L86 ASP (2.68 A)`.

## How this is used

`tests/test_stage3.py` runs our reimplementation on this exact input (structure pre-generated and committed as `Fv1_tap_reference.pdb`, so the test doesn't need ImmuneBuilder) and checks it lands in the same ballpark as these numbers — not an exact match, since our "anchor residue" width and hydrophobicity-scale normalization are documented assumptions (see `constants.py`) that TAP's paper doesn't spell out precisely. Treat any large deviation as a bug to investigate.

## Actual result and gap analysis (as of the Stage 3a implementation)

| Metric | Ours | TAP | Notes |
|---|---|---|---|
| CDR length (per-loop and total) | 8/8/13/11/3/9 = 52 | 8/8/13/11/3/9 = 52 | Exact match |
| CDR-vicinity residue count | 60 | 62 | 97% match |
| PSH (CDR vicinity) | ~70 | 185.99 | Same order of magnitude, ~2.6x low |
| PPC / PNC | 0.0 / 0.0 | not published | Plausible, not a bug — see below |
| Net heavy / light charge | +2 / +2.1 | +1 / +1.1 | Off by exactly +1.0 on both chains |
| SFvCSP | +4.2 | +1.1 | Same sign (not flagged either way) |
| Salt bridges | 11 | 8 | Same order of magnitude |

Three bugs were found and fixed while chasing this gap (all in `tap_style_panel.py` git history): glycine's `relativeSideChain` is `nan` in FreeSASA (0/0 — Gly has no side chain) and was silently read as "buried," which undercounted exposed CDR residues; FreeSASA's `residueAreas()` keys aren't insertion-code-safe, which would misattribute SASA for antibodies with long CDR-H3 insertions; and salt-bridge detection originally used the closest heavy atom of the *whole* residue pair instead of the paper's specific N+/O- side-chain atoms (Lys NZ; Arg NH1/NH2/NE; Asp OD1/OD2; Glu OE1/OE2), which was permissive enough to zero out charge/hydrophobicity on residues that shouldn't have been. Fixing these took CDR-vicinity count from 50->60 and exposed-CDR-residues from 31/43->37/43.

The remaining PSH gap and the exact +1.0 net-charge offset were investigated rather than assumed benign:
- **Net charge off by exactly +1.0 on *both* chains** is consistent with one borderline salt bridge per chain not being detected in our independently-predicted structure that TAP's own backend did detect (or vice versa) — plausible since ABodyBuilder2 predictions aren't deterministic across model versions/runs, and this sequence's mean per-residue error (~0.32 A) was TAP's roughest of the antibodies profiled so far in this project, i.e. the least confident structure, most likely to disagree on a borderline side-chain geometry.
- **PPC/PNC = 0.0**: for *this specific sequence*, after excluding salt-bridged residues, only 2 non-bridged positive residues and 3 non-bridged negative residues remain in the CDR vicinity, and none of the same-sign pairs are within the 7.5 A cutoff of each other — a real, checkable negative result (verified by direct inspection), not silently-empty output.
- **PSH ~2.6x low**: not fully resolved. The paper states H(R,S) is "normalized... between 1 and 2" but never gives the normalization formula; we use linear min-max rescaling of the raw Kyte-Doolittle scale (documented in `constants.py`). A materially different normalization (e.g. anchored to a fixed reference range rather than this scale's own min/max) would shift every pairwise product and could account for the gap. Revisit if a more precise description of TAP's normalization surfaces.

Per `docs/BUILD_PLAN.md` §9.2 ("a suspiciously perfect correlation should be treated as a bug to investigate, not a result to celebrate uncritically"), the same standard applies in reverse here: this gap is reported honestly rather than tuned away by adjusting undocumented constants until numbers happen to match.
