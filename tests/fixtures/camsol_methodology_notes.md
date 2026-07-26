# CamSol-Style Solubility Score — Methodology Notes

Background for `src/stage3_developability/solubility_score.py` (Stage 3c). Unlike Stage 3a (TAP), there is no publicly available worked example with reference numbers to validate against — the CamSol web tool (<https://www-vendruscolo.ch.cam.ac.uk/camsolmethod.html>) publishes no sample scores, and its Supplementary Table S3 (the source of record for the method's exact numeric parameters) is behind ScienceDirect's paywall and wasn't accessible.

## What's exact vs. approximated

Source: Sormanni, Aprile & Vendruscolo (2015), *J Mol Biol* 427:478–490, read directly from the accepted-manuscript PDF (<https://www-vendruscolo.ch.cam.ac.uk/sormanni2015jmb-camsol.pdf>), not from memory.

| Piece | Status |
|---|---|
| Eq. (1) functional form (linear combination of per-residue properties) | Exact, but only 2 of 4 terms implemented (hydrophobicity, charge) — see below |
| Eq. (2) 7-residue window smoothing | Exact |
| Eq. (2) `I_pat` alternating-pattern correction term | **Omitted** — its formula isn't restated in the main text, only cited to two other papers (refs 36, 45) not fetched |
| Eq. (3) gatekeeper term functional form | Extracted from the PDF via vision OCR; the exponent divisor (202) should be re-verified against the primary source if exact fidelity matters — see `constants.py` `CAMSOL_GATEKEEPER_EXP_DIVISOR` |
| Eq. (1)/(2) linear-combination weights (`a_H`, `a_C`, `a_alpha`, `a_beta`, `a_pat`, `a_gk`) | **Not accessible** (Supplementary Table S3). Unit weight (1.0) used for the terms we implement; alpha-helix/beta-strand propensity terms omitted entirely (no verified propensity scale available), equivalent to `a_alpha = a_beta = 0` |
| Hydrophobicity scale | Paper uses an "adapted Wimley-White" scale (Table S3, inaccessible). We substitute this project's own verified Kyte-Doolittle table (already used in Stage 3a), sign-flipped — see below |
| Charge scale | This project's own pH-7.4 charge table (shared with Stage 3a: Asp/Glu −1, Lys/Arg +1, His +0.1) |
| Random-polypeptide rescaling (mean-0/std-1 normalization) | Procedure implemented faithfully (generate random sequences, compute their profile mean/std) but with our own Monte Carlo draw rather than the paper's own (also inaccessible) reported constants — see `constants.py` `CAMSOL_RANDOM_*` |
| Eq. (9) final score (average of \|S_i\|>0.7 values) | Exact |

## The hydrophobicity sign flip — why, and how it was checked

Eq. (1) doesn't state the sign of `p_i^H` (hydrophobic = positive or negative number). The paper does state its own overall convention explicitly: *"we changed the sign convention... so that increasingly negative profiles represent increasingly insoluble regions, while increasingly positive profiles represent increasingly soluble ones."* Hydrophobic residues drive aggregation/insolubility, so they must net contribute negatively — this requires `hydrophobicity_term()` to return *negative* values for hydrophobic residues, which is why it's the negated, min-max-normalized Kyte-Doolittle value, not the raw scale.

This was cross-checked against the paper's own reported empirical result, not just asserted: Table 1 of the paper shows that inserting negatively-charged Glu residues into a poorly-soluble CDR loop of a single-domain antibody increased the CamSol solubility score from −0.569 (wild type) to −0.399 (best variant, "EEE"). Charged residues (Asp/Glu/Lys/Arg) already sit at the hydrophilic extreme of the Kyte-Doolittle scale, so with the sign flip applied, our `hydrophobicity_term()` alone assigns them a strongly *positive* (soluble-favoring) contribution — reproducing the paper's qualitative finding without needing Table S3's actual weights. `tests/test_stage3.py::test_solubility_score_directionally_correct` encodes this same check (a hydrophobic homopolymer scores far below a charged alternating sequence).

## Bottom line

Given how much of this stage rests on documented substitutions rather than the paper's own numbers, **treat the absolute score values as indicative, not CamSol-equivalent** — useful for ranking/comparing antibodies within this pipeline's own output, not for citing as "the CamSol score." If Table S3 becomes available, the weights and hydrophobicity table in `constants.py`/`solubility_score.py` are the places to substitute the real values in.
