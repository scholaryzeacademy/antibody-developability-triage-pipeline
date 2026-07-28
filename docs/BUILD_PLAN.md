# BUILD_PLAN.md
## Open-Source Antibody Developability Triage Pipeline
### Structure Prediction → Developability Panel → Applicability-Domain Flagging

---

> **Project type:** Flagship open-source portfolio piece (Protein & Antibody Engineering vertical)
> **Status:** Planning
> **License target:** MIT/Apache-2.0 for original code; third-party tool licenses reviewed individually (see §11)

---

## 0. One-Paragraph Summary

We build and publish an open-source pipeline that takes antibody heavy/light chain sequences as input, predicts their 3D structure, runs a multi-tool developability panel (TAP-style structural descriptors, Aggrescan3D aggregation propensity, a solubility score), computes an explicit applicability-domain/novelty score against a reference set of known therapeutic antibodies, and outputs a per-antibody risk report plus an aggregate benchmark run against a public labeled dataset (Ginkgo GDPa1 primary, Jain et al. 2017 secondary). The deliverable is a well-documented GitHub repo, a technical write-up, and a reproducible benchmark result — not a wrapped commercial product.

---

## 1. Goals & Non-Goals

### 1.1 Goals
- Demonstrate the full computational developability stack end-to-end, using **real, verifiable, currently-accessible tools and datasets** (every tool/dataset below was checked for public availability as of this plan's research date).
- Produce a result that is **honest about model performance**, including where predictions fail to correlate with ground truth — this is the credibility differentiator identified in the market-analysis document this project supports.
- Ship something a prospective client can actually run against their own candidate list in under an hour.
- Build in **applicability-domain flagging as a first-class output**, not an afterthought — this is the single most-cited gap in current developability tooling and the project's main technical differentiator.

### 1.2 Non-Goals (be explicit to avoid scope creep)
- We are **not** re-deriving new biophysical assay data — we rely entirely on public datasets for ground truth.
- We are **not** attempting to beat state-of-the-art prediction accuracy — PROPERMAB (Regeneron, proprietary data) and the top GDPa1 competition entries have resources we don't. Our differentiation is transparency, reproducibility, and honest uncertainty reporting, not leaderboard performance.
- We are **not** building a web SaaS product in v1 — output is a CLI + notebook + static HTML report. A hosted service is a possible v2.

---

## 2. Definition of Done

The project is complete when all of the following are true:
1. Pipeline runs end-to-end on the full GDPa1 public training set (246 antibodies) without manual intervention, from raw FASTA to final report.
2. Results include a documented Spearman correlation (and confidence interval) between each predicted developability descriptor and the corresponding measured assay value in GDPa1, reported honestly including any near-zero or negative correlations.
3. Applicability-domain score is computed for every antibody and is shown to correlate with prediction error (i.e., we demonstrate the flagging mechanism actually works, not just that it exists).
4. A held-out temporal or scaffold-based split is used for at least one validation exercise (not pure random split) — see §9.
5. Public GitHub repo with README, methods document, `environment.yml`/`requirements.txt`, example notebook, and CI that runs a smoke test on every push.
6. A ~1,500–2,500 word technical write-up (separate deliverable) summarizing methodology and honest findings, suitable for publishing as a blog post / LinkedIn article per the go-to-market plan.
7. License review completed and documented for every third-party dependency (see §11).

---

## 3. Architecture Overview

```
                         ┌─────────────────────────┐
                         │  Input: FASTA / CSV      │
                         │  (VH + VL sequences)      │
                         └────────────┬─────────────┘
                                      │
                         ┌────────────▼─────────────┐
                         │ STAGE 1: Sequence QC &    │
                         │ CDR Numbering (ANARCI)    │
                         └────────────┬─────────────┘
                                      │
                         ┌────────────▼─────────────┐
                         │ STAGE 2: Structure         │
                         │ Prediction (ABodyBuilder2  │
                         │ via ImmuneBuilder)         │
                         └────────────┬─────────────┘
                                      │
                    ┌─────────────────┼─────────────────┐
                    │                 │                 │
          ┌─────────▼───────┐ ┌───────▼────────┐ ┌──────▼────────┐
          │ STAGE 3a:        │ │ STAGE 3b:       │ │ STAGE 3c:      │
          │ TAP-style panel  │ │ Aggrescan3D     │ │ Solubility     │
          │ (custom, via     │ │ (aggregation    │ │ score (custom  │
          │ FreeSASA)        │ │ propensity)     │ │ CamSol-style)  │
          └─────────┬───────┘ └───────┬────────┘ └──────┬────────┘
                    │                 │                 │
                    └─────────────────┼─────────────────┘
                                      │
                         ┌────────────▼─────────────┐
                         │ STAGE 4: Applicability     │
                         │ Domain Scoring (ESM-2      │
                         │ embedding distance to      │
                         │ Thera-SAbDab reference)     │
                         └────────────┬─────────────┘
                                      │
                         ┌────────────▼─────────────┐
                         │ STAGE 5: Benchmark &       │
                         │ Validation (vs. GDPa1/     │
                         │ Jain labels, scaffold split)│
                         └────────────┬─────────────┘
                                      │
                         ┌────────────▼─────────────┐
                         │ STAGE 6: Report Generation │
                         │ (per-antibody card +       │
                         │ aggregate dashboard)        │
                         └────────────────────────────┘
```

Each stage is a separate, independently testable Python module communicating via a shared intermediate data format (Parquet/CSV keyed by antibody ID) — not a monolithic script. This matters both for engineering quality and because it lets different team members own different stages in parallel (see §12).

---

## 4. Data Sources (Verified)

| Dataset | Role | Access | Notes |
|---|---|---|---|
| **Ginkgo GDPa1** | Primary training/validation set | `huggingface.co/datasets/ginkgo-datapoints/GDPa1` — loadable directly via the `datasets` Python library | 246 clinical-stage antibodies, 9 developability properties measured on one harmonized industrial platform, includes heavy/light chain sequences [Arsiwala et al., 2025]. This is the modern, larger, higher-quality successor to Jain 2017 and should be the primary benchmark. |
| **Jain et al. 2017** | Secondary/cross-validation set | Supplementary materials of the PNAS paper (DOI: 10.1073/pnas.1616408114); also referenced as reformatted into benchmark-ready format by Chungyoun et al. 2023 — locate and cite this reformatted version if available, otherwise extract manually from PNAS SI tables | 137 antibodies, 12 assays. Using both GDPa1 and Jain 2017 lets us test **cross-dataset generalization** — training/validating descriptor correlations on one and checking consistency on the other, which is itself a mini demonstration of the generalization-gap theme this whole project is about. |
| **Thera-SAbDab** | Applicability-domain reference set | `opig.stats.ox.ac.uk/webapps/newsabdab/therasabdab/` — downloadable sequence/metadata export | All clinical-stage/approved antibody sequences; used as the "known good" reference cloud for novelty/distance scoring in Stage 4. |
| **SAbDab** | Structure reference / QA | `opig.stats.ox.ac.uk/webapps/newsabdab/sabdab/` | Optional — for spot-checking predicted structures against solved crystal structures where overlap exists. |

**Action item before build starts:** confirm the exact license terms on the GDPa1 Hugging Face dataset card and the Thera-SAbDab terms of use, and document both in `LICENSES.md` — do not assume permissive redistribution without checking, since the published output (correlations, derived scores) will be shared publicly.

---

## 5. Tech Stack

| Layer | Choice | Rationale |
|---|---|---|
| Language | Python 3.10+ | Universal choice across every tool in this stack |
| Environment management | Conda (`environment.yml`) + optional Docker image | Aggrescan3D and some structure-prediction dependencies have platform-specific quirks; Conda handles this more reliably than pure pip for the non-Python-package dependencies (e.g., FreeSASA's C library) |
| Structure prediction | `ImmuneBuilder` (ABodyBuilder2) — `pip install ImmuneBuilder` | Confirmed pip-installable, open-source (github.com/oxpig/ImmuneBuilder), purpose-built for antibodies, ~100x faster than AlphaFold-Multimer with comparable/better CDR-H3 accuracy per the original benchmark [Abanades et al., 2023] |
| CDR/framework numbering | `ANARCI` — pip-installable (github.com/oxpig/ANARCI) | Required both as a preprocessing step and internally by ImmuneBuilder |
| Surface area / patch calculations | `freesasa` — `pip install freesasa` | Confirmed actively maintained, open source, used internally by the original Aggrescan3D web server itself — the same tool the field's own reference implementations use [Mitternacht, 2016] |
| Aggregation propensity | `Aggrescan3D` standalone — MIT-licensed, from `bitbucket.org/lcbio/aggrescan3d` | Confirmed MIT license, free for academic and non-profit use (re-verify commercial-use terms explicitly — see §11); note the standalone package has historically targeted Python 2.7, so isolate it in its own Conda environment/subprocess call rather than importing directly into the main Python 3 codebase |
| Sequence embeddings (for applicability domain) | `fair-esm` (ESM-2) via Hugging Face `transformers` or Meta's original repo | Standard, well-supported, no antibody-specific license restrictions |
| Data handling | `pandas`, `pyarrow` | Standard |
| Structure/visualization | `PyMOL` (open-source build) or `py3Dmol` for report generation | py3Dmol is lighter-weight and embeds directly in HTML reports/notebooks |
| Reporting | Jinja2-templated static HTML + a summary Jupyter notebook | Keeps output shareable without requiring a hosted app for v1 |
| CI | GitHub Actions | Free for public repos; run a small smoke-test subset (5–10 antibodies) on every push, not the full 246-antibody set (compute cost) |
| Compute | Structure prediction is GPU-friendly but CPU-runnable for ImmuneBuilder at this scale (246–383 antibodies total across both datasets) | No large GPU cluster required for v1 — a single mid-range GPU or even CPU-only run is feasible within a reasonable timeframe; DevOps/cloud team member should benchmark actual per-antibody runtime early (§8, Phase 1) to confirm before committing to a timeline |

---

## 6. Pipeline Stage Detail

### Stage 1 — Sequence QC & CDR Numbering
- **Input:** raw VH/VL sequence pairs (FASTA or CSV)
- **Process:** run ANARCI to number every sequence (IMGT scheme, matching TAP's own convention), flag malformed sequences (missing conserved cysteines, out-of-range lengths, non-standard residues) before they proceed further
- **Output:** numbered sequence table with QC pass/fail flag per antibody
- **Owner:** Bioinformatics

### Stage 2 — Structure Prediction
- **Input:** QC-passed sequences
- **Process:** run ABodyBuilder2 (via ImmuneBuilder) per antibody; capture the model's own per-residue confidence output (ImmuneBuilder reports predicted accuracy per region)
- **Output:** PDB structure file + per-region confidence score per antibody
- **Owner:** Bioinformatics / AI engineer (whoever owns the GPU/compute environment)
- **Note:** batch this stage — loading the model once and predicting many structures in a loop is dramatically faster than reloading per antibody (documented in the ImmuneBuilder README itself)

### Stage 3a — TAP-Style Structural Descriptor Panel (Custom Reimplementation)
Since TAP itself is distributed as a web tool (and the bundled SAbBox package that includes it requires an academic or commercial license), we **reimplement the five published TAP descriptors directly from the methodology described in Raybould et al. 2019**, using our own ABodyBuilder2 structures and FreeSASA:
1. CDR length (trivial — from ANARCI numbering)
2. Patches of Surface Hydrophobicity (PSH)
3. Patches of Positive Charge (PPC)
4. Patches of Negative Charge (PNC)
5. Structural Fv Charge Symmetry Parameter (SFvCSP)

This is more engineering work than calling an API, but it's the technically stronger and more defensible choice for a published portfolio piece: it demonstrates genuine methodological understanding rather than wrapping someone else's web form, and it avoids scraping/rate-limit/ToS problems with a production pipeline depending on a third-party web server.

- **Validation step:** before trusting our reimplementation, run it against a handful of well-characterized reference antibodies with published TAP outputs (the TAP web server provides sample output) and confirm our numbers are directionally consistent.
- **Owner:** Bioinformatics + Biostatistics (for the patch-detection thresholding logic)

### Stage 3b — Aggregation Propensity (Aggrescan3D)
- Run Aggrescan3D standalone directly on each predicted structure
- Capture per-residue aggregation scores and the aggregate protein-level score
- **Owner:** Bioinformatics / DevOps (given the Python 2.7 environment isolation needed — see §5)

### Stage 3c — Solubility Score
Two implementation options, decide during Phase 1 (§8):
- **Option A (preferred):** reimplement the published CamSol *intrinsic* solubility scoring formula (a per-residue hydrophobicity/charge/pattern-based calculation described in Sormanni et al. 2015) directly, avoiding dependency on the CamSol web server entirely
- **Option B (fallback/cross-check only):** manually submit a small validation subset to the CamSol web server to sanity-check Option A's reimplementation, but do **not** architect the production pipeline around scraping a third-party web form
- **Owner:** AI engineer / Bioinformatics

### Stage 3d–3j — Extended Developability & Biology Panel
Added after the initial 3a-3c panel, each an independently testable sub-module under
`src/stage3_developability/`, all optional inputs to Stage 6 (report cards degrade gracefully
when any is omitted):
- **3d — Sequence liability scan:** deamidation/isomerization/oxidation/glycosylation motifs and
  unpaired cysteines, tagged with IMGT position + CDR membership from Stage 1's numbering.
- **3e — VH-VL interface analysis:** buried surface area and interface hydrogen bonds from the
  Stage 2 structure.
- **3f — Structural quality assessment:** clash counts, Ramachandran outliers, bond-geometry
  checks on the predicted structure.
- **3g — Disulfide bond geometry validation:** canonical-bond formation, non-canonical bonds,
  unpaired cysteines.
- **3h — Germline V/J gene assignment:** ANARCI's own built-in germline assignment (human/mouse)
  — which species, and which V/J gene, each chain is nearest to.
- **3i — Humanness analysis:** (1) a germline-content score — each chain's V-gene identity to its
  nearest *human* germline specifically (forces the human comparison, unlike 3h's
  nearest-of-{human,mouse}); (2) an OASis-style score (Prihoda et al. 2022 mAbs) — the fraction of
  the antibody's 9-residue peptide windows also observed in a natural human antibody repertoire,
  built from the same locally-curated OAS subset as 3j (Observed Antibody Space, Olsen et al. 2021
  *Protein Sci.*, CC-BY 4.0) — see `src/stage3_developability/oas_repertoire.py` and the
  reduced-scale caveat documented there (a handful of donor repertoires, not OASis's full
  published corpus).
- **3j — Residue conservation analysis:** per-IMGT-position amino-acid frequency from the same OAS
  reference, flagging query residues rare in the natural human repertoire — framework rarity is
  treated as a mutation-intolerance signal, CDR rarity is reported but not risk-flagged (expected
  hypervariability, not a concern).
- **Owner:** Bioinformatics / AI engineer

### Stage 4 — Applicability-Domain / Novelty Scoring
This is the project's key differentiator, directly addressing the generalization-gap theme:
1. Compute ESM-2 embeddings for every antibody's heavy+light chain sequence (mean-pooled, concatenated — following the same approach used in recent Ginkgo/GDPa1-adjacent literature)
2. Compute the same embeddings for the full Thera-SAbDab reference set
3. For each query antibody, compute a distance/density metric (k-nearest-neighbor distance, or a Mahalanobis distance in a PCA-reduced embedding space) to the reference cloud
4. Output a **novelty score** per antibody, and — critically — **validate that this score actually correlates with prediction error** by checking whether antibodies with high novelty scores show larger gaps between our predicted descriptors and their true GDPa1-measured values (§9)
- **Owner:** AI engineer + Biostatistics (statistical validation of the metric itself)

**Extension — Clustering & Diversity Analysis** (`src/stage4_applicability_domain/clustering.py`): reuses
this same query-batch embedding matrix (already computed above, otherwise discarded) to cluster the
antibodies in one run against *each other* (ward-linkage agglomerative clustering, k chosen by
silhouette score) and flag near-duplicate pairs (smallest within-batch nearest-neighbor distance) —
a library-screening utility (which candidates are likely redundant vs. genuinely distinct), not a
developability signal, so it's surfaced as its own dashboard section rather than folded into the
per-antibody risk scorecard. Cohort-relative like Stage 6's other batch-level features; degrades
gracefully for fewer than 3 antibodies in a run.

### Stage 5 — Benchmarking & Validation
See §9 for full detail. Produces the honest, headline result of the project.

### Stage 6 — Report Generation
- Per-antibody HTML/PDF "report card": structure visualization, all descriptor scores, applicability-domain flag, plain-language risk summary
- Aggregate dashboard: benchmark correlation plots, distribution of novelty scores, summary statistics across the full dataset
- **Owner:** Software engineer (templating/dashboard) + whoever owns final QA

---

## 7. Repository Structure

```
antibody-developability-triage/
├── README.md
├── METHODS.md                     # detailed methodology write-up
├── LICENSES.md                    # third-party license review (see §11)
├── environment.yml
├── requirements.txt
├── Dockerfile                     # optional, for reproducibility
├── .github/workflows/ci.yml
├── src/
│   ├── stage1_qc_numbering/
│   ├── stage2_structure/
│   ├── stage3_developability/
│   │   ├── tap_style_panel.py
│   │   ├── aggrescan3d_wrapper.py
│   │   └── solubility_score.py
│   ├── stage4_applicability_domain/
│   ├── stage5_benchmark/
│   └── stage6_reporting/
├── notebooks/
│   ├── 01_end_to_end_demo.ipynb
│   └── 02_benchmark_results.ipynb
├── data/
│   ├── raw/                       # gitignored — download scripts only, not the data itself
│   └── reference/                 # Thera-SAbDab export, etc.
├── tests/
│   ├── test_stage1.py
│   ├── test_stage2.py
│   ├── ... (one per stage)
│   └── fixtures/                  # small known-good reference antibodies (e.g., trastuzumab, adalimumab sequences)
└── reports/
    └── example_output/
```

---

## 8. Milestones & Timeline

Assume a small team working part-time alongside other business-development activity from the go-to-market plan — this is deliberately scoped to be achievable in parallel with client outreach, not a full-time multi-month research project.

| Phase | Duration | Deliverable |
|---|---|---|
| **Phase 0 — Setup & Diligence** | Week 1 | Environment set up; license review (§11) completed and documented; GDPa1/Jain/Thera-SAbDab data downloaded and access confirmed; small reference-antibody fixture set assembled |
| **Phase 1 — Structure & QC Pipeline** | Weeks 2–3 | Stages 1–2 working end-to-end on a 10-antibody smoke-test subset; per-antibody structure prediction runtime benchmarked to project full-dataset compute cost |
| **Phase 2 — Developability Panel** | Weeks 3–5 | Stages 3a/3b/3c implemented and validated against reference outputs (TAP sample output, Aggrescan3D web server spot-check) |
| **Phase 3 — Applicability Domain** | Weeks 5–6 | Stage 4 implemented; embedding pipeline running against Thera-SAbDab reference set |
| **Phase 4 — Full-Dataset Run & Benchmarking** | Weeks 6–7 | Full pipeline run on GDPa1 (246 antibodies) and Jain 2017 (137 antibodies); Stage 5 correlation analysis complete, including the scaffold/temporal-split validation (§9) |
| **Phase 5 — Reporting & Publication** | Weeks 7–8 | Stage 6 report generation polished; README/METHODS.md finalized; technical write-up drafted; repo made public; blog post published per the go-to-market content plan |

**Total: ~8 weeks**, sized to fit inside the 90-day go-to-market plan's Days 1–60 window so the flagship portfolio piece is ready before the outreach phase begins in earnest.

---

## 9. Validation & QA Strategy

This section is what separates a credible portfolio piece from a toy demo — treat it as seriously as the pipeline itself.

1. **Reference-antibody sanity checks.** Before trusting the pipeline on the full dataset, run it on a handful of extremely well-characterized antibodies (e.g., trastuzumab, adalimumab, pembrolizumab — sequences are public) and confirm the outputs are directionally sensible and, where TAP/Aggrescan3D sample outputs exist publicly, roughly consistent with them.
2. **Correlation analysis against ground truth (the headline result).** For every descriptor we compute, report the Spearman correlation against the corresponding measured GDPa1/Jain assay value — **and report this honestly even when it's weak or near-zero.** This is the project's core credibility move: the market-analysis document this project supports is explicitly betting on rigorous, honest benchmarking as the differentiator, so a suspiciously perfect correlation should be treated as a bug to investigate, not a result to celebrate uncritically.
3. **Scaffold-aware or temporal train/test consideration.** Since this is a prediction *pipeline* rather than a trained model in the strict sense (most components are physics/rule-based, not fit to this specific data), classic train/test splitting doesn't fully apply — but we should still explicitly check whether correlation strength differs between antibody subfamilies/scaffolds in the dataset (e.g., cluster by germline family and compare per-cluster correlation) rather than reporting only a single pooled correlation number, which is exactly the kind of check the field's own recent benchmarking literature (Ginkgo AbDev Competition) shows is too often skipped.
4. **Applicability-domain validation (the key novel contribution).** Explicitly test whether the Stage 4 novelty score predicts *where the pipeline's own predictions are less trustworthy* — e.g., bin antibodies by novelty score and show whether prediction-vs-ground-truth correlation degrades in the highest-novelty bin. If it doesn't, say so plainly in the write-up; a negative result here is still a genuinely useful, honest finding.
5. **Cross-dataset consistency check.** Compare descriptor distributions and correlation patterns between GDPa1 and Jain 2017 for any overlapping antibodies or property types — meaningful divergence here is itself worth reporting, since it speaks directly to the assay-heterogeneity problem discussed in the developability-generalization document this project builds on.

---

## 10. Compute & Infrastructure Requirements

- **Local/single-machine feasible for v1.** Total dataset size (≤400 antibodies across both sources) is small enough that a single reasonably modern machine (GPU optional, helpful for structure prediction speed but not required) can complete a full run — this is not a large-scale infrastructure project.
- **Cloud/DevOps team member's actual contribution here** is less about scaling compute and more about: (a) setting up reproducible environments (Docker/Conda) so the pipeline runs identically for every team member and, eventually, for any client who wants to run it themselves, and (b) setting up the GitHub Actions CI smoke tests, and (c) if a v2 hosted-service version is pursued later, architecting that separately — explicitly out of scope for v1 per §1.2.
- **Storage:** predicted structures (PDB files) for ~400 antibodies are small (low tens of MB total) — no special storage infrastructure needed.

---

## 11. Licensing & Compliance Checklist (Complete Before Publishing)

This is a required checklist, not optional due diligence — publishing derivative results and code built on third-party tools without confirming license terms is a real risk for a services company building its credibility on rigor.

- [ ] Confirm GDPa1 Hugging Face dataset license terms (redistribution of derived correlation statistics, publication permissions)
- [ ] Confirm Jain et al. 2017 PNAS supplementary data usage terms (typically permissive for research/derivative analysis with citation, but verify)
- [ ] Confirm Thera-SAbDab / SAbDab terms of use for the reference-set embedding approach
- [ ] Confirm Aggrescan3D standalone's MIT license explicitly covers the intended use (stated MIT, free for academic/non-profit — re-verify commercial-use terms given this pipeline will ultimately support a for-profit services business, even though this specific instance is a published open-source portfolio piece)
- [ ] Confirm ImmuneBuilder/ANARCI repository license terms (check the LICENSE file in each GitHub repo directly rather than assuming)
- [ ] Document our own reimplementation of TAP's published methodology clearly as an independent reimplementation from the published paper (Raybould et al. 2019), not a redistribution of OPIG's own code, to avoid any ambiguity about SAbBox's separate commercial licensing
- [ ] Choose and apply an explicit open-source license for our own original code (MIT or Apache-2.0 recommended for maximum reuse/credibility)
- [ ] Add a clear citation section crediting every dataset and published methodology used

---

## 12. Team & Role Allocation

Mapped to the team composition described in the go-to-market plan:

| Role | Primary Responsibility on This Project |
|---|---|
| **Bioinformatics** | Stages 1, 2, 3a/3b; validation against reference antibodies; owns correctness of biological interpretation |
| **AI Engineer** | Stage 3c, Stage 4 (embeddings/novelty scoring); model selection and validation of the applicability-domain metric |
| **Biostatistics** | Stage 5 correlation analysis, scaffold-cluster validation design, honest statistical interpretation and confidence intervals — this person should have explicit sign-off authority on any claim made in the final write-up |
| **Software Engineer** | Repository architecture, Stage 6 reporting/dashboard, code quality/testing discipline |
| **DevOps/Cloud** | Environment reproducibility (Docker/Conda), CI setup, compute benchmarking in Phase 1 |
| **Genetics/Pharma domain expert** | Sanity-checks biological plausibility of outputs throughout; leads the plain-language interpretation sections of the final write-up aimed at non-computational readers (a key audience per the go-to-market plan's buyer personas) |
| **Project owner (rotate or assign)** | Owns the Definition of Done (§2) and the timeline (§8); makes the final call on any scope-cut decisions |

---

## 13. Deliverables Checklist

- [ ] Public GitHub repository, MIT/Apache-2.0 licensed, with complete README
- [ ] `METHODS.md` describing every reimplemented algorithm in enough detail for independent verification
- [ ] `LICENSES.md` per §11
- [ ] Working CI (smoke test on every push)
- [ ] Full benchmark results against GDPa1 (primary) and Jain 2017 (secondary), reported honestly including weak/null correlations
- [ ] Applicability-domain validation result (§9, item 4) — the project's key differentiated finding
- [ ] Example per-antibody HTML report
- [ ] ~1,500–2,500 word technical write-up, ready for publication as a blog post / LinkedIn article
- [ ] One-page case-study-style PDF summary, formatted the way an actual client deliverable would be formatted (per the go-to-market plan's portfolio strategy)

---

## References

1. **Raybould MIJ, et al.** Five computational developability guidelines for therapeutic antibody profiling (TAP). *PNAS.* 2019;116:4025–4030. https://doi.org/10.1073/pnas.1810576116

2. **Jain T, Sun T, Durand S, et al.** Biophysical properties of the clinical-stage antibody landscape. *PNAS.* 2017;114:944–949. https://doi.org/10.1073/pnas.1616408114

3. **Arsiwala A, et al.** GDPa1 dataset. Ginkgo Datapoints, 2025. https://huggingface.co/datasets/ginkgo-datapoints/GDPa1

4. **Abanades B, et al.** ImmuneBuilder: Deep-learning models for predicting the structures of immune proteins. *Communications Biology.* 2023;6:575. https://doi.org/10.1038/s42003-023-04927-7 — code: https://github.com/oxpig/ImmuneBuilder

5. **Dunbar J, Deane CM.** ANARCI: antigen receptor numbering and receptor classification. *Bioinformatics.* 2016;32:298–300. https://github.com/oxpig/ANARCI

6. **Kuriata A, et al.** Aggrescan3D (A3D) 2.0: prediction and engineering of protein solubility. *Nucleic Acids Research.* 2019;47:W300–W307. Standalone package: https://bitbucket.org/lcbio/aggrescan3d

7. **Mitternacht S.** FreeSASA: An open source C library for solvent accessible surface area calculations. *F1000Research.* 2016. http://freesasa.github.io/

8. **Sormanni P, Aprile FA, Vendruscolo M.** The CamSol method of rational design of protein mutants with enhanced solubility. *Journal of Molecular Biology.* 2015;427:478–490.

9. **Raybould MIJ, et al.** Thera-SAbDab: the Therapeutic Structural Antibody Database. *Nucleic Acids Research.* 2020;48:D383–D388. https://opig.stats.ox.ac.uk/webapps/newsabdab/therasabdab/

10. **Dunbar J, et al.** SAbDab: the structural antibody database. *Nucleic Acids Research.* 2014;42:D1140–D1146. https://opig.stats.ox.ac.uk/webapps/newsabdab/sabdab/

11. **Oxford Protein Informatics Group.** Antibody developability datasets — review, including notes on Jain 2017 vs. GDPa1 and Chungyoun et al. 2023 reformatting. 2025. https://www.blopig.com/blog/2025/07/antibody-developability-datasets/

12. **Ginkgo Datapoints AbDev Competition.** 2025 Ginkgo Datapoints Antibody Developability Competition outcomes. *mAbs.* 2026. https://doi.org/10.1080/19420862.2026.2634216

13. **Lin Z, et al.** Evolutionary-scale prediction of atomic-level protein structure with a language model (ESM-2/ESMFold). *Science.* 2023;379:1123–1130.

---

*This BUILD_PLAN.md is a living document — update §8 (timeline) and §9 (validation results) as the project actually progresses, and treat any deviation from the plan as worth recording rather than silently absorbing, since the honest documentation of what worked and what didn't is itself part of this project's value.*