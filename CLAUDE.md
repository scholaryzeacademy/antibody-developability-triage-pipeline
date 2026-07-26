# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Status

**Pre-implementation / planning stage.** The repository currently contains only `docs/BUILD_PLAN.md` — no source code, environment files, tests, or CI exist yet. `docs/BUILD_PLAN.md` is the authoritative spec for this project: read it in full before starting any implementation work, and keep it updated as work progresses (§8 timeline, §9 validation results) rather than letting it drift out of sync with reality.

## What This Project Is

An open-source pipeline that takes antibody heavy/light chain sequences, predicts 3D structure, runs a multi-tool developability panel, scores applicability-domain/novelty against known therapeutic antibodies, and benchmarks predictions against public labeled datasets (Ginkgo GDPa1 primary, Jain et al. 2017 secondary). It is a portfolio/credibility deliverable, not a commercial product — the differentiator is honest, reproducible benchmarking (including reporting weak/null correlations), not state-of-the-art accuracy. Do not optimize for impressive-looking numbers over correctness/honesty when implementing Stage 5 validation logic.

## Planned Architecture (6 sequential stages, per `docs/BUILD_PLAN.md` §3, §6)

Each stage is meant to be an independently testable module that reads/writes a shared Parquet/CSV intermediate format keyed by antibody ID — not a monolithic script. When implementing, preserve this decoupling so stages can be run, tested, and owned independently.

1. **Stage 1 — QC & CDR Numbering** (`src/stage1_qc_numbering/`): ANARCI (IMGT scheme) numbers sequences and flags malformed input before anything downstream runs.
2. **Stage 2 — Structure Prediction** (`src/stage2_structure/`): ImmuneBuilder/ABodyBuilder2 predicts structure + per-region confidence. Batch this stage (load the model once, predict in a loop) — reloading per-antibody is much slower.
3. **Stage 3 — Developability Panel** (`src/stage3_developability/`), three independent sub-modules:
   - `tap_style_panel.py` — **custom reimplementation** (not a wrapper) of the 5 TAP descriptors from Raybould et al. 2019, built on FreeSASA. This must stay a from-paper reimplementation, not a redistribution of OPIG's SAbBox code, for licensing reasons (§11).
   - `aggrescan3d_wrapper.py` — calls the Aggrescan3D standalone tool via subprocess. Aggrescan3D targets Python 2.7 and must be isolated in its own Conda env/subprocess call rather than imported into the main Python 3 codebase.
   - `solubility_score.py` — reimplementation of the CamSol intrinsic-solubility formula (Sormanni et al. 2015); the CamSol web server may only be used for small-scale manual spot-checks, never as a pipeline dependency.
4. **Stage 4 — Applicability-Domain Scoring** (`src/stage4_applicability_domain/`): ESM-2 embeddings, distance/density metric vs. the Thera-SAbDab reference cloud. This is the project's key differentiator — its output must be validated (§9.4) by checking that high-novelty antibodies actually show larger prediction-error gaps, not just computed and assumed useful.
5. **Stage 5 — Benchmarking & Validation** (`src/stage5_benchmark/`): Spearman correlations vs. GDPa1/Jain ground truth, reported honestly even when weak/negative; scaffold/germline-cluster-aware split (not pure random) per §9.3.
6. **Stage 6 — Report Generation** (`src/stage6_reporting/`): Jinja2 HTML per-antibody report cards + aggregate dashboard.

## Planned Tech Stack (§5)

- Python 3.10+, Conda-managed (`environment.yml`) because Aggrescan3D and FreeSASA's C library have platform-specific/non-pip dependencies.
- Key libraries: `ImmuneBuilder` (structure), `ANARCI` (numbering), `freesasa` (SASA), `fair-esm`/`transformers` (ESM-2 embeddings), `pandas`/`pyarrow` (data), `py3Dmol` (structure viz in HTML reports).
- GitHub Actions CI should run a small smoke-test subset (5–10 antibodies), never the full 246/137-antibody datasets, for compute-cost reasons.

## Planned Repository Layout (§7)

```
src/stage1_qc_numbering/ .. stage6_reporting/   # one package per pipeline stage
notebooks/01_end_to_end_demo.ipynb, 02_benchmark_results.ipynb
data/raw/        # gitignored — download scripts only, never committed data
data/reference/  # Thera-SAbDab export, etc.
tests/           # one test file per stage + fixtures/ with known-good reference antibodies (trastuzumab, adalimumab, ...)
reports/example_output/
METHODS.md       # per-algorithm methodology detail, for independent verification
LICENSES.md      # third-party license review — required before any public data/results ship (§11)
```

## Non-Negotiable Constraints (from §1.2, §9, §11)

- No new biophysical assay data — all ground truth comes from public datasets (GDPa1, Jain 2017).
- Do not chase leaderboard/SOTA accuracy; do not treat a suspiciously perfect correlation as a win — investigate it as a likely bug (§9.2).
- Always report a scaffold/germline-cluster breakdown alongside any pooled correlation number, not the pooled number alone (§9.3).
- Before adding or changing any third-party tool/dataset dependency, check its license and update `LICENSES.md` — this is a hard requirement before publishing, not optional cleanup (§11).
