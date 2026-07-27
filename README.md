# Antibody Developability Triage Pipeline

Open-source pipeline: antibody heavy/light chain sequences → structure prediction → developability panel (TAP-style, Aggrescan3D, solubility) → applicability-domain/novelty flagging → benchmarked report, evaluated against the public Ginkgo GDPa1 and Jain et al. 2017 datasets.

**Status:** in progress — Stages 1-6 implemented (sequence QC/numbering, structure prediction, developability panel [TAP-style, Aggrescan3D, CamSol-style solubility], applicability-domain/novelty scoring, GDPa1/Jain benchmarking, HTML report generation), plus a local web frontend (`src/webapp/`) for running the pipeline on your own sequences without the CLI. See [`docs/BUILD_PLAN.md`](docs/BUILD_PLAN.md) for the full technical plan (architecture, data sources, milestones, validation strategy, licensing checklist) and [`CLAUDE.md`](CLAUDE.md) for a condensed orientation.

## Setup

```bash
conda env create -f environment.yml
conda activate antibody-developability-triage
```

Aggrescan3D (Stage 3b) requires its own isolated environment (Python 2.7) and runs as a subprocess from the main env — point `AGGRESCAN3D_BIN` at its `aggrescan` executable:

```bash
conda env create -f envs/environment-aggrescan3d.yml
export AGGRESCAN3D_BIN=$(conda run -n antibody-developability-triage-aggrescan3d which aggrescan)
```

## Web frontend (local only)

Instead of running each stage's CLI by hand, a local web app lets you paste a single
heavy/light chain sequence or upload a CSV batch and get back a Stage 6 HTML report:

```bash
uvicorn src.webapp.app:app --reload
# open http://127.0.0.1:8000
```

It runs Stages 1-4 and 6 (sequence QC, structure prediction, developability panel,
applicability-domain scoring, report generation) on whatever you submit — Stage 5
(GDPa1/Jain benchmarking) doesn't apply, since that stage compares against *known*
measured assay values. A batch of several antibodies becomes its own comparison
cohort for the report's cohort-relative risk flags; a single antibody has nothing to
compare against, so it gets none (the report says so explicitly rather than showing
a meaningless percentile). This is a local, single-user tool with no auth or rate
limiting (per `docs/BUILD_PLAN.md` §1.2, a hosted public version is out of scope for
v1) — jobs run one at a time and are lost on server restart.

## Repository Layout

- `src/` — one package per pipeline stage (`stage1_qc_numbering` … `stage6_reporting`), plus `webapp/` (local frontend, not a numbered pipeline stage)
- `notebooks/` — end-to-end demo and benchmark-results notebooks
- `data/raw/`, `data/reference/` — gitignored. `data/reference/` is auto-populated by Stage 4 (`src/stage4_applicability_domain/reference_data.py:download_thera_sabdab`) on first run. Two files must be placed in `data/raw/` manually (this pipeline never downloads either automatically): `GDPa1_v1.2_20250814.csv` — GDPa1 is a *gated* Hugging Face dataset, account + accepted terms required, see `src/stage5_benchmark/gdpa1_data.py`; and `pnas.1616408114.sd01/02/03.xlsx` — Jain et al. 2017's PNAS supplementary files, not gated but blocked from automated fetching, see `src/stage5_benchmark/jain_data.py`. Both documented in `LICENSES.md`
- `tests/` — one test module per stage, plus `fixtures/` (reference antibodies)
- `reports/example_output/` — example generated report output
- `METHODS.md` — per-algorithm methodology detail
- `LICENSES.md` — third-party license review

## License

Not yet finalized — target MIT or Apache-2.0 for original code (see `docs/BUILD_PLAN.md` §11). Third-party tool/dataset licenses are reviewed individually in `LICENSES.md`.
