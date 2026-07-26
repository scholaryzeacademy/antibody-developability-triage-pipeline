# Third-Party License Review

Required before publishing per `docs/BUILD_PLAN.md` §11 — do not assume permissive redistribution without checking each item below.

| Dependency / Dataset | License | Confirmed for our use? | Notes |
|---|---|---|---|
| Ginkgo GDPa1 (Hugging Face) | **"cc-by-with-restrictions"** (verified: HF dataset card `license_name`) | ☐ | **Gated dataset** — requires an HF account, accepting terms (name/company/work email submitted to Ginkgo), and a token; cannot be downloaded programmatically without user consent, so this pipeline never does. The user provided `data/raw/GDPa1_v1.2_20250814.csv` locally (gitignored, never committed/redistributed via this repo) having presumably accepted those terms themselves. The exact restriction text (LICENSE.md in the HF repo) is itself gated and wasn't independently verified — read it before any publication that reproduces derived statistics, to confirm what "with restrictions" actually restricts |
| Jain et al. 2017 (PNAS SI) | TBD | ☐ | Typically permissive for research/derivative analysis with citation — verify; not yet integrated (Stage 5 currently benchmarks against GDPa1 only, per user decision) |
| Thera-SAbDab / SAbDab | Paper is CC-BY 4.0 (Raybould et al. 2019, NAR); the live database's own "about" page states no license beyond a citation requirement | ☑ (for our use) | Verified: citation required ("Raybould, M.I.J., Marks, C. et al (2019) Nucleic Acids Res. gkz827" — already in `docs/BUILD_PLAN.md` References #9). We only compute derived embeddings/distances from it, and the raw download (`data/reference/`) is gitignored, never redistributed through this repo. Cite in `METHODS.md`/any publication |
| Aggrescan3D standalone | **"free for non-commercial users"** (verified: `license=` string in the package's own `setup.py`, PyPI `Aggrescan3D` 1.0.2) | ☐ | **Correction to earlier assumption**: `docs/BUILD_PLAN.md` §5/§11 assumed this was MIT-licensed; it is not. It's fine for this open-source portfolio pipeline (BUILD_PLAN §1.2: not a commercial SaaS in v1), but before any for-profit services use, get explicit written permission from Laboratory of Computational Biology (bitbucket.org/lcbio/aggrescan3d) or use an alternative tool |
| ImmuneBuilder | TBD | ☐ | Check LICENSE file in github.com/oxpig/ImmuneBuilder directly |
| ANARCI | TBD | ☐ | Check LICENSE file in github.com/oxpig/ANARCI directly |
| TAP methodology (Raybould et al. 2019) | N/A — reimplementation | ☐ | Document as an independent reimplementation from the published paper, not a redistribution of OPIG's SAbBox code |
| fair-esm (Meta FAIR ESM-2) | MIT (verified: github.com/facebookresearch/esm LICENSE) | ☑ | Used in Stage 4 for sequence embeddings; ESM-2 model weights are also released under MIT by Meta |

Own code license: not yet chosen (MIT or Apache-2.0 recommended, per §11).
