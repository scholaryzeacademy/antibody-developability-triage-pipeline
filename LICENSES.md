# Third-Party License Review

Required before publishing per `docs/BUILD_PLAN.md` §11 — do not assume permissive redistribution without checking each item below.

| Dependency / Dataset | License | Confirmed for our use? | Notes |
|---|---|---|---|
| Ginkgo GDPa1 (Hugging Face) | TBD | ☐ | Confirm redistribution terms for derived correlation statistics and publication permissions |
| Jain et al. 2017 (PNAS SI) | TBD | ☐ | Typically permissive for research/derivative analysis with citation — verify |
| Thera-SAbDab / SAbDab | TBD | ☐ | Confirm terms of use for the reference-set embedding approach |
| Aggrescan3D standalone | **"free for non-commercial users"** (verified: `license=` string in the package's own `setup.py`, PyPI `Aggrescan3D` 1.0.2) | ☐ | **Correction to earlier assumption**: `docs/BUILD_PLAN.md` §5/§11 assumed this was MIT-licensed; it is not. It's fine for this open-source portfolio pipeline (BUILD_PLAN §1.2: not a commercial SaaS in v1), but before any for-profit services use, get explicit written permission from Laboratory of Computational Biology (bitbucket.org/lcbio/aggrescan3d) or use an alternative tool |
| ImmuneBuilder | TBD | ☐ | Check LICENSE file in github.com/oxpig/ImmuneBuilder directly |
| ANARCI | TBD | ☐ | Check LICENSE file in github.com/oxpig/ANARCI directly |
| TAP methodology (Raybould et al. 2019) | N/A — reimplementation | ☐ | Document as an independent reimplementation from the published paper, not a redistribution of OPIG's SAbBox code |

Own code license: not yet chosen (MIT or Apache-2.0 recommended, per §11).
