"""Stage 3a — TAP-style structural developability descriptors.

Independent reimplementation of the five descriptors published in
Raybould et al. 2019 (PNAS, https://doi.org/10.1073/pnas.1810576116),
computed from ABodyBuilder2 structures (Stage 2) and FreeSASA. This is a
from-paper reimplementation, not a redistribution of OPIG's SAbBox code —
see docs/BUILD_PLAN.md §11 for why that distinction matters.

Descriptors: CDR length, PSH, PPC, PNC, SFvCSP.
"""
