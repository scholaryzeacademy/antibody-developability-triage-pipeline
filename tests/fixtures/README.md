# Reference Antibody Fixtures

`reference_antibodies.csv` — VH/VL variable-domain sequences for three well-characterized therapeutic antibodies, used for Stage 1 sanity checks per `docs/BUILD_PLAN.md` §9.1.

Sequences are the V-domain portion (through the FR4 J-segment, before the constant domain) of each antibody's Fab chains, taken verbatim from published crystal structures on RCSB PDB:

- **trastuzumab** — PDB [1N8Z](https://www.rcsb.org/structure/1N8Z) (Herceptin Fab)
- **adalimumab** — PDB [4NYL](https://www.rcsb.org/structure/4NYL) (Humira Fab)
- **pembrolizumab** — PDB [5JXE](https://www.rcsb.org/structure/5JXE) (Keytruda Fab bound to human PD-1)

All three should number cleanly under ANARCI (IMGT scheme) with both conserved cysteines (IMGT 23/104) present, i.e. pass Stage 1 QC — they're solved structures of approved, well-behaved therapeutics, not edge cases.
