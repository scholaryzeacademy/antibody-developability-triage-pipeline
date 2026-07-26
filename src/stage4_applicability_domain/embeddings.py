"""ESM-2 sequence embeddings for Stage 4 applicability-domain scoring.

Per docs/BUILD_PLAN.md §6 Stage 4 step 1: "Compute ESM-2 embeddings for
every antibody's heavy+light chain sequence (mean-pooled, concatenated —
following the same approach used in recent Ginkgo/GDPa1-adjacent
literature)."

Model choice: esm2_t12_35M_UR50D (35M params, 480-dim). BUILD_PLAN doesn't
pin a specific ESM-2 size; this project's whole dataset is small (~400
query antibodies + ~1100 Thera-SAbDab reference antibodies, §10: "no large
GPU cluster required"), so we pick the smallest/fastest ESM-2 checkpoint
that still captures general protein language-model structure, favoring
CPU runtime over marginal embedding-quality gains from a larger model —
consistent with the plan's stated compute philosophy. Swap
MODEL_NAME/N_LAYERS below for a bigger checkpoint if embedding quality
turns out to matter more than expected once Stage 5 validates novelty
scores against prediction error (BUILD_PLAN §9.4).
"""

from __future__ import annotations

import numpy as np

MODEL_NAME = "esm2_t12_35M_UR50D"
N_LAYERS = 12  # representation layer to extract; must match the model's depth

_model = None
_alphabet = None
_batch_converter = None


def _load_model():
    global _model, _alphabet, _batch_converter
    if _model is None:
        import esm

        _model, _alphabet = getattr(esm.pretrained, MODEL_NAME)()
        _model.eval()
        _batch_converter = _alphabet.get_batch_converter()
    return _model, _alphabet, _batch_converter


def embed_sequences(sequences: dict[str, str], batch_size: int = 8) -> dict[str, np.ndarray]:
    """Mean-pooled per-residue ESM-2 embedding for each sequence, batched
    for efficiency across however many sequences are passed in at once.

    ``sequences`` maps an arbitrary label -> amino acid sequence. Returns
    label -> 1D numpy array of length N_LAYERS's hidden dim (480 for the
    default model).
    """
    import torch

    model, alphabet, batch_converter = _load_model()
    items = list(sequences.items())

    results: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for i in range(0, len(items), batch_size):
            batch = items[i : i + batch_size]
            batch_labels, _batch_strs, batch_tokens = batch_converter(batch)
            batch_lens = (batch_tokens != alphabet.padding_idx).sum(1)
            out = model(batch_tokens, repr_layers=[N_LAYERS])
            token_reprs = out["representations"][N_LAYERS]
            for j, label in enumerate(batch_labels):
                seq_len = int(batch_lens[j])
                # token 0 is BOS, token seq_len-1 is EOS (esm/README.md's own
                # convention) -- excluded from the mean, matching that example.
                mean_repr = token_reprs[j, 1 : seq_len - 1].mean(0)
                results[label] = mean_repr.numpy()
    return results


def embed_antibodies(antibodies: dict[str, tuple[str, str]], batch_size: int = 8) -> dict[str, np.ndarray]:
    """Concatenated [heavy embedding, light embedding] per antibody, computed
    in one batched pass over every heavy and light sequence across all
    antibodies (much faster than embedding two sequences per antibody at a
    time when there are many antibodies).

    ``antibodies`` maps antibody_id -> (heavy_seq, light_seq).
    """
    flat = {}
    for antibody_id, (heavy_seq, light_seq) in antibodies.items():
        flat[f"{antibody_id}__H"] = heavy_seq
        flat[f"{antibody_id}__L"] = light_seq

    per_chain = embed_sequences(flat, batch_size=batch_size)

    return {
        antibody_id: np.concatenate([per_chain[f"{antibody_id}__H"], per_chain[f"{antibody_id}__L"]])
        for antibody_id in antibodies
    }
