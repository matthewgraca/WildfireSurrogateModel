"""Deterministic selection of validation samples to visualize."""
import torch


def select_viz_indices(n_samples, n=10, seed=42):
    """Deterministic subset of ``n`` sample positions out of ``n_samples``.

    Uses the same torch-generator RNG convention as
    ``MultiSceneDataset.stratified_split`` so the selection is reproducible
    and stable across runs and epochs. Returns all positions (sorted) when
    ``n >= n_samples``.

    Args:
        n_samples: total number of samples to choose from.
        n: subset size.
        seed: RNG seed.

    Returns:
        Sorted list of int positions.
    """
    if n >= n_samples:
        return list(range(n_samples))
    gen = torch.Generator().manual_seed(seed)
    return sorted(torch.randperm(n_samples, generator=gen)[:n].tolist())

