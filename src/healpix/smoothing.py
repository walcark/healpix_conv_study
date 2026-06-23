"""Spherical Gaussian smoothing of a sparse HEALPix field."""

from __future__ import annotations

import numpy as np
from healpix_geo.nested import kth_neighbourhood, angular_distances


def pixel_angular_scale(level: int) -> float:
    """Angular size (radians) of a HEALPix pixel at the given level."""
    return float(np.sqrt(4 * np.pi / (12 * 4 ** level)))


def gaussian_healpix(
    cell_ids: np.ndarray,
    values: np.ndarray,
    depth: int,
    ring: int,
    sigma: float,
) -> np.ndarray:
    """Gaussian smoothing of a sparse HEALPix field defined on ``cell_ids``.

    For each cell the value is replaced by a normalised Gaussian-weighted mean
    of its neighbours within ``ring`` rings. Weights are
    ``w = exp(-d**2 / (2 sigma**2))`` where ``d`` is the angular distance
    (radians) between cell centres.

    Convention
    ----------
    ``sigma`` is the **standard deviation** (in radians), the same convention as
    ``scipy.ndimage.gaussian_filter`` -- so a spherical blur of width ``sigma``
    is comparable to a planar blur of the same ``sigma``. This is *not* the same
    ``sigma`` as the scale parameter of the generalized-Gaussian form
    ``exp(-(d / s)**n)``: the two are related by ``s = sigma * sqrt(2)`` at
    ``n = 2`` (equivalently, that generalized form has standard deviation
    ``s / sqrt(2)``).

    Parameters
    ----------
    cell_ids : array of uint64
        HEALPix (nested) cell ids of the field, shape ``(K,)``.
    values : array of float
        Field value attached to each cell, shape ``(K,)``.
    depth : int
        HEALPix level matching ``cell_ids``.
    ring : int
        Neighbourhood radius in rings. Should hold ~3 sigma to avoid truncation.
    sigma : float
        Gaussian bandwidth (standard deviation) in radians.

    Returns
    -------
    numpy.ndarray
        Smoothed field, shape ``(K,)``.
    """
    cell_ids = np.asarray(cell_ids, dtype=np.uint64)
    values = np.asarray(values, dtype=float)

    nb = kth_neighbourhood(cell_ids, depth, ring)  # neighbour ids per cell, -1 if absent
    to = np.where(nb >= 0, nb, cell_ids[:, None]).astype(np.uint64)  # replace invalid ids
    d = angular_distances(cell_ids, to, depth)  # angular distance to each neighbour

    # map each neighbour id back to its row in cell_ids (else mark absent)
    order = np.argsort(cell_ids)
    sorted_ids = cell_ids[order]
    pos = np.clip(np.searchsorted(sorted_ids, nb.astype(np.uint64)), 0, len(cell_ids) - 1)
    idx = order[pos]
    present = (nb >= 0) & (sorted_ids[pos] == nb.astype(np.uint64))

    w = np.where(present, np.exp(-d ** 2 / (2 * sigma ** 2)), 0.0)  # Gaussian weights
    w /= w.sum(axis=1, keepdims=True)  # normalisation
    return (w * np.where(present, values[idx], 0.0)).sum(axis=1)
