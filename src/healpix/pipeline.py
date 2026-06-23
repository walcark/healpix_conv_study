"""UTM <-> HEALPix resampling and the two Gaussian smoothing pipelines.

Pipeline A (planar)     : UTM -> Gaussian (scipy)
Pipeline B (spherical)  : UTM -> HEALPix -> Gaussian (sphere) -> UTM

The expensive part is building the ``BilinearResampler`` for a fixed patch
geometry, so it is constructed once and reused for every smoothing call.
"""

from __future__ import annotations

from typing import Sequence, TypedDict

import numpy as np
from scipy.ndimage import gaussian_filter
from healpix_resample.bilinear import BilinearResampler

from .imagery import UtmPatch
from .smoothing import gaussian_healpix, pixel_angular_scale
from .metrics import rmse, mae


class CompareResult(TypedDict):
    """Result of comparing pipelines A and B at a single sigma."""

    sigma_px: float
    utm: np.ndarray
    healpix: np.ndarray
    mae: float
    rmse: float


class SweepResult(TypedDict):
    """One entry of a sigma sweep (metrics only)."""

    sigma_px: float
    rmse: float
    mae: float


class HealpixPipeline:
    """Resample a UTM patch to HEALPix and smooth it, with comparison helpers.

    Parameters
    ----------
    patch : UtmPatch
        Patch whose geometry (lon/lat) drives the resampler construction.
    level : int
        HEALPix level (20 ~= 6.2 m cells).
    threshold : float
        Minimum neighbour weight kept by the bilinear resampler.
    lam : float
        Tikhonov regularisation of the conjugate-gradient solve. Higher = smoother
        (and more contrast lost in the resampling itself).
    max_iter : int
        Maximum solver iterations.
    verbose : bool
        Forwarded to the resampler.
    """

    def __init__(
        self,
        patch: UtmPatch,
        level: int = 20,
        threshold: float = 0.2,
        lam: float = 0.01,
        max_iter: int = 100,
        verbose: bool = False,
    ) -> None:
        self.patch: UtmPatch = patch
        self.level: int = level
        self.threshold: float = threshold
        self.lam: float = lam
        self.max_iter: int = max_iter
        self.shape: tuple[int, ...] = patch.shape
        self.pixel_rad: float = pixel_angular_scale(level)
        self._resampler = BilinearResampler(
            lon_deg=patch.lon.flatten(),
            lat_deg=patch.lat.flatten(),
            level=level,
            threshold=threshold,
            verbose=verbose,
        )

    # --- grid conversions -------------------------------------------------

    def to_healpix(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Resample a UTM image onto HEALPix cells.

        Returns ``(cell_ids, cell_data)`` aligned arrays.
        """
        res = self._resampler.resample(
            np.asarray(image, dtype=float).ravel(),
            lam=self.lam, max_iter=self.max_iter,
        )
        return np.asarray(res.cell_ids), np.asarray(res.cell_data)

    def to_utm(self, cell_data: np.ndarray) -> np.ndarray:
        """Project HEALPix cell data back onto the patch's UTM grid."""
        return self._resampler.invert(np.asarray(cell_data)).reshape(self.shape)

    # --- smoothing --------------------------------------------------------

    def smooth_healpix(
        self,
        cell_ids: np.ndarray,
        cell_data: np.ndarray,
        sigma_px: float,
        ring: int | None = None,
    ) -> np.ndarray:
        """Spherical Gaussian smoothing; ``sigma_px`` is in HEALPix pixels."""
        if ring is None:
            ring = max(1, int(np.ceil(3 * sigma_px)))
        sigma = sigma_px * self.pixel_rad
        return gaussian_healpix(cell_ids, cell_data, depth=self.level,
                                ring=ring, sigma=sigma)

    def blur_via_healpix(
        self, image: np.ndarray, sigma_px: float, ring: int | None = None
    ) -> np.ndarray:
        """Pipeline B: UTM -> HEALPix -> Gaussian -> UTM."""
        cell_ids, cell_data = self.to_healpix(image)
        smoothed = self.smooth_healpix(cell_ids, cell_data, sigma_px, ring=ring)
        return self.to_utm(smoothed)

    @staticmethod
    def blur_utm(image: np.ndarray, sigma_px: float) -> np.ndarray:
        """Pipeline A: planar Gaussian blur directly on the UTM grid (scipy)."""
        return gaussian_filter(np.asarray(image, dtype=float), sigma_px)

    # --- comparison -------------------------------------------------------

    def compare(
        self, image: np.ndarray, sigma_px: float, ring: int | None = None
    ) -> CompareResult:
        """Run both pipelines at one sigma and return arrays + metrics."""
        a = self.blur_utm(image, sigma_px)
        b = self.blur_via_healpix(image, sigma_px, ring=ring)
        return CompareResult(
            sigma_px=float(sigma_px),
            utm=a,
            healpix=b,
            mae=mae(a, b),
            rmse=rmse(a, b),
        )

    def roundtrip_rmse(self, image: np.ndarray) -> float:
        """RMSE of a pure UTM -> HEALPix -> UTM round trip (no smoothing).

        This is the sigma -> 0 limit of the A-vs-B divergence.
        """
        _, cell_data = self.to_healpix(image)
        return rmse(self.to_utm(cell_data), image)

    def sigma_sweep(
        self, image: np.ndarray, sigmas_px: Sequence[float]
    ) -> list[SweepResult]:
        """RMSE/MAE between pipelines A and B over a list of sigma values.

        The (sigma-independent) resampling to HEALPix is done once and reused.

        Returns
        -------
        list of SweepResult
            One ``{"sigma_px", "rmse", "mae"}`` entry per sigma.
        """
        image = np.asarray(image, dtype=float)
        cell_ids, cell_data = self.to_healpix(image)
        out: list[SweepResult] = []
        for s in sigmas_px:
            b = self.to_utm(self.smooth_healpix(cell_ids, cell_data, s))
            a = self.blur_utm(image, s)
            out.append(SweepResult(sigma_px=float(s), rmse=rmse(a, b), mae=mae(a, b)))
        return out
