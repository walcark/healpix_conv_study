"""Tooling to compare planar (UTM) vs spherical (HEALPix) Gaussian smoothing."""

from .imagery import UtmPatch, load_esri_utm_patch
from .pipeline import HealpixPipeline
from .smoothing import gaussian_healpix, pixel_angular_scale
from .metrics import rmse, mae, field_stats

__all__ = [
    "UtmPatch",
    "load_esri_utm_patch",
    "HealpixPipeline",
    "gaussian_healpix",
    "pixel_angular_scale",
    "rmse",
    "mae",
    "field_stats",
]
