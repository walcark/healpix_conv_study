"""Loading a UTM image patch sampled from Esri World Imagery."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyproj
from foscat.Plot import sample_esri_world_imagery


@dataclass
class UtmPatch:
    """A square image patch defined on a regular UTM grid.

    Attributes
    ----------
    image : 2D array (rows, cols), single band normalised to [0, 1].
    lon, lat : 2D arrays of the geographic coordinates of every pixel.
    x_utm, y_utm : 1D axes of the UTM grid (metres).
    utm_res : grid spacing in metres.
    epsg : EPSG code of the UTM CRS the patch was built in.
    """

    image: np.ndarray
    lon: np.ndarray
    lat: np.ndarray
    x_utm: np.ndarray
    y_utm: np.ndarray
    utm_res: float
    epsg: int

    @property
    def shape(self) -> tuple[int, ...]:
        return self.image.shape


def load_esri_utm_patch(
    center_x: float,
    center_y: float,
    half_width_m: float = 100,
    utm_res: float = 6.2,
    epsg: int = 32631,
    zoom: int = 18,
    band: int = 0,
) -> UtmPatch:
    """Build a UTM grid around a centre and fill it from Esri World Imagery.

    Parameters
    ----------
    center_x, center_y : float
        Patch centre in the UTM CRS (metres).
    half_width_m : float
        Half-width of the (square) patch in metres.
    utm_res : float
        UTM grid spacing in metres (~6.2 m matches HEALPix level 20).
    epsg : int
        EPSG code of the UTM CRS (default 32631 = UTM zone 31N).
    zoom : int
        Esri tile zoom level requested.
    band : int
        Which RGB band to keep (0 = red).

    Returns
    -------
    UtmPatch
    """
    x_utm = np.arange(center_x - half_width_m, center_x + half_width_m, utm_res, dtype=float)
    y_utm = np.arange(center_y - half_width_m, center_y + half_width_m, utm_res, dtype=float)
    xx, yy = np.meshgrid(x_utm, y_utm)

    transformer = pyproj.Transformer.from_crs(
        pyproj.CRS.from_epsg(epsg), pyproj.CRS.from_epsg(4326), always_xy=True
    )
    lon, lat = transformer.transform(xx, yy)
    n_rows, n_cols = xx.shape

    raw = sample_esri_world_imagery(lat.flatten(), lon.flatten(), zoom=zoom)
    image = raw.reshape(n_rows, n_cols, 3)[:, :, band] / 256.0

    return UtmPatch(image=image, lon=lon, lat=lat, x_utm=x_utm, y_utm=y_utm,
                    utm_res=utm_res, epsg=epsg)
