"""Example 1 - compare two Gaussian smoothing pipelines on the same image.

    A : UTM -> Gaussian (scipy)
    B : UTM -> HEALPix -> Gaussian (spherical) -> UTM

Reports mean / std / MAE / RMSE and saves a 3-panel figure (A, B, B-A).

Run with:
    pixi run python scripts/ex1_comp_utm_utm.py
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from healpix import HealpixPipeline, field_stats, load_esri_utm_patch, mae, rmse

SIGMA_PX: float = 3.0
OUT_PNG: str = os.path.join(os.path.dirname(__file__), "ex1_comp_utm_utm.png")


def main() -> None:
    # Area of interest: Paris centre, UTM zone 31N.
    patch = load_esri_utm_patch(
        center_x=451108,
        center_y=5412848,
        half_width_m=100,
        utm_res=6.2,
        epsg=32631,
        zoom=18,
    )
    pipe = HealpixPipeline(patch, level=20, threshold=0.2, lam=0.01, max_iter=100)

    a = pipe.blur_utm(patch.image, SIGMA_PX)  # pipeline A
    b = pipe.blur_via_healpix(patch.image, SIGMA_PX)  # pipeline B

    sa, sb = field_stats(a), field_stats(b)
    print(f"sigma = {SIGMA_PX} px   level = {pipe.level}   lam = {pipe.lam}")
    print(
        f"{'input image':<24} mean={field_stats(patch.image)['mean']:.4f}  std={field_stats(patch.image)['std']:.4f}"
    )
    print(f"{'A: UTM blur':<24} mean={sa['mean']:.4f}  std={sa['std']:.4f}")
    print(f"{'B: HEALPix round-trip':<24} mean={sb['mean']:.4f}  std={sb['std']:.4f}")
    print(f"{'A vs B':<24} MAE={mae(a, b):.6f}  RMSE={rmse(a, b):.6f}")
    print(f"{'(ref) resampling only':<24} RMSE={pipe.roundtrip_rmse(patch.image):.6f}")

    vmax = patch.image.max()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14, 4))
    ax1.imshow(a, cmap="gray", origin="lower", vmin=0, vmax=vmax)
    ax1.set_title(f"A: UTM blur (sigma={SIGMA_PX})")
    ax2.imshow(b, cmap="gray", origin="lower", vmin=0, vmax=vmax)
    ax2.set_title("B: UTM -> HEALPix -> blur -> UTM")
    diff = b - a
    im = ax3.imshow(diff, cmap="bwr", origin="lower", norm=TwoSlopeNorm(vcenter=0))
    ax3.set_title("B - A")
    fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=120)
    print(f"\nfigure saved to {OUT_PNG}")


if __name__ == "__main__":
    main()
