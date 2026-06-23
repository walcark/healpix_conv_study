"""Example 2 - how the A-vs-B divergence evolves with the kernel bandwidth.

Sweeps the Gaussian sigma (in HEALPix pixels) and plots RMSE(A, B). As sigma
shrinks the kernel keeps higher frequencies, so it no longer masks the band
damaged by the UTM<->HEALPix resampling: RMSE(A, B) grows towards the raw
(no-blur) resampling error.

Run with:
    pixi run python scripts/ex2_comp_evol_with_sigma.py
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from healpix import HealpixPipeline, load_esri_utm_patch

SIGMAS_PX: list[float] = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0]
OUT_PNG: str = os.path.join(os.path.dirname(__file__), "ex2_comp_evol_with_sigma.png")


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

    results = pipe.sigma_sweep(patch.image, SIGMAS_PX)
    raw = pipe.roundtrip_rmse(patch.image)  # sigma -> 0 limit

    print(f"level = {pipe.level}   lam = {pipe.lam}   threshold = {pipe.threshold}")
    for r in results:
        pct = 100 * r["rmse"] / raw
        print(
            f"sigma={r['sigma_px']:>4.1f} px   RMSE(A,B)={r['rmse']:.6f}   ({pct:4.0f}% of no-blur)"
        )
    print(f"\n(reference) raw resampling RMSE, no blur = {raw:.6f}")

    sig = [r["sigma_px"] for r in results]
    err = [r["rmse"] for r in results]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(sig, err, "o-", label="RMSE(A, B)")
    ax.axhline(raw, ls="--", color="gray", label="no-blur limit (raw resampling)")
    ax.set_xlabel("Gaussian sigma [HEALPix pixels]")
    ax.set_ylabel("RMSE between the two pipelines")
    ax.set_title("A vs B divergence grows as the kernel keeps higher frequencies")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=120)
    print(f"\nfigure saved to {OUT_PNG}")


if __name__ == "__main__":
    main()
