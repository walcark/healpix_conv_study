# healpix

Comparing **planar (UTM)** and **spherical (HEALPix)** Gaussian smoothing on the
same satellite image.

Two pipelines produce a smoothed image, and we measure how far apart they are:

- **Pipeline A (planar)**: `UTM -> Gaussian (scipy)`
- **Pipeline B (spherical)**: `UTM -> HEALPix -> Gaussian -> UTM`

The goal is to quantify the error introduced by the UTM↔HEALPix resampling and
to see how it evolves with the bandwidth (`sigma`) of the smoothing kernel.

## Layout

```
src/healpix/        the package
  imagery.py        load a UTM patch from Esri World Imagery
  pipeline.py       HealpixPipeline: resampling + smoothing + comparison
  smoothing.py      spherical Gaussian smoothing of a sparse HEALPix field
  metrics.py        rmse / mae / field_stats
scripts/
  ex1_comp_utm_utm.py          compare A and B at a fixed sigma (3-panel figure)
  ex2_comp_evol_with_sigma.py  sweep sigma and plot RMSE(A, B)
bootstrap.sh        install pixi (if needed) and the Python environment
```

## Quick start

The project is managed with [pixi](https://pixi.sh). The `bootstrap.sh` script
installs pixi if necessary, then installs the environment described by
`pyproject.toml` / `pixi.lock`:

```bash
chmod +x bootstrap.sh
./bootstrap.sh
```

> **Note** — the file is named `bootstrap.sh` (a bash script), not
> `bootstrap.py`.

Once the environment is ready:

```bash
# activate the environment in a subshell
pixi shell

# or run a one-off command without activating the shell
pixi run python scripts/ex1_comp_utm_utm.py
pixi run python scripts/ex2_comp_evol_with_sigma.py

# open JupyterLab
pixi run lab
```

Each script writes its result (`.png`) next to itself in `scripts/`.

## ⚠️ pixi on the PATH

`bootstrap.sh` only exports pixi onto the `PATH` **for the lifetime of its own
shell**. This line:

```bash
export PATH="$HOME/.pixi/bin:$PATH"
```

only takes effect while the script runs; it does not persist into the shell you
launched it from. So if pixi was just installed by `bootstrap.sh`, the `pixi`
command may **not** be available in your terminal once the script finishes.

Two options:

1. **Add pixi to your PATH permanently** — add this to your `~/.bashrc` (or
   `~/.zshrc`):

   ```bash
   export PATH="$HOME/.pixi/bin:$PATH"
   ```

   then reload your shell (`source ~/.bashrc`) or open a new terminal. The
   official pixi installer normally does this for you, but depending on your
   shell you may need to do it by hand.

1. **Export it for the current session only**:

   ```bash
   export PATH="$HOME/.pixi/bin:$PATH"
   ```

To check that pixi is reachable:

```bash
command -v pixi   # should print a path, e.g. /home/<you>/.pixi/bin/pixi
```

If pixi was already installed before running `bootstrap.sh`, this section does
not apply to you.

## Dependencies

Defined in `pyproject.toml` (sections `[tool.pixi.dependencies]` and
`[tool.pixi.pypi-dependencies]`): numpy, scipy, matplotlib, cartopy, pyproj,
requests, jupyterlab, plus the `foscat`, `healpix_geo`, `healpix_plot` and
`healpix_resample` packages. Target platform: `linux-64`, Python 3.12.
