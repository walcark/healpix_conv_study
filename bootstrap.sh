#!/usr/bin/env bash
#
# Bootstrap the HEALPix project: install pixi (if needed) and the Python env.
#
#   ./bootstrap.sh
#
set -euo pipefail

# 1. Install pixi if it is not already on the PATH.
if ! command -v pixi >/dev/null 2>&1; then
    echo "pixi not found, installing it..."
    curl -fsSL https://pixi.sh/install.sh | bash
    # The installer puts pixi in ~/.pixi/bin; make it available for this script.
    export PATH="$HOME/.pixi/bin:$PATH"
fi

# 2. Install the environment described by pyproject.toml / pixi.lock.
cd "$(dirname "$0")"
pixi install

echo
echo "Environment ready."
echo "  - activate it with:   pixi shell"
echo "  - run an example:     pixi run python scripts/ex1_comp_utm_utm.py"
echo "  - open the notebook:  pixi run lab"
