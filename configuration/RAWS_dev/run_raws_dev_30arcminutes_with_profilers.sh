#!/usr/bin/env bash
set -euo pipefail

CONFIG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$CONFIG_DIR/../.." && pwd)"

# ---------------------------------------------------------------------------
# settings
# ---------------------------------------------------------------------------
DATA_CATALOGUE_DIR=/scratch/depfg/7006713/temp/quick_commit/RAWS/RAWS_data_catalogue/CATALOGUE/TEST_CASES/
DATA_DIR="${REPO_ROOT}/../data"

START_DATE=2022-01-01
END_DATE=2023-01-01

INPUT_DIR="$DATA_DIR/CATALOGUE/TEST_CASES/rhine"
CLONE_MAP="clone_maps/rhine_30arcminutes"

# ---------------------------------------------------------------------------
# get data
# ---------------------------------------------------------------------------
# mkdir -p "$DATA_DIR/CATALOGUE"

# pixi run --manifest-path "$REPO_ROOT/pixi.toml" \
#     rsync -avh --delete --partial --info=progress2 \
#     "eejit:${DATA_CATALOGUE_DIR%/}" "$DATA_DIR/CATALOGUE"

# ---------------------------------------------------------------------------
# PCR-GLOBWB on its own (no QUAlloc inputs exist at 30 arcminutes)
# ---------------------------------------------------------------------------
pixi run --manifest-path "$REPO_ROOT/pixi.toml" python -m cProfile -o "$DATA_DIR/profile_3.pstats" -m pcrglobwb.deterministic_runner_with_arguments \
    "$REPO_ROOT/configuration/run_with_args/pcrglobwb/pcrglobwb_30arcminutes.ini" \
    -mod "$DATA_DIR/output/30arcminutes/pcrglobwb_richards_efficieny_updates_core1_3_test2" \
    -mid "$INPUT_DIR" \
    -clonemap "$CLONE_MAP" \
    -sd "$START_DATE" \
    -ed "$END_DATE"
