#!/usr/bin/env bash
# Usage: bash docker/run.sh {smoke|gpu|tileops} GPU WHEEL OUTPUT [TILEOPS [--case ID ...]]
set -euo pipefail

usage() {
    echo "Usage: bash docker/run.sh {smoke|gpu|tileops} GPU WHEEL OUTPUT [TILEOPS [--case ID ...]]" >&2
    exit 2
}

(( $# >= 4 )) || usage
suite=$1
gpu=$2
[[ $gpu =~ ^[0-9]+$ && -f $3 && $3 == *.whl ]] || usage
wheel=$(realpath "$3")
out=$4
shift 4
root=$(cd "$(dirname "$0")/.." && pwd)
image=${TILELYNX_IMAGE:-tilelynx-ci:cuda13.2-torch2.14-tilelang0.1.16}
mounts=()
case $suite in
    smoke|gpu) (( $# == 0 )) || usage ;;
    tileops)
        (( $# >= 1 )) && [[ -d $1/.git ]] || usage
        if [[ -s $1/.git/objects/info/alternates ]]; then
            echo "TileOPs uses an external Git object store. Use a standalone clone (git clone --no-local)." >&2
            exit 2
        fi
        mounts+=(--mount "type=bind,src=$(realpath "$1"),dst=/tileops,readonly")
        shift
        for ((i=1; i<=$#; i+=2)); do
            case ${!i} in --case|--timeout|--jobs) ;; *) usage ;; esac
        done
        (( $# % 2 == 0 )) || usage
        ;;
    *) usage ;;
esac

if [[ $suite != smoke ]]; then
    root=${TILELYNX_VALIDATION_DIR:-$root/../TileLynx-validation}
    if [[ ! -f "$root/tests/validate_provenance.py" || ! -d "$root/tests/tileops" ]]; then
        echo "Set TILELYNX_VALIDATION_DIR to a checkout of the validation branch." >&2
        exit 2
    fi
    root=$(realpath "$root")
fi

# Root in a rootless Docker namespace maps to the invoking host account.
user="$(id -u):$(id -g)"
if docker info --format '{{json .SecurityOptions}}' | grep -q rootless; then
    user=0:0
fi
image_id=$(docker image inspect --format '{{.Id}}' "$image")
mkdir -p "$(dirname "$out")"
mkdir "$out"
out=$(realpath "$out")
docker run --rm --init -i --network=none --gpus "device=$gpu" --shm-size=2g \
    --user "$user" --env HOME=/tmp --env GIT_OPTIONAL_LOCKS=0 --env OMP_NUM_THREADS=2 \
    --mount "type=bind,src=$wheel,dst=/wheel/${wheel##*/},readonly" \
    --mount "type=bind,src=$root/tests,dst=/work/tests,readonly" \
    --mount "type=bind,src=$root/examples,dst=/work/examples,readonly" \
    --mount "type=bind,src=$out,dst=/results" "${mounts[@]}" \
    "$image_id" bash -seu -o pipefail -- "$suite" "$image_id" "$gpu" "$@" <<'CONTAINER' 2>&1 | tee "$out/run.log"
suite=$1
printf 'Suite %s\nImage %s\nHost GPU %s\n' "$suite" "$2" "$3"
shift 3
sha256sum /wheel/*.whl
nvidia-smi --query-gpu=index,name,driver_version --format=csv
export PYTHONPATH=/tmp/installed
python -m pip install --no-index --no-deps --root-user-action=ignore --target "$PYTHONPATH" /wheel/*.whl
python - <<'PY'
from importlib.metadata import version
from pathlib import Path
import tilelynx
import torch

assert Path(tilelynx.__file__).resolve().is_relative_to("/tmp/installed")
assert torch.cuda.device_count() == 1, "Expected one visible GPU"
for package in ("tilelynx", "tilelang", "torch", "numpy", "matplotlib", "playwright"):
    print(package, version(package))
PY

case $suite in
    smoke)
        python -m tilelynx run examples/unified/layout_gemm.py \
            --monitor examples/unified/layout_gemm.json --output /results/smoke/gemm --ir-provenance --layout
        python -m tilelynx report /results/smoke/gemm --output /results/smoke/gemm-report
        python - <<'PY'
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

report = Path("/results/smoke/gemm-report")
model = json.loads((report / "report.json").read_text())
assert model["run"]["numerical_status"] == "passed"
assert len(model["points"]) == 1 and len(model["points"][0]["values"]) == 16
assert {c["mode"] for c in model["compiler"]} == {"baseline", "instrumented"}
for build in model["compiler"]:
    assert build["provenance"]["status"] == "captured"
    plots = {m["kind"] for m in build["layouts"]["layouts"] if m["plot_status"] == "available"}
    assert {"shared", "fragment"} <= plots, plots
with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=p.chromium.executable_path)
    page = browser.new_page(offline=True)
    page.goto((report / "report.html").as_uri())
    page.locator(".point").first.click()
    page.locator('[data-tab="layouts"]').click()
    page.wait_for_selector(".layout-image")
    page.wait_for_function("Array.from(document.querySelectorAll('.layout-image')).every(i => i.naturalWidth > 0)")
    page.screenshot(path="/results/layout.png", full_page=True)
    browser.close()
print("GEMM, layout plots, IR and offline HTML passed")
PY
        ;;
    gpu)
        python tests/validate_nonfinite.py --output /results/nonfinite
        python tests/validate_source_access.py --output /results/access
        python tests/validate_attribution.py --output /results/attribution
        python tests/validate_provenance.py --output /results/provenance --compare-plain
        browser=$(python -c 'from playwright.sync_api import sync_playwright; print(sync_playwright().start().chromium.executable_path)')
        python tests/reporting/browser_provenance.py --reports /results/provenance \
            --browser "$browser" --output /results/browser
        ;;
    tileops)
        git -C /tileops rev-parse HEAD
        python tests/tileops/repository.py --tileops /tileops --gpu 0 --accept \
            --output /results/tileops "$@"
        ;;
esac
CONTAINER
