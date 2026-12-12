#!/usr/bin/env bash
set -euo pipefail
: "${R:?new experiment directory}" "${OLD:?original Phase 3.6 run}" "${ADM:?dataset admission manifest}"
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO
test -z "$(git status --porcelain)"
record() {
    local token=$1
    shift
    echo "$(date -u +%T) $label $token"
    if ! python -B -m posttrainlab --output "$d/$token.json" "$@" >"$d/$token.log" 2>&1; then
        tail -c 1400 "$d/$token.log" >&2
        exit 1
    fi
}
for label in "$@";do
    d="$R/$label"
    case "$label" in
        standard_*|lower_*) m=sft; args=(--admission "$ADM");;
        uniform_20261204) echo 'Use the predeclared Phase 3.6 reference' >&2;exit 2;;
        uniform_*|mixed_*) m=grpo; args=(--bundle "$OLD/rl_bundle/rl_manifest.json" --sft-run "$OLD/sft/training_run.json" --sft-reload "$OLD/sft/reload_verification.json");;
        *) exit 2;;
    esac
    python -B - "$R" "$OLD" "$label" "$ADM" <<'PY'
from pathlib import Path
import sys
from posttrainlab.training_run import _read
from posttrainlab.provenance import file_sha256
from scripts.check_phase36_precision import require
r,old=map(Path,sys.argv[1:3])
label=sys.argv[3]
plan=_read(r/'plan.json')
require(file_sha256(r/label/'train.json')==plan['configs'][label] and file_sha256(Path(sys.argv[4]))==plan['admission'],'configuration drift')
require(all(file_sha256(old/k)==v for k,v in plan['sources'].items()),'prior evidence drift')
PY
    full=("$m" --config "$d/train.json" "${args[@]}" --run-dir "$d/$m")
    record preflight "${full[@]}" --check-only
    record launch "${full[@]}"
    record reload "verify-$m-reload" --training-run "$d/$m/training_run.json" --report "$d/$m/reload_verification.json" --device cuda --dtype float32
    record generation generate-code --config "$d/generate.json" --bundle "$OLD/dev/bundle_manifest.json" --run-dir "$d/${m}_generation"
    record evaluation evaluate-code --bundle "$OLD/dev/bundle_manifest.json" --predictions "$d/${m}_generation/predictions.jsonl" --generation-manifest "$d/${m}_generation/generation_manifest.json" --output-dir "$d/${m}_evaluation"
done
