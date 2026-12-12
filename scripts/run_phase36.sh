#!/usr/bin/env bash
# Run from the project root in the locked CUDA environment. All stages use fresh paths.
set -euo pipefail
if [[ $# != 2 || ( "$1" != --config-only && "$1" != --run ) ]]; then
    echo "Usage: bash scripts/run_phase36.sh --config-only|--run NEW_DIRECTORY" >&2
    exit 2
fi
umask 077
py=${PYTHON:-python}
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
mkdir -- "$2"
R=$(realpath "$2")
C="$R/config"
ADM="$PWD/datasets/mbpp_sanitized_v1/admission_manifest.json"
PROTOCOL=configs/mbpp_code_eval_v1.json
"$py" scripts/check_phase36_precision.py --root "$R" --stage init
if [[ $1 == --config-only ]]; then exit 0; fi
test -z "$(git status --porcelain)" || { echo "Use a clean revision and ignored output directory" >&2; exit 2; }
record() {
    local name=$1
    shift
    echo "$name"
    "$py" -m posttrainlab --output "$R/$name.json" "$@" >"$R/$name.log" 2>&1
}
verify_reload() {
    local method=$1 loc=$2 report=$3
    record "$report" "verify-$method-reload" --training-run "$loc/training_run.json" \
        --report "$loc/reload_verification.json" --device cuda --dtype float32
}
# The original BF16 branch may fail ONLY at the finite cache comparison.
stock_status=0
"$py" scripts/check_gpu_runtime.py --admission "$ADM" --output-dir "$R/stock" >"$R/stock.log" 2>&1 || stock_status=$?
"$py" - "$R" "$stock_status" <<'PY'
from pathlib import Path
import sys
from posttrainlab.training_run import _read
from scripts.check_phase36_precision import require
root=Path(sys.argv[1])
stock=root/"stock"
report=_read(stock/"canary_result.json")
g=_read(stock/"generation.json")
codes=[s["returncode"] for s in report["stages"]]
require(g["cache_logits_finite"] and g["artifact_inputs_unchanged"] and not g["errors"]
        and ((report["ok"] and g["cached_logits_match"] and codes==[0,0,0,0] and sys.argv[2]=="0")
             or (not report["ok"] and not g["cached_logits_match"] and codes==[0,0,0,2] and sys.argv[2]=="2")),
        "unexpected stock diagnostic failure")
PY
mkdir "$R/gate"
record gate/sft_launch sft --config "$C/one.json" --admission "$ADM" --run-dir "$R/gate/sft"
verify_reload sft "$R/gate/sft" gate/reload
"$py" scripts/check_phase36_precision.py --root "$R" --stage gate
record sft-launch sft --config "$C/sft_pilot.json" --admission "$ADM" --run-dir "$R/sft"
verify_reload sft "$R/sft" sft-reload
"$py" scripts/check_phase36_precision.py --root "$R" --stage sft
record freeze prepare-rl-tasks --admission "$ADM" --protocol "$PROTOCOL" --output-dir "$R/rl_bundle"
record dev-freeze prepare-code-eval --admission "$ADM" --protocol "$PROTOCOL" --split dev --output-dir "$R/dev"
"$py" - "$R" <<'PY'
from pathlib import Path
from datetime import datetime, timezone
import sys
from posttrainlab.cli import code_checkout
from posttrainlab.provenance import file_sha256
from posttrainlab.code_eval import _write_json
from scripts.audit_phase36 import METHODS,precision,_read,profile,require
r=Path(sys.argv[1])
for name,base in [("gate",r/"gate/sft"),("sft",r/"sft")]:
    d=_read(r/(name+"_precision.json"))
    precision(d,name)
    require(code_checkout()==(d["code_revision"],False) and d["training_run_sha256"]==file_sha256(base/"training_run.json")
            and d["independent_reload_sha256"]==file_sha256(base/"reload_verification.json"),"probe drift")
rl=_read(r/"rl_bundle/rl_manifest.json")
dev=_read(r/"dev/bundle_manifest.json")
require(rl["task_count"]==119 and dev["split"]=="dev" and len(dev["task_ids"])==42
        and not set(dev["task_ids"]).intersection(rl["task_ids"]),"cohort drift")
cfg=r/"config"
for p in cfg.glob("*.json"):
    require(_read(p)==profile(p.stem),"profile changed")
_write_json(r/"analysis_plan.json",dict(created_at=datetime.now(timezone.utc).isoformat(),revision=code_checkout()[0],
    budgets={p.name:file_sha256(p) for p in cfg.glob("*.json")},
    scope="CUDA FP32, 119 x 4 fixed-policy, same SFT origin, independent 16 step continuations if actionable",
    evaluation="Final adapter, 42 DEV, Base vs SFT and SFT vs DPO, GRPO; paired bootstrap and Holm-adjusted exact McNemar"))
for method in METHODS:
    p=profile("generation")
    if method!="base":
        p[method+"_run"]=str(r/method/"training_run.json")
        p[method+"_reload"]=str(r/method/"reload_verification.json")
    _write_json(cfg/(method+"_generation.json"),p)
PY
source_args=(--sft-run "$R/sft/training_run.json" --sft-reload "$R/sft/reload_verification.json")
pref=(collect-preferences --config "$C/preferences.json" --bundle "$R/rl_bundle/rl_manifest.json"
      "${source_args[@]}" --run-dir "$R/preferences")
record check "${pref[@]}" --check-only
rc=0
record collection "${pref[@]}" || rc=$?
"$py" scripts/audit_preference_signal.py --manifest "$R/preferences/preference_manifest.json" --output "$R/signal.json"
if ((rc));then exit "$rc";fi
"$py" - "$R" <<'PY'
import sys
from pathlib import Path
from scripts.audit_phase36 import check_signal
check_signal(Path(sys.argv[1]))
PY
for method in base sft dpo grpo;do
    if [[ $method == dpo || $method == grpo ]];then
        bundle="$R/rl_bundle/rl_manifest.json"
        if [[ $method == dpo ]];then bundle="$R/preferences/preference_manifest.json";fi
        args=("$method" --config "$C/${method}_train.json" --bundle "$bundle" "${source_args[@]}" --run-dir "$R/$method")
        record "$method-check" "${args[@]}" --check-only
        record "$method-launch" "${args[@]}"
        verify_reload "$method" "$R/$method" "$method-reload"
    fi
    record "$method-generation" generate-code --config "$C/${method}_generation.json" --bundle "$R/dev/bundle_manifest.json" --run-dir "$R/${method}_generation"
    record "$method-evaluation" evaluate-code --bundle "$R/dev/bundle_manifest.json" \
        --predictions "$R/${method}_generation/predictions.jsonl" --generation-manifest "$R/${method}_generation/generation_manifest.json" \
        --output-dir "$R/${method}_evaluation"
    if [[ "$method" != base ]];then
        left=sft
        if [[ "$method" == sft ]];then left=base;fi
        record "$left-vs-$method" compare-code-eval "$R/${left}_evaluation/evaluation_manifest.json" "$R/${method}_evaluation/evaluation_manifest.json"
    fi
done
"$py" scripts/replay_phase36_rewards.py --root "$R" --output-dir "$R/rejudge"
"$py" scripts/audit_phase36.py --root "$R" --output-dir "$R/report" --verify-tokens
