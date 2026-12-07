# Independent SFT, DPO and GRPO reload verification

Phase 3.1 adds the `repair_final_assistant` SFT variant without changing these
training kinds. Its fresh-process reload also reconstructs complete repair
token sequences and final-assistant labels with the saved tokenizer, binds
episode/source identities, and rejects variant downgrades. See
[repair SFT](repair_sft.md) for its input snapshot and evidence boundary.

All three trainers record a numerical reference from their **final in-memory trained
model, before the final `model/` export**. A fresh Python interpreter loads the
pinned original base plus the saved safetensors LoRA adapter, checks every
trained parameter's bytes, shape and dtype, and compares its logits with that
reference. This verifies a persistence boundary. It does not measure task
accuracy, prove a model-quality improvement, or verify optimizer-resume behavior.

Implementation: [`reload.py`](../src/posttrainlab/reload.py), capture calls in
[`sft.py`](../src/posttrainlab/sft.py), [`dpo.py`](../src/posttrainlab/dpo.py) and [`grpo.py`](../src/posttrainlab/grpo.py),
production entrypoints [`check_sft_reload.py`](../scripts/check_sft_reload.py) and
[`check_grpo_reload.py`](../scripts/check_grpo_reload.py).

## What is captured

The trainer selects at most two distinct examples that actually participated in
successful train loss forwards. Admitted but unconsumed examples, dev records and
test records cannot become reload probes. It records each source ID and a prefix
of that example's actual prepared training token IDs. The prefix is explicitly
bounded at `min(sequence_length - 1, 256)` tokens; this diagnostic prefix does not
change or truncate the actual SFT training input.

Only the final context position is projected through the language-model head:
the forward uses `logits_to_keep=1`. From that vocabulary vector, the probe keeps
the top eight logits, the actual next training token, and up to 32 evenly spaced
vocabulary indices. The union is capped at 64 values per probe. The implementation
does not request or persist a `2048 × vocabulary_size` logits tensor. It requires
the pinned model implementation to return exactly one output position and fails
if the model does not honor this contract.

The following evidence lives beside, rather than inside, the saved model:

| Artifact | Contents |
| --- | --- |
| `reload_probe/inputs.json` | Actual consumed train IDs, bounded token inputs, selected vocabulary indices, original next-token ID, template/config/base identity, runtime, original process identity, final trained parameter SHA256/shape/dtype |
| `reload_probe/logits.safetensors` | Float32 copies of the selected **original trained-model** logit values |
| `sft_result.json` → `reload_probe` | Complete two-file probe inventory, counts, model artifact identity and canonical binding hash |
| `grpo_result.json` → `reload_probe` | The same bounded capture for actually consumed GRPO rollouts, with a distinct `grpo_reload_probe` kind |
| `dpo_result.json` → `reload_probe` | Actual consumed chosen preference sequences, pair/task IDs and a distinct `dpo_reload_probe` kind |
| `training_run.json` | Successful real training launch and its embedded trainer result, including the same probe binding |
| Caller-selected reload report | Independent comparison, actual error/tolerances, parameter check, runtimes and provenance |

The probe binding includes both complete model artifact identity and complete
probe inventory. Keeping probe files outside `model/` avoids a circular hash.
Additional inference forwards for probes have their own input-token counts and
capture wall time; they are not added to optimizer training exposure counts.

### GRPO reference provenance

GRPO captures at most two distinct task IDs from rollouts that have already
participated in a successful policy-loss forward and have at least one active
completion loss token. The sequence is the original unpadded prompt token IDs
followed by the actual generated completion token IDs. It is never a reference
answer or an additional sampled continuation. The reference forward uses the
final trained model after the prescribed optimizer updates.

Each GRPO probe binds its `rollout_id` and full source-sequence SHA256. While the
rollout is live, its ledger also records the SHA256 of the exact first
`min(sequence_length, 257)` tokens. Verification recomputes that latter digest
from the persisted bounded `input_ids` plus `target_token_id`, so a different
context cannot acquire a valid source binding merely by updating the probe-file
hashes. The original rollout record's canonical ID is checked, and the verifier
requires that ID in `loss_forwards.jsonl`. Both ledgers and the reward ledger are
bound to their complete recorded file hashes. This does not read the RL input
corpus, private tests, dev data or test data.

The diagnostic comparison covers selected **raw model logits**. The tiny GRPO
fixture's separate restricted-support policy-logprob check verifies sampling and
loss alignment; it is a different check with a different numerical quantity.

### DPO reference provenance

DPO's pre-save probes use the prompt plus **chosen completion tokens from
actually consumed preference pairs**. `sample_id` is the pair ID;
`task_id`, `pair_id` and `preference_branch: chosen` are also recorded. They are
not new samples or independently supplied reference answers. The diagnostic
prefix has the same 256-token limit as SFT/GRPO.

`consumed_pairs.jsonl` records every actual pair exposure, its full chosen
sequence digest, its first `min(sequence_length, 257)` token digest and length.
The reload check recomputes that bounded digest from the probe input and next
token. Repeated exposures of one pair must retain the same sequence identity.
The full exposure counters must agree among this ledger, `loss_forwards.jsonl`
and `cost.trained_pair_exposures`, and every consumed pair/task must belong to
the recorded admitted train identities; generated but unused preferences cannot
authorize a probe. Both ledgers are checked before and after loading.

DPO must record its verified initial SFT adapter and frozen reference. The
reference is the TRL cloned SFT adapter over the same frozen base, with
`reference_mode: trl_cloned_sft_adapter`. It is not a reference formed by
disabling the learned SFT adapter. The reference identity binds that SFT
artifact and all frozen parameter hashes. Reload admission checks the recorded
initial policy/reference logit equality, unchanged reference parameters and
unchanged reference logits. These checks describe the training evidence;
the reload worker itself loads only the exported trained policy.

The intended branches are SFT→DPO and SFT→GRPO. A DPO result retains the SFT
identity even when GRPO is run in the same experiment; neither branch is
implicitly initialized from the other.

## Run the production check

Run a real training launch using the admitted dataset and a clean committed
checkout first. The resulting `training_run.json` must report completed actual
training with `evidence_level: real_data_sft`. Old runs without pre-save probes
cannot be upgraded into this evidence by loading them twice; run training again
to capture the original numerical reference.

From the same pinned training environment:

```bash
PYTHONPATH=src python scripts/check_sft_reload.py \
  --training-run runs/sft-01/training_run.json \
  --output runs/sft-01-reload.json \
  --device cuda \
  --dtype bfloat16
```

The report path must be new and outside `model/` and `reload_probe/`. Use an
ignored run/output directory or a path outside the source checkout so temporary
run artifacts do not make the required production checkout dirty. The runtime
must match the captured device family and precision. For an actual CPU float32
training profile, pass `--device cpu --dtype float32`.

Python API:

```python
from posttrainlab.reload import verify_sft_reload

report = verify_sft_reload(
    "runs/sft-01/training_run.json",
    "runs/sft-01-reload.json",
    device="cuda",
    dtype="bfloat16",
)
if not report["ok"]:
    raise RuntimeError(report["errors"])
```

The public function itself starts a fresh interpreter using the current Python
executable and loaded source tree. The worker loads one base/adapter pair and
compares against the previously stored training reference. Both interpreter
identities are recorded; an attempt to run the tensor comparator in the capture
interpreter fails. An experiment orchestrator should also run training in a
separate process so training GPU allocations are released before verification.

For a completed real GRPO launch, the matching command is:

```bash
posttrainlab verify-grpo-reload \
  --training-run runs/sft-grpo-01/training_run.json \
  --report runs/sft-grpo-01/reload_verification.json \
  --device cuda --dtype bfloat16
```

`verify_grpo_reload(...)` has the same Python arguments as `verify_sft_reload(...)`.
It produces `kind: grpo_reload_verification` and requires `real_data_grpo`
training evidence. A SFT report cannot authorize a GRPO artifact, or vice versa.
GRPO launches made before pre-save capture was implemented must be rerun; an old
checkpoint cannot supply an original trained-model reference after the fact.

For DPO, use `posttrainlab verify-dpo-reload` with the same arguments or
`verify_dpo_reload(training_run_path, output_path, device=..., dtype=...)`.
It accepts only completed `real_data_dpo` launches, emits
`kind: dpo_reload_verification`, and validates the consumed-pair and frozen-SFT
lineage described above. The original preference bundle ID/hash, initial SFT
identity and reference identity must agree between launch and trainer reports.

## Admission and failure behavior

Production validation checks the successful SFT launch identity, fixed lowercase
40-character Hub revision, original base identity, the saved trainer result, and
the complete model artifact inventory. Every file is SHA256 checked; symlinks,
missing files, added files, modified files and inconsistent identities fail.
The base and adapter use safetensors. `trust_remote_code=False`,
`use_kernels=False`, `USE_HUB_KERNELS=NO` and built-in `sdpa` apply before the first
model load. The verifier never reads a train/dev/test corpus or optimizer
checkpoint and never invokes `torch.load`.

For GRPO, the outer launch and embedded trainer identities must agree on the
original base, source commit, RL bundle ID/hash and initial SFT adapter. The
trainer's top-level initial adapter must agree as well. When SFT initialization
is present, its complete adapter inventory hash must match its original
independent reload identity and SFT training-report hash. Direct base-to-GRPO
runs explicitly retain `initial_sft_adapter: null`. Historical SFT files need
not remain beside the final GRPO export; this check validates the recorded
lineage without loading the old model.

After load, the worker checks the saved tokenizer's chat-template hash and every
originally trainable parameter against the final in-memory parameter hashes.
It preserves parameter dtypes. In particular it moves the PEFT model to the
device without forcing float32 adapter tensors to bfloat16 simply because the
base model is bfloat16. The base precision and autocast settings still match the
training probe.

Selected logits must be finite and satisfy:

`abs(reloaded - original) <= atol + rtol * abs(original)`

| Captured precision | `atol` | `rtol` |
| --- | ---: | ---: |
| float32 | 0.000001 | 0.00001 |
| bfloat16 | 0.02 | 0.02 |

These are fixed diagnostic tolerances, not a user-adjustable way to pass a bad
artifact. The report includes maximum absolute and relative error, every probe's
number of violations, selected-logit counts and actual runtime. Parameter
fingerprints must match exactly regardless of logit tolerance. Bfloat16 remains
a production path that requires actual GPU execution; a passing CPU fixture
does not validate that path.

The worker checks input bytes, complete inventories and production source state
again after comparison. Any mutation invalidates an otherwise matching result.
Failure reports retain `ok: false`, a failure/invalidated status and the actual
errors. The original training result's `checkpoint_reload_verified` stays false:
training alone has not yet performed independent reload. Downstream consumers
must read the separately bound verification report.

Hashes provide consistent artifact provenance, not a digital signature or a
claim that arbitrary edited reports are trustworthy. Numerical reference
coverage is intentionally bounded; it does not prove equivalence for every
possible input or evaluate task quality. Exact adapter parameter hashes and the
immutable base revision provide complementary persistence checks.

## Reuse the evidence in a downstream stage

```python
from posttrainlab.reload import validate_sft_reload_evidence

identity, tracked_files = validate_sft_reload_evidence(
    "runs/sft-01/training_run.json",
    "runs/sft-01-reload.json",
)
```

This lightweight helper does not import the optional ML stack. It checks the
passed real-data report, every current model/probe file, training report hash,
template/runtime/parameter identities, independent-process identities and the
recorded finite numerical comparisons. It returns the reload report SHA256 and
the complete set of tracked paths/hashes for the downstream stage's postflight.
It does not execute the numerical check again. A downstream training launcher
should retain those identities and recheck the files after its own invocation.
Rerun this helper at postflight as well: checking only the already tracked paths
would miss a new file added to a complete artifact directory.

`validate_grpo_reload_evidence(training_run_path, report_path)` provides the same
consumer contract for GRPO, including the consumed-rollout bindings. Both
validators return the verified numerical `runtime` as part of the identity.
Generation and SFT-to-GRPO continuation must use its device family and dtype;
they cannot reuse float32 reload evidence to silently switch to bfloat16.

`validate_dpo_reload_evidence(training_run_path, report_path)` applies the same
consumer contract to DPO, including both exposure ledgers and frozen-reference
lineage. It does not read private tests or regenerate preference candidates.
All consumers must use the matching method's report and preserve the verified
device family and dtype.

## Offline CPU integration and its limits

```bash
PYTHONPATH=src .venv-train/bin/python scripts/smoke_sft.py \
  --output-dir outputs/sft-reload-smoke
```

This script constructs a tiny random Qwen2 and WordLevel tokenizer, saves the
original base locally, records its complete inventory before training, and
explicitly labels the entire run `software_fixture`. It performs two real TRL
optimizer steps, retains the gradient/token/Adam-moment checks, and invokes the
separate fixture verifier in a fresh interpreter. The production API does not
accept a local base or fixture evidence. The separate fixture wrapper requires
the literal `evidence_level="software_fixture"`, CPU float32, the recorded local
base and offline Hub settings.

The integration also copies the trained fixture into a separate negative-test
directory, adds `1.0` to one original reference vector and updates that copy's
declared file hashes. The actual reload comparator must still fail numerically.
This distinguishes a working comparison from an implementation that checks only
metadata hashes. The untouched positive report remains a separate artifact.

Outputs include `smoke_result.json`, `reload_verification.json` and
`negative_reload_verification.json`. The last file is expected to report failure
for the deliberately corrupted reference. The successful fixture checks two
actual train IDs, all 28 selected logits in its tiny 14-token vocabulary, and 16
LoRA parameter tensors. Reported numbers are local software integration evidence;
they are not pretrained Qwen3.5, CUDA compatibility or benchmark-quality results.

Dependency-free contracts in [`test_reload.py`](../tests/test_reload.py) cover
artifact/probe tampering, unconsumed or dev IDs, bounds, immutable revisions,
fixture isolation, source changes, failed numerical checks, fresh outputs and
downstream report bindings. The actual model/tensor path is exercised by the CPU
integration rather than mocked unit-test scores.

The GRPO equivalent is `scripts/smoke_grpo.py`, which additionally requires real
Docker execution for every candidate reward. It saves the original random base
before training, performs two actual GRPO/Adam updates, and calls
`verify_fixture_grpo_reload(..., evidence_level="software_fixture")` in a fresh
interpreter. Its outputs are `reload_verification.json` and
`negative_reload_verification.json`. The latter deliberately corrupts the
original reference logits and rebinds the copied file hashes; the comparator
must reject it numerically while the exact saved adapter parameter checks still
pass. The explicit `validate_fixture_grpo_reload_evidence(...)` helper permits
the offline CPU generation integration to consume these artifacts while
retaining `software_fixture` provenance. Production consumers reject them.

Additional contracts in [`test_grpo_reload.py`](../tests/test_grpo_reload.py)
cover generated-but-unconsumed rollouts, inactive loss rows, changed bounded
prefixes, final parameter fingerprints, ledger mutations, SFT/GRPO kind
confusion and launch/trainer/initial-adapter lineage disagreement. Actual tensor
comparison and fresh-process loading remain integration checks.

### SFT→preference→DPO fixture integration

`scripts/smoke_dpo.py` constructs a separate, explicitly labelled CPU fixture
chain: actual SFT optimizer updates, independent SFT reload, actual SFT
candidate sampling, real Docker verification, frozen preference pairs, actual
DPO optimizer updates and independent DPO reload. The separate
`validate_fixture_sft_reload_evidence(...)` allows this chain to consume a
saved SFT fixture while binding its complete original base, adapter and probe
inventories. Production SFT admission still requires `real_data_sft`.

`verify_fixture_dpo_reload(...)` and `validate_fixture_dpo_reload_evidence(...)`
require explicit `evidence_level="software_fixture"`, a recorded local base,
CPU float32 and DPO-specific reports. The downstream saved-artifact generation
integration is `scripts/smoke_dpo_generation.py`. The entry points and contract
tests establish no numerical training evidence on their own: actual CPU/Docker
smoke reports provide software evidence, and pretrained-model/GPU/benchmark
claims require separate real runs.
