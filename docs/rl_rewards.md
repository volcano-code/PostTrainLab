# Train-only verified outcome rewards

This stage adds the data and reward boundary for on-policy GRPO training. It
freezes every admitted MBPP **train** task, then returns one binary outcome for
each sampled completion. A training reward is an optimization signal; it is not
held-out accuracy, an official MBPP score, or evidence of model improvement.

## Data boundary

`prepare_rl_tasks(admission_path, protocol_path, output_dir)` writes a new
directory containing:

| File | Contents and access |
| --- | --- |
| `rl_manifest.json` | Self-hashed train bundle identity, source and attribution, admission identity, protocol, complete task order, file hashes, and declared unconsumed dev/test identities. |
| `public_tasks.jsonl` | `task_id`, `task_family`, `split=train`, frozen public prompt and `task_sha256`. This is the only task content given to the model/trainer. |
| `verifiers.jsonl` | Private **train** assertions/imports and frozen public `candidate_names`. Controller input only; mode `0600`. |

Preparation checks the successful admission self-hash, official immutable MBPP
repository/path/revision/URL, CC-BY-4.0 label and retained attribution, train
record count, exact train/verifier file hashes, row provenance and official
training IDs. It checks verifier syntax statically with the restricted AST
interpreter. It neither evaluates reference Python nor executes candidate code.
No task is dropped when a verifier is unsupported: preparation fails.

The admitted train partition currently has 119 tasks. The function has no split
parameter: passing dev/test material after relabelling it `train` is rejected by
the official upstream task-ID ranges. The entire train partition is frozen in
its original order. The admission step already performed cross-split duplicate
quarantine; RL preparation does not rerun that audit by reading held-out files.

**No dev/test records or verifier files are opened.** Their declared SHA256
values and counts are retained as unconsumed metadata. Preparation succeeds
when those held-out files are absent, which is covered by a unit regression
test. These declared hashes have not been independently revalidated by RL
preparation. A separate evaluator must check them before any held-out result.

The public prompt uses the same signature-public template as code evaluation:
the original description plus names and arguments of top-level functions called
by the train assertions. Function bodies, annotations, decorators, helper code,
assertions and actual default values are removed. Defaults become ellipses.
The frozen `candidate_name_resolution=frozen-public-signatures-first-v1` policy
is retained, so a candidate function named `sum` is still called inside Docker;
an undeclared pure builtin remains a controller operation.

Three train references (737, 787 and 794) return `re.Match`/`None` and are
asserted only for truthiness. They are retained. For an assertion's boolean
context, the controller requests a `truth` projection from the worker, which
performs Python's truth test inside the container and returns an exact boolean.
The same deadline, output, call-count and cleanup bounds apply to custom
`__bool__`/`__len__`. Comparisons and ordinary values still use the strict typed
value protocol: a regex match is never silently changed into `True` for `== True`
or `is True`. No candidate object or magic method is reconstructed on the host.

The original evaluation protocol's greedy-generation fields identify that
shared public/verifier boundary. **RL sampling parameters are configured and
hashed by the GRPO launcher separately.** RL is not made greedy by copying the
prompt/sandbox protocol.

```python
from pathlib import Path
from posttrainlab.rl_data import prepare_rl_tasks, load_rl_bundle

prepared = prepare_rl_tasks(
    Path("datasets/mbpp_sanitized_v1/admission_manifest.json"),
    Path("configs/mbpp_code_eval_v1.json"),
    Path("runs/rl-train-tasks"),
)
assert prepared["ok"], prepared
manifest, public_tasks, private = load_rl_bundle(
    Path("runs/rl-train-tasks/rl_manifest.json"), include_private=False
)
assert private is None
```

The loader validates the manifest self-hash, protocol/prompt hashes, full task
order, strict task schema, official train IDs and the exact public bytes. With
`include_private=True` it additionally checks verifier bytes, order, strict
private schema, supported assertions and candidate names recovered from the
frozen public interface. `rl_bundle_files(path, manifest)` returns only the
frozen manifest/public/private paths and hashes for runtime integrity checks.

## Reward semantics and failure handling

```python
from posttrainlab.rewards import VerifiedCodeReward

reward = VerifiedCodeReward(
    Path("runs/rl-train-tasks/rl_manifest.json"),
    Path("runs/grpo-example/reward_ledger.jsonl"),
    policy_identity={"base_model_id": "...", "base_model_revision": "...",
                     "training_config_sha256": "..."},
)
reward.preflight()  # Docker image and scorer implementation must be verified.
values = reward(prompts=[public_tasks[0]["prompt"]],
                completions=["def example(x): return x"],
                task_id=[public_tasks[0]["task_id"]])
summary = reward.finish()
```

The callable accepts ordinary text or TRL's exact single-message conversation
form: one `user` message for the frozen prompt and one `assistant` message for
the completion. It requires matching batch lengths, known frozen task IDs and
byte-for-byte prompt text equality. If task metadata columns are passed, their
split, family and task hash must match. Answer/reference/verifier columns in a
trainer batch are rejected. Repeated task IDs are expected for GRPO groups.

| Outcome | Reward / behavior |
| --- | --- |
| Every private train assertion passes, with confirmed sandbox execution and cleanup | `1.0` |
| Parse/extraction error; wrong answer; candidate runtime exception, timeout, output or memory limit | `0.0` |
| Missing Docker/image; unsupported verifier; inconsistent assertion counts; failed bootstrap; changed sandbox identity; unconfirmed cleanup/attachment disconnect | `RewardInfrastructureError`; the optimizer must abort. |
| Changed frozen inputs, scorer source or reward ledger | `RewardIntegrityError` (an infrastructure error); the optimizer must abort. |
| Unknown/held-out task ID, changed prompt, malformed batch, private task columns | Validation exception before scoring; the optimizer must abort. |

A partial batch followed by infrastructure failure is never returned as a
reward list. Completed attempts remain in the ledger, and the unavailable
attempt has `reward=null` plus `optimization_must_abort=true`. That `null` is an
evidence field, not a value returned to TRL. There is no exception-to-zero or
exception-to-`None` optimization fallback.

`DockerSandbox` is created internally on the normal path. Host candidate
execution is unavailable. The controller evaluates restricted assertions and
sends only candidate source, permitted imports, callable names and concrete
arguments to the isolated worker. It never sends expected assertions/results
to the candidate. Tests/import lists passed to the backend are copied, and
candidate names always come from the originally frozen public interface.

The Docker policy, independent scorer, typed RPC boundary and known limitations
are described in [the isolation documentation](sandbox.md). In
particular, this is a restricted shared-kernel research runner, not a separate
virtual-machine security boundary.

## Evidence ledger

Each new reward session exclusively creates its ledger with mode `0600`.
Records contain a sequence number, previous-record hash and canonical record
hash. Appends are flushed to disk. The session checks the file's identity and
entire expected byte hash before appending, before/after scoring, and at finish.
Existing ledgers cannot be resumed or overwritten by a new reward object.
This is **tamper-evident local append-only evidence**, not a claim of remote
write-once storage or cryptographic authenticity against a fully privileged
attacker.

Per-rollout records retain:

- Frozen bundle/task/protocol/public/verifier hashes and initial policy hash.
- Batch/index identity and TRL `trainer_state.global_step`, when supplied.
- Prompt and completion SHA256; sampled token count and token-ID hash, when supplied.
- Reward, status, verified assertion counts, sandbox identity, execution cost
  and cleanup/execution flags.
- Explicit train-only, unconsumed dev/test, fixture/evidence and
  `model_quality_evaluated=false` fields.

The ledger does not store completion text, prompt text, reference bodies or
assertion text. The initial policy identity binds the model/config before
updates; the trainer separately binds the saved final adapter. A final report
includes ledger SHA256/chain head, counters, total assertion coverage and
execution cost. `last_batch_records` and `last_batch_rewards` support the
trainer's group-variance diagnostics; `finish()` closes the session.

Each ledger has a single owner. Distributed ranks must not share one ledger;
the present trainer path rejects unsupported distributed execution rather than
silently creating competing writers.

## Software fixtures and CI

`prepare_fixture_rl_tasks` is an explicit tiny-model/test helper. Fixture IDs
must use `fixture:` and the resulting bundle cannot claim dataset admission or
quality evidence. Loading it requires `allow_fixture=True`. Injecting any
backend also requires `allow_fixture=True` **and**
`evidence_level="software_fixture"`; production scope rejects the injection.
Actual Docker is still the default for the tiny-model training smoke.

Run lightweight contract checks without Docker or training packages:

```bash
python -m unittest discover -s tests -p 'test_rl_data.py' -v
python -m unittest discover -s tests -p 'test_rewards.py' -v
```

Run the actual isolation/reward acceptance check on the pinned-image Docker
runner after the admitted data are available:

```bash
python scripts/check_rl_rewards.py \
  --admission datasets/mbpp_sanitized_v1/admission_manifest.json \
  --protocol configs/mbpp_code_eval_v1.json \
  --output-dir outputs/rl-reward-check
```

It writes `reward_check.json`, a frozen train bundle and per-session ledgers. It
checks real Docker execution of correct, incorrect, exit-zero, runtime-error
and timeout programs; syntax errors require no candidate execution. A real
preflight for an unavailable image must abort without a reward. Additional
cleanup/unsupported-verifier faults invalidate otherwise real Docker results
and are explicitly labelled **injected faults**. Finally, it submits every
admitted train reference answer through Docker, keeps the entire denominator,
and fails if any reference fails. Those reference outcomes are verifier
compatibility evidence, not sampled model completions or model-quality scores.

The script requires a clean committed checkout and rechecks the consumed train
bytes, protocol, admission, frozen bundle and source revision. No host Docker
means this check fails closed; the unit tests do not substitute for actual
container evidence.
