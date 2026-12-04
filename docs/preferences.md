# Phase 2.2: frozen SFT preference collection

The DPO branch starts from the **same independently verified SFT adapter** as
the GRPO branch. Its preference collector samples that fixed SFT, scores the
generated programs with the existing Docker verifier, and freezes a train-only
dataset. GRPO updates are never the source of DPO preferences, initialization,
or reference probabilities.

This stage measures whether the fixed policy produces an informative positive
and negative candidate for a task. It does not establish held-out quality or
claim that DPO improves the model. A real GPU experiment must produce that
evidence separately through the frozen dev evaluation.

## Fixed experiment contract

The production profile is `configs/qwen35_2b_preferences.json`. It names the
immutable base-model commit, uses the independently reloaded SFT's runtime,
and declares the sampling seed and budgets before collection.

| Setting | Production behavior |
| --- | --- |
| Tasks | Complete frozen 119-task admitted MBPP train bundle, in original order |
| Candidates | Exactly `samples_per_task` candidates per task; the shipped profile uses K = 4 |
| Distribution | `do_sample=True`, temperature 1, top-p 1, top-k 0; full model vocabulary |
| Other probability filters | Disabled: no repetition penalty, n-gram exclusion, min-p, typical-p cutoff, or checkpoint token suppression |
| Prompt | Exact frozen public task, actual saved chat template, thinking disabled; never truncated |
| Budget | Shipped profile: at most 2,048 prompt tokens and 512 new tokens |
| Stopping | Frozen union of the model EOS IDs and tokenizer chat-turn EOS; no forced EOS insertion |
| Attempts | One predeclared seed, K attempts, no retry/seed search to obtain a favorable pair |
| Selection | First reward-1 and first reward-0 candidate in sampling order; at most one pair per task |
| Reference | Fixed, independently verified SFT; no preference optimization occurs in this stage |

The sampler resolves Transformers' generation defaults before starting and
rejects checkpoint-provided extra stopping, token forcing, or filtering.
The complete resolved configuration and its hash are persisted. Actual EOS
tokens remain in the completion token IDs and token cost; an EOS is never
appended to a completion that exhausted its budget.

Every candidate is retained. If all K pass, the task is `all_passed`; if all K
fail, it is `all_failed`. Both remain in coverage and cost accounting. The
collector continues through the entire frozen task set. It does not fabricate
a rejected response from a passing one, substitute a reference answer, drop
unhelpful tasks, or resample them. If the full round yields no pairs, it records
`ok=false, status=no_preference_pairs`, saves the complete candidates and
coverage, and cannot be consumed by DPO.

## Production use

The input RL bundle is prepared once from the admitted train data. The SFT run
must be a successful actual launch with a saved complete LoRA artifact
inventory and passed independent reload evidence. Both source checks are
performed again after collection, including detection of added files. A clean
committed source checkout is required for production.

```bash
PYTHONPATH=src .venv-train/bin/python -m posttrainlab collect-preferences \
  --config configs/qwen35_2b_preferences.json \
  --bundle runs/rl_train/rl_manifest.json \
  --sft-run runs/sft/training_run.json \
  --sft-reload runs/sft/reload_verification.json \
  --run-dir runs/preferences
```

Add `--check-only` to validate source/configuration/data identities without
loading a model, starting Docker, sampling, or creating output. Even this mode
requires a new output path; an existing directory is always rejected. It does
not certify that GPU memory or Docker will be available at execution time.

The experiment runner can schedule this stage, DPO training, independent DPO
reload, greedy dev generation, and isolated dev evaluation. GRPO and DPO remain
separate branches; their labels do not imply one used the other's checkpoint.
The `max_length` for DPO must cover the complete preference prompt and
completion budgets. The consumer rejects over-budget pairs instead of silently
truncating the sampled sequence.

## Bundle layout and audit trail

A completed output directory contains exactly these six files:

| File | Content |
| --- | --- |
| `preference_manifest.json` | Self-hashed identity, configuration, SFT/reload source, policy, costs, complete coverage and file inventory |
| `source_rl_manifest.json` | Exact copied source RL manifest bytes, including admission, source/license/attribution, train verifier hashes, and unconsumed held-out metadata |
| `public_tasks.jsonl` | Exact copied public train task bytes; no reference answers or private assertions |
| `candidates.jsonl` | All N × K actual candidates, raw token IDs, decoded text, stopping behavior, sampling cost, binary reward and ledger binding |
| `pairs.jsonl` | Deterministic first-pass/first-fail pairs from informative tasks only |
| `rewards.jsonl` | Append-only hash-chained `VerifiedCodeReward` session, backend preflight and every rollout outcome |

Private train verifier bodies stay in the original RL bundle. The generator
receives only public prompts; `VerifiedCodeReward` alone loads the private
train assertions. Dev/test file contents are not opened. The downstream
preference reader works after the original RL directory is removed, using the
copied public tasks, metadata and reward ledger. It never needs verifier bodies
or test answers.

The manifest's successful production contract includes:

```json
{
  "kind": "frozen_dpo_preference_bundle",
  "schema_version": 1,
  "ok": true,
  "status": "completed",
  "fixture": false,
  "evidence_level": "model_preferences",
  "collection_executed": true,
  "training_executed": false,
  "model_quality_evaluated": false,
  "fixed_sft_policy": true,
  "seed_search": false,
  "train_only": true,
  "split": "train",
  "dev_content_consumed": false,
  "test_content_consumed": false,
  "artifact_inputs_unchanged": true
}
```

`task_count`, `task_ids`, `candidate_count`, and `pair_count` are top-level
fields. `coverage` preserves each task's ordered candidate IDs, positive and
negative counts, reason, and selected pair ID. `coverage_counts` includes
`paired`, `all_passed` and `all_failed`, including explicit zero counts.

`initial_sft_adapter` appears both at the top level and within `policy`; the
reader requires equality. It contains the complete saved artifact inventory,
SFT report hash, template hash, training method, and independent reload
identity. The shared `checked_sft_source` function validates exactly the same
metadata for collection, DPO initialization, and DPO reference selection.

Each pair contains `pair_id`, `task_id`, `task_family`, `split`, `prompt`,
`prompt_input_ids`, `chosen`, `rejected`, `chosen_input_ids`,
`rejected_input_ids`, `chosen_candidate_id`, `rejected_candidate_id`,
`chosen_reward=1.0`, and `rejected_reward=0.0`. Completion IDs retain precisely
the generated tokens. They are not recovered by re-tokenizing text. This also
preserves sequences for which decode and encode are not inverse operations.

## Failure semantics

Syntax errors, failed assertions, candidate runtime errors and candidate
resource-limit failures are model outcomes and receive reward zero under the
existing verifier protocol. Docker/preflight/verifier/cleanup/identity
failures are unavailable rewards. They invalidate the entire collection and
are never converted to zero or used as rejected samples.

If collection fails after creating its output directory, the collector writes
`status=invalid`, the exception, observed reward summary, completed candidate
count, and any generated-but-unrewarded candidates. It then raises the error.
There is no resume or automatic retry under the same run directory. A fresh
run is a new experiment and must retain its own identity and declared seed.

Before, during and after collection, the collector checks the frozen config,
RL source files, SFT artifact and reload inputs, plus the relevant verifier
and sampling implementation. Complete artifact inventories are revalidated
at the end. A change to a source file, an added adapter file, a replaced
ledger or a modified assertion invalidates the run.

## Pure-Python consumer API

```python
from posttrainlab.preferences import load_preference_bundle

manifest, pairs, tracked_files = load_preference_bundle(
    "runs/preferences/preference_manifest.json"
)
```

This path requires only the Python standard library. It verifies self hashes,
the exact file inventory, the full frozen train task coverage and order, the
fixed SFT identity, the full-vocabulary production profile, token and text
hashes, token budgets and EOS termination, every reward hash-chain event,
candidate-to-reward bindings, deterministic pair selection, same-reward
coverage and cost totals. It rejects incomplete, changed or fixture evidence
by default. A consumer must recheck the returned file hashes after its work;
DPO additionally validates the actual current SFT/reload artifacts and loaded
tokenizer before optimization.

Hashes establish local reproducibility and tamper evidence. They are not
third-party signatures proving that a report's author actually executed the
recorded code. Execution evidence comes from the committed implementation,
independent reload checks and the recorded real backend run. A complete
adversarial rewrite of all records is outside a local self-hash guarantee.

## Explicit CPU software acceptance

`collect_fixture_preferences` is a separate API requiring a saved local base,
actual SFT result, and passed independent CPU SFT reload. It cannot manufacture
a production SFT launch report or label its output as real model evidence.
The canonical `scripts/smoke_dpo.py` creates a tiny random model, performs real
SFT, independently reloads it, samples it with a fixed seed, scores in Docker,
and performs actual TRL DPO followed by independent reload.

For this software acceptance only, a tokenizer with two ordinary whole-program
tokens permits fixed sampling support through `fixture_code_token_ids`. The
manifest and ledger retain this restriction under `policy.sampling_support`;
the production reader refuses it. DPO still computes log probabilities over
the complete model vocabulary. This exercises real gradients and artifact
lineage without suggesting that the random tiny model learned general code
generation.

An optional injected sandbox is available solely for explicitly labelled
contract diagnostics where Docker is unavailable. `backend_injected=true`
is preserved in the manifest, session, preflight and reward events. Such a
run demonstrates software plumbing, not isolated candidate execution. The
canonical CI smoke must use real Docker and report that independently.

`tests/test_preferences.py` exercises these data and failure contracts without
importing torch/Transformers or executing candidate code on the host.
