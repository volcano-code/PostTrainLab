"""GRPO persistence contracts; tensors and fresh workers are exercised by the CPU smoke."""

from __future__ import annotations

import copy
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from posttrainlab.provenance import canonical_sha256, file_sha256
from posttrainlab.reload import (
    _CAPTURE_SOURCE, _preflight, _validate_grpo_lineage, _worker, artifact_inventory, bind_reload_probe,
    validate_fixture_grpo_reload_evidence, validate_grpo_reload_evidence,
    verify_fixture_grpo_reload, verify_grpo_reload,
)
from tests.test_grpo import config


class GRPOReloadTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.model = self.root / 'model'
        self.model.mkdir()
        self.probe = self.root / 'reload_probe'
        self.probe.mkdir()
        self.config = config()
        self.fingerprints = {'base_model.model.layer.lora_A.default.weight': 'f' * 64}
        (self.model / 'adapter_config.json').write_text(json.dumps({
            'peft_type': 'LORA', 'base_model_name_or_path': self.config['model']['id'],
            'revision': self.config['model']['revision'],
        }))
        (self.model / 'adapter_model.safetensors').write_bytes(b'contract-only adapter; never loaded')
        (self.probe / 'logits.safetensors').write_bytes(b'contract-only logits; never loaded')
        identity = {'model': self.config['model'], 'config_sha256': canonical_sha256(self.config),
                    'code_revision': 'b' * 40, 'rl_bundle_id': '5' * 64,
                    'rl_bundle_sha256': '6' * 64, 'initial_sft_adapter': None}
        self.rollout = {
            'task_id': 'train-used', 'prompt_tokens': 3, 'completion_tokens': 1,
            'completion_token_ids': [4], 'active_loss_tokens': 1,
            'source_sequence_sha256': canonical_sha256([1, 2, 3, 4]),
            'prefix_plus_next_token_sha256': canonical_sha256([1, 2, 3, 4]),
        }
        self.rollout['rollout_id'] = canonical_sha256({'run_identity': canonical_sha256(identity), **self.rollout})
        self.losses = [{'before_optimizer_step': 1, 'rollout_ids': [self.rollout['rollout_id']]}]
        self.metadata = {
            'schema_version': 1, 'kind': 'grpo_reload_probe', 'evidence_level': 'real_data_grpo',
            'capture_source': _CAPTURE_SOURCE, 'capture_process_id': 123,
            'capture_process_instance': '1' * 32, 'model': self.config['model'],
            'config_sha256': canonical_sha256(self.config), 'chat_template_sha256': 'c' * 64,
            'enable_thinking': False, 'test_data_consumed': False,
            'context_policy': 'first_min(sequence_length_minus_one,256)_consumed_rollout_tokens',
            'runtime': {'device': 'cpu', 'dtype': 'float32', 'attention_implementation': 'sdpa',
                        'hub_kernels': False, 'use_cache': False, 'logits_to_keep': 1,
                        'autocast_bfloat16': False, 'float32_matmul_precision': 'highest'},
            'trainable_parameter_sha256': self.fingerprints,
            'trainable_parameter_identity': canonical_sha256(self.fingerprints),
            'trainable_parameter_metadata': {
                name: {'shape': [2, 2], 'dtype': 'torch.float32'} for name in self.fingerprints
            },
            'probes': [{'tensor_key': 'probe_0', 'sample_id': 'train-used', 'split': 'train',
                        'input_ids': [1, 2, 3], 'attention_mask': [1, 1, 1],
                        'source_sequence_length': 4, 'target_token_id': 4,
                        'vocab_size': 8, 'logit_token_ids': [0, 4, 7],
                        'rollout_id': self.rollout['rollout_id'],
                        'source_sequence_sha256': self.rollout['source_sequence_sha256']}],
        }
        files = artifact_inventory(self.model)
        self.trained = {
            'kind': 'grpo_training', 'status': 'completed', 'training_executed': True,
            'evidence_level': 'real_data_grpo', 'global_step': 2,
            'identity': identity, 'run_identity': canonical_sha256(identity),
            'initial_sft_adapter': None,
            'config': self.config, 'config_sha256': canonical_sha256(self.config),
            'model': {**self.config['model'], 'injected_fixture': False,
                      'hub_kernels': False, 'attention_implementation': 'sdpa'},
            'model_artifact_sha256': files, 'model_artifact_identity': canonical_sha256(files),
            'chat_template_sha256': 'c' * 64, 'test_data_consumed': False,
            'consumed_ids': {'train': ['train-used']}, 'cost': {'trained_task_exposures': {'train-used': 8}},
            'trainable_parameters': {'tensor_names': list(self.fingerprints), 'after_sha256': self.fingerprints},
            'environment_versions': {'torch': 'recorded-test-version'},
        }
        self.run = {
            'kind': 'grpo_launch', 'ok': True, 'status': 'completed', 'training_executed': True,
            'check_only': False, 'trainer_result': self.trained,
            'identity': identity, 'run_identity': canonical_sha256(identity),
        }
        self.path = self.root / 'training_run.json'
        self.persist()

    def persist(self):
        for name, rows in (('rollouts.jsonl', [self.rollout]), ('loss_forwards.jsonl', self.losses),
                           ('rewards.jsonl', [{'contract_only': True}])):
            (self.root / name).write_text(''.join(json.dumps(row) + '\n' for row in rows))
        self.trained['evidence_sha256'] = {
            name: file_sha256(self.root / name) for name in ('rollouts.jsonl', 'loss_forwards.jsonl', 'rewards.jsonl')
        }
        (self.probe / 'inputs.json').write_text(json.dumps(self.metadata))
        files = artifact_inventory(self.probe)
        probes = self.metadata['probes']
        descriptor = {
            'schema_version': 1, 'kind': 'grpo_reload_probe', 'capture_source': _CAPTURE_SOURCE,
            'files': files, 'files_sha256': canonical_sha256(files),
            'config_sha256': self.trained['config_sha256'],
            'trainable_parameter_identity': canonical_sha256(self.fingerprints),
            'probe_count': len(probes), 'input_tokens': sum(len(p['input_ids']) for p in probes),
            'selected_logits': sum(len(p['logit_token_ids']) for p in probes), 'test_data_consumed': False,
        }
        self.trained['reload_probe'] = bind_reload_probe(descriptor, self.trained['model_artifact_identity'])
        (self.root / 'grpo_result.json').write_text(json.dumps(self.trained))
        self.path.write_text(json.dumps(self.run))

    def report(self):
        return {
            'schema_version': 1, 'kind': 'grpo_reload_verification', 'ok': True, 'status': 'passed',
            'evidence_level': 'real_data_grpo', 'errors': [], 'model_quality_evaluated': False,
            'test_data_consumed': False, 'independent_process': True, 'numerical_match': True,
            'trainable_parameter_bytes_match': True, 'artifact_inputs_unchanged': True,
            'code_revision': 'b' * 40, 'training_report_sha256': file_sha256(self.path),
            'model_artifact_identity': self.trained['model_artifact_identity'],
            'probe_binding_sha256': self.trained['reload_probe']['binding_sha256'],
            'trainable_parameter_identity': self.metadata['trainable_parameter_identity'],
            'model': self.config['model'], 'runtime': self.metadata['runtime'],
            'tolerances': {'rtol': 1e-5, 'atol': 1e-6},
            'environment_versions': self.trained['environment_versions'],
            'capture_process_id': 123, 'capture_process_instance': '1' * 32,
            'verification_process_id': 456, 'verification_process_instance': '2' * 32,
            'max_absolute_error': 0.0, 'max_relative_error': 0.0,
            'comparison': [{'sample_id': 'train-used', 'split': 'train', 'input_tokens': 3,
                            'selected_logits': 3, 'tolerance_violations': 0,
                            'max_absolute_error': 0.0, 'max_relative_error': 0.0}],
        }

    def test_preflight_binds_actual_consumed_rollouts_without_reading_corpora(self):
        plan = _preflight(self.path, 'cpu', 'float32', training_kind='grpo')
        self.assertEqual(plan['metadata'], self.metadata)
        self.assertTrue(all(self.root / name in plan['tracked']
                            for name in ('grpo_result.json', 'rollouts.jsonl', 'loss_forwards.jsonl', 'rewards.jsonl')))
        self.assertFalse((self.root / 'train.jsonl').exists())
        self.assertFalse((self.root / 'test.jsonl').exists())

    def test_sft_grpo_and_fixture_evidence_cannot_be_interchanged(self):
        for field, value in (('kind', 'sft_launch'), ('check_only', True), ('training_executed', False)):
            original = copy.deepcopy(self.run[field])
            self.run[field] = value
            self.persist()
            with self.assertRaises(ValueError):
                _preflight(self.path, 'cpu', 'float32', training_kind='grpo')
            self.run[field] = original
        self.trained['evidence_level'] = 'software_fixture'
        self.persist()
        with self.assertRaises(ValueError):
            _preflight(self.path, 'cpu', 'float32', training_kind='grpo')

    def test_generated_but_never_consumed_rollout_is_rejected(self):
        self.losses = [{'before_optimizer_step': 1, 'rollout_ids': ['e' * 64]}]
        self.persist()
        with self.assertRaisesRegex(ValueError, 'policy-loss forward'):
            _preflight(self.path, 'cpu', 'float32', training_kind='grpo')

    def test_consumed_ids_must_match_recorded_policy_loss_exposures(self):
        self.trained['cost']['trained_task_exposures'] = {'another-task': 8}
        self.persist()
        with self.assertRaisesRegex(ValueError, 'exposure'):
            _preflight(self.path, 'cpu', 'float32', training_kind='grpo')

    def test_launch_and_trainer_lineage_must_agree_even_when_each_self_hash_is_valid(self):
        original = copy.deepcopy(self.run['identity'])
        for field, value in (('code_revision', 'd' * 40), ('rl_bundle_id', 'd' * 64),
                             ('rl_bundle_sha256', 'd' * 64), ('initial_sft_adapter', {'sha256': 'd' * 64})):
            self.run['identity'] = {**original, field: value}
            self.run['run_identity'] = canonical_sha256(self.run['identity'])
            self.persist()
            with self.assertRaisesRegex(ValueError, 'launch and trainer lineage'):
                _preflight(self.path, 'cpu', 'float32', training_kind='grpo')

    def test_initial_adapter_top_level_and_nested_identity_cannot_disagree(self):
        self.trained['initial_sft_adapter'] = {'sha256': 'd' * 64}
        self.persist()
        with self.assertRaisesRegex(ValueError, 'trainer lineage'):
            _preflight(self.path, 'cpu', 'float32', training_kind='grpo')

    def test_sft_lineage_binds_its_adapter_inventory_and_original_reload(self):
        files = {'adapter_config.json': 'd' * 64, 'adapter_model.safetensors': 'e' * 64}
        initial = {
            'sha256': canonical_sha256(files), 'files': files, 'sft_run_sha256': 'f' * 64,
            'reload_verification': {'model_artifact_identity': canonical_sha256(files),
                                    'reload_report_sha256': 'a' * 64, 'training_report_sha256': 'f' * 64,
                                    'probe_binding_sha256': 'b' * 64, 'trainable_parameter_identity': 'c' * 64},
        }
        self.trained['initial_sft_adapter'] = copy.deepcopy(initial)
        self.trained['identity']['initial_sft_adapter'] = copy.deepcopy(initial)
        self.trained['run_identity'] = canonical_sha256(self.trained['identity'])
        _validate_grpo_lineage(self.trained)
        for field in ('model_artifact_identity', 'training_report_sha256'):
            altered = copy.deepcopy(initial)
            altered['reload_verification'][field] = '9' * 64
            self.trained['initial_sft_adapter'] = altered
            self.trained['identity']['initial_sft_adapter'] = altered
            self.trained['run_identity'] = canonical_sha256(self.trained['identity'])
            with self.assertRaisesRegex(ValueError, 'adapter/reload identity'):
                _validate_grpo_lineage(self.trained)

    def test_altered_rollout_record_and_unbound_sequence_are_rejected(self):
        for field, value in (('source_sequence_sha256', 'e' * 64), ('active_loss_tokens', 0),
                             ('task_id', 'not-the-probe'), ('prompt_tokens', 4)):
            original = self.rollout[field]
            self.rollout[field] = value
            self.persist()
            with self.assertRaisesRegex(ValueError, 'original active rollout'):
                _preflight(self.path, 'cpu', 'float32', training_kind='grpo')
            self.rollout[field] = original

    def test_final_parameter_fingerprints_must_match_the_probe(self):
        self.trained['trainable_parameters']['after_sha256'] = {'other-parameter': 'd' * 64}
        self.persist()
        with self.assertRaisesRegex(ValueError, 'final optimizer'):
            _preflight(self.path, 'cpu', 'float32', training_kind='grpo')

    def test_changed_probe_prefix_fails_even_after_rebinding_all_probe_hashes(self):
        for field, replacement in (('input_ids', [3, 2, 1]), ('target_token_id', 7)):
            original = copy.deepcopy(self.metadata['probes'][0][field])
            self.metadata['probes'][0][field] = replacement
            self.persist()
            with self.assertRaisesRegex(ValueError, 'original active rollout'):
                _preflight(self.path, 'cpu', 'float32', training_kind='grpo')
            self.metadata['probes'][0][field] = original

    def test_evidence_hash_tampering_and_complete_model_inventory_are_checked(self):
        (self.root / 'loss_forwards.jsonl').write_text('{}\n')
        with self.assertRaisesRegex(ValueError, 'evidence bytes changed'):
            _preflight(self.path, 'cpu', 'float32', training_kind='grpo')
        self.persist()
        (self.model / 'added.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'inventory'):
            _preflight(self.path, 'cpu', 'float32', training_kind='grpo')

    def test_grpo_public_api_selects_fresh_grpo_worker(self):
        output = self.root / 'new-report.json'
        def child(command, **kwargs):
            self.assertEqual(command[1:4], ['-m', 'posttrainlab.reload', '--worker'])
            self.assertEqual(command[command.index('--training-kind') + 1], 'grpo')
            self.assertEqual(kwargs['env']['USE_HUB_KERNELS'], 'NO')
            output.write_text(json.dumps({'ok': True}))
            return subprocess.CompletedProcess(command, 0, stdout='', stderr='')
        with patch('posttrainlab.reload.subprocess.run', side_effect=child):
            self.assertTrue(verify_grpo_reload(self.path, output, device='cpu', dtype='float32')['ok'])

    def test_added_rollout_bytes_invalidate_apparent_worker_success(self):
        def compare(*args):
            (self.root / 'rollouts.jsonl').write_text('{}\n')
            return {'numerical_match': True}
        with patch('posttrainlab.cli.code_checkout', return_value=('b' * 40, False)), \
                patch('posttrainlab.reload._load_and_compare', side_effect=compare):
            result = _worker(self.path, self.root / 'invalidated.json', 'cpu', 'float32', None, 'grpo')
        self.assertFalse(result['ok'])
        self.assertEqual(result['status'], 'invalidated')
        self.assertFalse(result['artifact_inputs_unchanged'])

    def test_downstream_binds_all_current_grpo_artifacts_and_rejects_wrong_kind(self):
        path = self.root / 'verification.json'
        path.write_text(json.dumps(self.report()))
        identity, tracked = validate_grpo_reload_evidence(self.path, path)
        self.assertEqual(identity['model_artifact_identity'], self.trained['model_artifact_identity'])
        self.assertIn(self.root / 'loss_forwards.jsonl', tracked)
        for field, value in (('kind', 'sft_reload_verification'), ('evidence_level', 'software_fixture'),
                             ('verification_process_instance', '1' * 32), ('comparison', [])):
            report = self.report()
            report[field] = value
            path.write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                validate_grpo_reload_evidence(self.path, path)

    def test_fixture_wrappers_require_explicit_fixture_evidence(self):
        with self.assertRaisesRegex(ValueError, 'explicit software_fixture'):
            verify_fixture_grpo_reload(self.path, self.root, self.root / 'result.json', evidence_level='real_data_grpo')
        with self.assertRaisesRegex(ValueError, 'explicit software_fixture'):
            validate_fixture_grpo_reload_evidence(self.path, self.root, self.root / 'result.json', evidence_level='real_data_grpo')


if __name__ == '__main__':
    unittest.main()
