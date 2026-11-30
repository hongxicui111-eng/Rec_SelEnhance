"""Offline regression tests for the real orchestration and repair entry points."""
import contextlib
import copy
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from agent.config import AgentConfig
from agent.core import RecSelfEvolveAgent
from agent.workflow import ExperimentState, EvolutionWorkflow


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'project'
        self.root.mkdir()
        self.source = self.root / 'models.py'
        self.source.write_text('value = 0\n')
        config = AgentConfig(project_root=str(self.root), log_dir=str(Path(self.temp.name) / 'logs'),
                             smoke_epochs=0, agent_runtime='legacy')
        self.agent = RecSelfEvolveAgent(config)
        # These unit scenarios mock training; real data checks have separate
        # subprocess and prerequisite regression coverage.
        self.agent.adapter.data_input_protocol = None
        self.agent._phase_preflight_check = Mock(return_value={'status': 'PASS'})
        self.agent._check_llm_health = Mock()
        self.agent._phase_surprise_analysis = Mock(return_value=None)
        self.agent._print_final_report = Mock()
        self.agent._max_code_fix_rounds = 3
        # A harmless module needs no third-party packages or model assets.
        self.agent.struct_applier._validate_all_modified_files = Mock(
            return_value={'all_passed': True, 'errors': [], 'results': {}})

    def result(self, config, score=0.8, status='SUCCESS', **extra):
        return {'status': status, 'effective_config': copy.deepcopy(config),
                'metrics': {'NDCG@5': score, 'NDCG@10': score},
                'error': 'same failure' if status != 'SUCCESS' else '',
                'fixable': status != 'SUCCESS', 'run_id': 'test-run', **extra}

    @staticmethod
    def patch(before, after):
        return {'target_file': 'models.py', 'description': 'test change',
                'edits': [{'search': f'value = {before}', 'replace': f'value = {after}'}]}

    def run_quiet(self, function, *args, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return function(*args, **kwargs)

    def test_parameter_repairs_accumulate_and_become_effective_state(self):
        calls = []
        def train(param_overrides):
            calls.append(copy.deepcopy(param_overrides))
            return self.result(param_overrides, status='SUCCESS' if len(calls) == 3 else 'FAILED')
        self.agent.trainer.run = Mock(side_effect=train)
        self.agent._diagnose_and_propose_fix_with_llm = Mock(side_effect=[
            {'param_changes': {'batch_size': 128}}, {'param_changes': {'lr': 0.0001}},
        ])
        result = self.run_quiet(self.agent._phase_run_verify_fix_retry, 0, {'hidden_size': 64})
        self.assertEqual(result['status'], 'SUCCESS')
        self.assertEqual(calls[-1]['batch_size'], 128)
        self.assertEqual(calls[-1]['lr'], 0.0001)
        self.assertEqual(self.agent.adapter.base_args['batch_size'], 128)
        self.assertEqual(result['fix_attempts'], 2)

    def test_unfixable_after_repair_restores_source_and_configuration(self):
        original = copy.deepcopy(self.agent.adapter.base_args)
        self.agent.trainer.run = Mock(side_effect=lambda param_overrides: self.result(param_overrides, status='FAILED'))
        self.agent._diagnose_and_propose_fix_with_llm = Mock(side_effect=[
            {'structural_changes': [self.patch(0, 1)], 'param_changes': {'lr': 0.0001}},
            {'not_fixable': True},
        ])
        result = self.run_quiet(self.agent._phase_run_verify_fix_retry, 0)
        self.assertEqual(result['stop_reason'], 'not_fixable')
        self.assertEqual(self.source.read_text(), 'value = 0\n')
        self.assertEqual(self.agent.adapter.base_args, original)

    def test_exception_after_repair_restores_transaction(self):
        self.agent.trainer.run = Mock(side_effect=lambda param_overrides: self.result(param_overrides, status='FAILED'))
        self.agent._diagnose_and_propose_fix_with_llm = Mock(side_effect=[
            {'structural_changes': [self.patch(0, 1)]}, RuntimeError('diagnosis unavailable')])
        with self.assertRaisesRegex(RuntimeError, 'diagnosis unavailable'):
            self.run_quiet(self.agent._phase_run_verify_fix_retry, 0)
        self.assertEqual(self.source.read_text(), 'value = 0\n')

    def test_repaired_baseline_rejected_by_metrics_restores_original_state(self):
        original = copy.deepcopy(self.agent.adapter.base_args)
        self.agent.trainer.run = Mock(side_effect=[
            self.result(original, status='FAILED'),
            self.result({**original, 'lr': 0.0001}, score=1.5),
        ])
        self.agent._diagnose_and_propose_fix_with_llm = Mock(return_value={
            'structural_changes': [self.patch(0, 1)], 'param_changes': {'lr': 0.0001}})
        result = self.run_quiet(self.agent.evolve, 1)
        self.assertEqual(result['termination_reason'], 'baseline_failed')
        self.assertEqual(self.source.read_text(), 'value = 0\n')
        self.assertEqual(self.agent.adapter.base_args, original)

    def test_missing_data_blocks_once_before_llm_and_preserves_evidence(self):
        self.agent.adapter.data_input_protocol = 'seqrec_text_v1'
        (self.root / 'run_finetune_full.py').write_text("raise AssertionError('must not execute')\n")
        self.agent._diagnose_and_propose_fix_with_llm = Mock(side_effect=AssertionError('must not guess data paths'))
        result = self.run_quiet(self.agent.evolve, 20)
        self.assertEqual(result['termination_reason'], 'blocked')
        self.assertEqual(result['total_iterations'], 0)
        self.agent._check_llm_health.assert_not_called()
        self.agent._diagnose_and_propose_fix_with_llm.assert_not_called()
        self.assertEqual(self.source.read_text(), 'value = 0\n')
        records = self.agent.journal.records
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]['status'], 'BASELINE_BLOCKED')
        self.assertEqual(records[0]['stop_reason'], 'missing_input_data')
        self.assertTrue(Path(records[0]['log_path']).is_file())
        self.assertTrue(records[0]['diagnostics']['expected_paths']['train'].endswith('Beauty_train.txt'))
        self.assertNotIn('violations', records[0])

    def test_unfixable_baseline_is_not_restarted_by_candidate_budget(self):
        self.agent.trainer.run = Mock(side_effect=lambda param_overrides: self.result(param_overrides, status='FAILED'))
        self.agent._diagnose_and_propose_fix_with_llm = Mock(return_value={'not_fixable': True})
        result = self.run_quiet(self.agent.evolve, 20)
        self.assertEqual(result['termination_reason'], 'baseline_failed')
        self.assertEqual(self.agent.trainer.run.call_count, 1)
        self.assertEqual(self.agent._diagnose_and_propose_fix_with_llm.call_count, 1)
        self.assertEqual(result['failure']['stop_reason'], 'not_fixable')
        self.assertNotIn('violations', result['failure'])

    def test_baseline_remains_best_when_all_candidates_regress(self):
        calls = []
        def train(param_overrides):
            calls.append(self.source.read_text())
            return self.result(param_overrides, score=0.8 if len(calls) == 1 else 0.79)
        self.agent.trainer.run = Mock(side_effect=train)
        self.agent._phase_query_based_analyze_and_propose = Mock(return_value={
            'structural_changes': [self.patch(0, 1)]})
        result = self.run_quiet(self.agent.evolve, 2)
        self.assertEqual(result['best_metrics']['NDCG@5'], 0.8)
        self.assertEqual(result['best_iteration'], -1)
        self.assertEqual(self.source.read_text(), 'value = 0\n')
        self.assertEqual(len(calls), 3)  # no pointless retraining during restore
        observations = self.agent._phase_query_based_analyze_and_propose.call_args_list
        self.assertEqual([call.args[0]['NDCG@5'] for call in observations], [0.8, 0.8])

    def test_best_source_and_full_configuration_survive_next_experiment(self):
        seen = []
        def train(param_overrides):
            seen.append(copy.deepcopy(param_overrides))
            return self.result(param_overrides, score=[0.5, 0.6, 0.55][len(seen) - 1])
        self.agent.trainer.run = Mock(side_effect=train)
        self.agent._phase_query_based_analyze_and_propose = Mock(side_effect=[
            {'structural_changes': [self.patch(0, 1)], 'param_changes': {'lr': 0.0002}},
            {'structural_changes': [self.patch(1, 2)]},
        ])
        result = self.run_quiet(self.agent.evolve, 2)
        self.assertEqual(seen[-1]['lr'], 0.0002)
        self.assertEqual(result['best_metrics']['NDCG@5'], 0.6)
        self.assertEqual(self.source.read_text(), 'value = 1\n')
        self.assertEqual(self.agent.adapter.base_args['lr'], 0.0002)

    def test_failed_candidate_cannot_leave_a_partial_repair(self):
        parent = ExperimentState.capture(self.agent, self.result(self.agent.adapter.base_args), -1)
        self.agent.trainer.run = Mock(side_effect=lambda param_overrides: self.result(param_overrides, status='FAILED'))
        self.agent._diagnose_and_propose_fix_with_llm = Mock(side_effect=[
            {'structural_changes': [self.patch(1, 2)]}, {'not_fixable': True}])
        result = self.run_quiet(EvolutionWorkflow(self.agent).evaluate_candidate,
                                {'structural_changes': [self.patch(0, 1)]}, parent, 0)
        self.assertEqual(result['status'], 'FAILED')
        self.assertEqual(self.source.read_text(), 'value = 0\n')

    def test_test_split_metrics_are_not_accepted(self):
        parent = ExperimentState.capture(self.agent, self.result(self.agent.adapter.base_args), -1)
        self.agent.trainer.run = Mock(side_effect=lambda param_overrides: self.result(
            param_overrides, score=0.99, evaluation_split='test'))
        result = self.run_quiet(EvolutionWorkflow(self.agent).evaluate_candidate,
                                {'structural_changes': [self.patch(0, 1)]}, parent, 0)
        self.assertEqual(result['status'], 'METRIC_REJECTED')
        self.assertEqual(self.source.read_text(), 'value = 0\n')

    def test_proposal_cannot_switch_to_test_data(self):
        parent = ExperimentState.capture(self.agent, self.result(self.agent.adapter.base_args), -1)
        self.agent.trainer.run = Mock(side_effect=AssertionError('must not train on test'))
        result = self.run_quiet(EvolutionWorkflow(self.agent).evaluate_candidate,
                               {'param_changes': {'eval_split': 'test'}}, parent, 0)
        self.assertEqual(result['status'], 'INVALID_PROPOSAL')
        self.agent.trainer.run.assert_not_called()

    def test_smoke_repairs_survive_but_full_training_budget_is_restored(self):
        self.agent.config.smoke_epochs = 1
        parent = ExperimentState.capture(self.agent, self.result(self.agent.adapter.base_args), -1)
        calls = []
        def train(param_overrides):
            calls.append(copy.deepcopy(param_overrides))
            result = self.result(param_overrides, score=0.85)
            if len(calls) == 1:
                result['effective_config']['batch_size'] = 128
                result['applied_overrides'] = {'batch_size': 128}
            return result
        self.agent.trainer.run = Mock(side_effect=train)
        result = self.run_quiet(EvolutionWorkflow(self.agent).evaluate_candidate,
                               {'structural_changes': [self.patch(0, 1)]}, parent, 0)
        self.assertEqual(result['status'], 'SUCCESS')
        self.assertEqual(calls[0]['epochs'], 1)
        self.assertEqual(calls[1]['epochs'], parent.config['epochs'])
        self.assertEqual(calls[1]['batch_size'], 128)

    def test_no_checkpoint_skips_case_analysis_instead_of_using_latest(self):
        self.agent._current_train_result = {'metrics': {'NDCG@5': 0.8}}
        self.agent._find_latest_checkpoint = Mock(side_effect=AssertionError('must not guess'))
        result = RecSelfEvolveAgent._phase_surprise_analysis(self.agent, {'NDCG@5': 0.8})
        self.assertIsNone(result)

    def test_memory_follows_nested_mapping_and_honors_context_budget(self):
        from agent.iterative_memory import IterativeMemory
        nested = self.root / 'data' / 'data_process.py'
        nested.parent.mkdir()
        nested.write_text('value = 1\n' * 500)
        memory = IterativeMemory(str(self.root), str(Path(self.temp.name) / 'memory'),
                                 {'data_process.py': 'data/data_process.py'})
        self.assertEqual(Path(memory._find_source_file('data_process.py')), nested)
        self.assertLessEqual(len(memory.build_smart_source_context(max_total_chars=200)), 200)


if __name__ == '__main__':
    unittest.main()
