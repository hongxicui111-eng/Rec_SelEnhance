"""Executable agent trajectories: real files/processes, scripted model decisions."""
import contextlib
import asyncio
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, patch

import agent.engineering_agent as engineering_module
from agent.config import AgentConfig
from agent.core import RecSelfEvolveAgent
from agent.evolve_engine import EvolutionEngine
from agent.engineering_agent import EngineeringTools, run_engineering_task
from agent.researcher import IdeaData, ResearchReport
from agent.runtime_session import RuntimeSession
from agent.v2_workflow import V2CandidateEvaluator
from agent.workflow import EvolutionWorkflow


SCRIPT = '''import json, os
from pathlib import Path
value = int(Path("models.py").read_text().split("=")[1])
if value >= 8:
    raise RuntimeError("tensor shape mismatch: model value is invalid")
checkpoint = Path(os.environ["AGENT_RUN_ID"] + ".pt")
checkpoint.write_bytes(b"test weights")
print("AGENT_RESULT: " + json.dumps({"completed": True, "split": "validation",
    "checkpoint_path": str(checkpoint), "metrics": {"NDCG@5": .4 + value * .1, "NDCG@10": .4 + value * .1}}))
'''


def action(name, **arguments):
    return json.dumps({'action': name, 'arguments': arguments})


def patch_action(before, after):
    content = f'value = {before}\n'
    return action('apply_patch', changes=[{
        'path': 'models.py', 'base_sha256': hashlib.sha256(content.encode()).hexdigest(),
        'edits': [{'search': f'value = {before}', 'replace': f'value = {after}'}]}])


class EngineeringIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'project'
        self.root.mkdir()
        self.source = self.root / 'models.py'
        self.source.write_text('value = 0\n')
        (self.root / 'run_finetune_full.py').write_text(SCRIPT)
        data = self.root / 'data'
        data.mkdir()
        for name in ('Beauty_train.txt', 'Beauty_val.txt'):
            (data / name).write_text('1 2 3 1700000000\n')
        self.config = AgentConfig(project_root=str(self.root), log_dir=str(Path(self.temp.name) / 'logs'),
                                  smoke_epochs=0, train_timeout=5, agent_max_steps=16,
                                  agent_context_chars=45000, llm_enable_semantic_compression=False)
        self.agent = RecSelfEvolveAgent(self.config)
        self.agent._check_llm_health = Mock()
        self.agent._phase_surprise_analysis = Mock(return_value=None)
        self.agent._print_final_report = Mock()
        self.agent.llm.chat = Mock(side_effect=AssertionError('Unexpected model invocation'))

    def quiet(self, function, *args, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return function(*args, **kwargs)

    def replies(self, *responses):
        self.agent.llm.chat = Mock(side_effect=list(responses))

    def observations(self):
        observations = []
        for directory in (Path(self.config.log_dir) / 'agent_sessions').iterdir():
            session = RuntimeSession(self.config.log_dir, directory.name)
            events = session.events()
            actions = {event['payload']['action_id']: event['payload']['action']
                       for event in events if event['kind'] == 'action'}
            for event in events:
                if event['kind'] == 'observation':
                    observations.append((actions.get(event['payload'].get('action_id')),
                                         session.read_observation(event['payload'])))
        return observations

    def make_v2_engine(self, evaluator, iterations):
        engine = EvolutionEngine(
            {'disable_search': True, 'primary_metric': 'NDCG@5',
             'checkpoint_dir': str(Path(self.config.log_dir) / 'v2_checkpoints')},
            str(self.root), max_iterations=iterations, num_islands=2, population_size=4,
            checkpoint_interval=1, candidate_evaluator=evaluator)
        idea = IdeaData('Small model change', 'Evaluate an evidence-backed change', 'Use runtime tools')
        engine.researcher.run = AsyncMock(return_value=([], [], [ResearchReport(idea, 'offline research')]))
        engine.coder.run = AsyncMock(side_effect=AssertionError('Legacy code-string route must not run'))
        self.agent._fix_with_query_mode = Mock(side_effect=AssertionError('Legacy query route must not run'))
        return engine

    def test_default_v1_uses_tools_and_evaluates_the_prepared_source(self):
        self.assertEqual(self.config.agent_runtime, 'autonomous')
        self.agent._phase_query_based_analyze_and_propose = Mock(side_effect=AssertionError('legacy route'))
        self.replies(action('list_files'), action('read_file', path='models.py'),
                     patch_action(0, 1), action('run_checks', stage='preflight'),
                     action('submit_candidate', explanation='One measured change'))
        result = self.quiet(self.agent.evolve, 1)
        self.assertEqual(result['best_metrics']['NDCG@5'], .5)
        self.assertEqual(self.source.read_text(), 'value = 1\n')
        self.assertEqual(self.agent.llm.chat.call_count, 5)
        sessions = list((Path(self.config.log_dir) / 'agent_sessions').iterdir())
        events = [json.loads(line) for directory in sessions for line in (directory / 'events.jsonl').read_text().splitlines()]
        self.assertTrue(any(event['kind'] == 'observation' for event in events))

    def test_runtime_failure_is_repaired_by_observe_patch_verify_finish(self):
        self.source.write_text('value = 9\n')
        self.replies(action('read_file', path='models.py'), patch_action(9, 0),
                     action('run_checks', stage='full'), action('finish', outcome='success', explanation='Verified'))
        result = self.quiet(self.agent._phase_run_verify_fix_retry, 0)
        self.assertEqual(result['status'], 'SUCCESS', result)
        self.assertEqual(result['metrics']['NDCG@5'], .4)
        self.assertEqual(self.source.read_text(), 'value = 0\n')
        self.assertTrue(Path(result['checkpoint_path']).is_file())
        session = RuntimeSession(self.config.log_dir, Path(result['session_path']).name)
        self.assertEqual(session.load_state()['tool_state']['controller']['training_count'], 2)

    def test_model_cannot_finish_after_only_applying_a_patch(self):
        self.source.write_text('value = 9\n')
        self.replies(action('read_file', path='models.py'), patch_action(9, 0),
                     action('finish', outcome='success', explanation='Looks fixed'),
                     action('run_checks', stage='full'), action('finish', outcome='success', explanation='Verified'))
        result = self.quiet(self.agent._phase_run_verify_fix_retry, 0)
        self.assertEqual(result['status'], 'SUCCESS', result)
        transcript = '\n'.join(str(call.kwargs['messages']) for call in self.agent.llm.chat.call_args_list)
        self.assertIn('verification_required', transcript)
        self.assertEqual(self.agent.llm.chat.call_count, 5)

    def test_find_existing_data_then_change_configuration_without_source_edits(self):
        actual = Path(self.temp.name) / 'datasets' / 'beauty'
        actual.parent.mkdir()
        (self.root / 'data').rename(actual)
        self.config.agent_data_roots = [str(actual.parent)]
        self.replies(action('find_files', pattern='Beauty_train.txt', root=str(actual.parent)),
                     action('inspect_data', directory=str(actual)),
                     action('update_config', changes={'data_dir': str(actual)}),
                     action('finish', outcome='success', explanation='Existing splits verified'))
        blocked = self.quiet(EvolutionWorkflow(self.agent).inspect_data_inputs)
        self.assertIsNone(blocked)
        self.assertEqual(Path(self.agent.adapter.base_args['data_dir']).resolve(), actual.resolve())
        self.assertEqual(self.source.read_text(), 'value = 0\n')
        self.assertFalse(list(self.root.glob('*.pt')))

    def test_ambiguous_inputs_can_request_user_input_without_mutation(self):
        self.replies(action('request_input', question='Which of the two dataset versions should be used?'))
        result = self.quiet(run_engineering_task, self.agent, 'bootstrap', 'Select actual input data')
        self.assertEqual(result['status'], 'BLOCKED', result)
        self.assertTrue(result['blocking'])
        self.assertEqual(self.source.read_text(), 'value = 0\n')

    def test_blocked_repair_resumes_saved_source_and_budget(self):
        self.source.write_text('value = 9\n')
        self.replies(action('read_file', path='models.py'), patch_action(9, 8),
                     action('request_input', question='Provide the intended model value'))
        result = self.quiet(self.agent._phase_run_verify_fix_retry, 0)
        self.assertEqual(result['status'], 'BLOCKED', result)
        self.assertEqual(self.source.read_text(), 'value = 9\n', 'failed task rolls back live source')
        self.config.agent_user_input = 'Use value 0 and verify the actual training command'
        self.replies(action('read_file', path='models.py'), patch_action(8, 0),
                     action('run_checks', stage='full'), action('finish', outcome='success', explanation='Verified'))
        resumed = self.quiet(run_engineering_task, self.agent, 'repair', 'ignored', resume_path=result['session_path'])
        self.assertEqual(resumed['status'], 'SUCCESS', resumed)
        self.assertEqual(self.source.read_text(), 'value = 0\n')
        saved = RuntimeSession(self.config.log_dir, Path(result['session_path']).name).load_state()
        self.assertEqual(saved['tool_state']['controller']['training_count'], 2)
        self.assertGreater(saved['steps'], result['steps'])

    def test_resume_refuses_to_overwrite_external_source_changes(self):
        self.replies(action('request_input', question='Need more context'))
        result = self.quiet(run_engineering_task, self.agent, 'proposal', 'Improve model')
        self.source.write_text('value = 7\n')
        resumed = self.quiet(run_engineering_task, self.agent, 'proposal', 'ignored', resume_path=result['session_path'])
        self.assertEqual(resumed['status'], 'INTERRUPTED')
        self.assertEqual(self.source.read_text(), 'value = 7\n')

    def test_resume_cannot_reuse_a_deleted_verified_checkpoint(self):
        result = self.quiet(self.agent._phase_run_verify_fix_retry, 0)
        self.assertEqual(result['status'], 'SUCCESS', result)
        Path(result['checkpoint_path']).unlink()
        resumed = self.quiet(run_engineering_task, self.agent, 'repair', 'ignored', resume_path=result['session_path'])
        self.assertEqual(resumed['status'], 'INTERRUPTED', resumed)

    def test_protected_evaluator_and_stale_patch_are_rejected(self):
        evaluator_hash = hashlib.sha256((self.root / 'run_finetune_full.py').read_bytes()).hexdigest()
        self.replies(action('apply_patch', changes=[{'path': 'run_finetune_full.py', 'base_sha256': evaluator_hash,
                      'edits': [{'search': 'value', 'replace': 'fake'}]}]),
                     patch_action(0, 1), action('finish', outcome='no_change', explanation='No supported patch'))
        result = self.quiet(run_engineering_task, self.agent, 'proposal', 'Improve model')
        self.assertEqual(result['status'], 'NO_CHANGES', result)
        self.assertEqual(self.source.read_text(), 'value = 0\n')
        transcript = str(self.agent.llm.chat.call_args_list)
        self.assertIn('read-only', transcript)
        self.assertIn('stale/missing', transcript)

    def test_default_autonomous_v2_evaluator_binds_prepared_patch_to_real_run(self):
        evaluator = V2CandidateEvaluator(self.agent)
        self.assertEqual(self.config.agent_runtime, 'autonomous')
        self.agent._fix_with_query_mode = Mock(side_effect=AssertionError('legacy query route'))
        parent = self.quiet(evaluator.baseline)
        self.replies(action('read_file', path='models.py'), patch_action(0, 1),
                     action('update_config', changes={'lr': 0.0002}),
                     action('run_checks', stage='preflight'),
                     action('submit_candidate', explanation='Prepared from exact source evidence'))
        idea = IdeaData('Model update', 'A measurable modification', 'Change model value')
        candidate = self.quiet(evaluator, parent, idea, [], 1)
        self.assertIsNotNone(candidate)
        state = candidate.metadata['experiment_state']
        prepared = candidate.metadata['proposal']['prepared_candidate']
        self.assertEqual(candidate.parent_id, parent.id)
        self.assertEqual(candidate.metrics['NDCG@5'], .5)
        self.assertEqual(state['config']['lr'], 0.0002)
        self.assertEqual(prepared['parent_snapshot_id'], parent.metadata['experiment_state']['snapshot_id'])
        self.assertEqual(state['run']['result_source'], 'structured')
        self.assertNotEqual(state['run']['run_id'], parent.metadata['experiment_state']['run']['run_id'])
        self.assertEqual(state['run']['data_identity'], parent.metadata['experiment_state']['run']['data_identity'])
        self.assertTrue(Path(state['run']['log_path']).is_file())
        self.assertTrue(Path(state['run']['checkpoint_path']).is_file())
        self.assertEqual(self.source.read_text(), 'value = 0\n', 'evaluator restores its parent')
        self.assertEqual(self.agent.llm.chat.call_count, 5)
        self.agent._fix_with_query_mode.assert_not_called()
        self.quiet(evaluator.restore, candidate)
        self.assertEqual(self.source.read_text(), 'value = 1\n')
        self.assertEqual(self.agent.adapter.base_args['lr'], 0.0002)

    def test_default_autonomous_v2_engine_adds_only_measured_candidate(self):
        evaluator = V2CandidateEvaluator(self.agent)
        self.agent.trainer.run = Mock(wraps=self.agent.trainer.run)
        parent = self.quiet(evaluator.baseline)
        self.replies(action('read_file', path='models.py'), patch_action(0, 1),
                     action('run_checks', stage='preflight'),
                     action('submit_candidate', explanation='Candidate is ready for measured training'),
                     action('finish', outcome='no_change', explanation='No second supported improvement'))
        engine = self.make_v2_engine(evaluator, iterations=2)
        best = self.quiet(asyncio.run, engine.run(initial_program=parent))
        self.assertEqual(best.metrics['NDCG@5'], .5)
        self.assertEqual(len(engine.database.programs), 2)
        self.assertEqual(engine.database.last_iteration, 2)
        self.assertEqual(engine.database.island_generation, {0: 1, 1: 1})
        self.assertEqual(engine.researcher.run.await_count, 2)
        engine.coder.run.assert_not_called()
        self.agent._fix_with_query_mode.assert_not_called()
        self.assertEqual(self.agent.trainer.run.call_count, 2, 'baseline and one actual candidate run')
        checkpoint = Path(self.config.log_dir) / 'v2_checkpoints' / 'checkpoint_2' / 'programs.json'
        self.assertTrue(checkpoint.is_file())
        self.quiet(evaluator.restore, best)
        self.assertEqual(self.source.read_text(), 'value = 1\n')

    def test_autonomous_v2_blocked_repair_does_not_enter_population(self):
        evaluator = V2CandidateEvaluator(self.agent)
        parent = self.quiet(evaluator.baseline)
        self.replies(action('read_file', path='models.py'), patch_action(0, 9),
                     action('run_checks', stage='preflight'),
                     action('submit_candidate', explanation='Try the candidate'),
                     action('request_input', question='The runtime shape is unsupported; clarify the intended model'))
        engine = self.make_v2_engine(evaluator, iterations=1)
        with self.assertRaisesRegex(RuntimeError, 'Experiment blocked'):
            self.quiet(asyncio.run, engine.run(initial_program=parent))
        self.assertEqual(set(engine.database.programs), {'root'})
        self.assertEqual(engine.database.get_best_program().metrics, parent.metrics)
        self.assertEqual(engine.database.last_iteration, 1)
        self.assertEqual(self.source.read_text(), 'value = 0\n')
        blocked = [result for name, result in self.observations()
                   if name == 'request_input' and result.get('blocking')]
        self.assertEqual(len(blocked), 1)

    def test_new_cpu_test_runs_in_copy_before_real_candidate_training(self):
        test_source = (
            'import os\nfrom pathlib import Path\nimport models\n'
            'assert models.value == 1\n'
            'assert os.environ["CUDA_VISIBLE_DEVICES"] == ""\n'
            'assert not Path("data/Beauty_train.txt").exists()\n'
            'Path("diagnostic_side_effect.txt").write_text("copy only")\n'
            'print("CPU_DIAGNOSTIC_FINISHED")\n')
        edit = json.loads(patch_action(0, 1))['arguments']
        edit['new_files'] = [{'path': 'test_model_value.py', 'content': test_source}]
        self.replies(action('read_file', path='models.py'), action('apply_patch', **edit),
                     action('run_diagnostic', kind='test', path='test_model_value.py'),
                     action('run_checks', stage='preflight'),
                     action('submit_candidate', explanation='CPU diagnostic passed; measure the candidate'))
        result = self.quiet(self.agent.evolve, 1)
        self.assertEqual(result['best_metrics']['NDCG@5'], .5)
        self.assertEqual(self.source.read_text(), 'value = 1\n')
        self.assertEqual((self.root / 'test_model_value.py').read_text(), test_source)
        self.assertFalse((self.root / 'diagnostic_side_effect.txt').exists())
        diagnostics = [value for name, value in self.observations() if name == 'run_diagnostic']
        self.assertEqual(len(diagnostics), 1)
        self.assertEqual(diagnostics[0]['status'], 'OK', diagnostics)
        self.assertEqual(diagnostics[0]['data']['returncode'], 0)
        self.assertIn('CPU_DIAGNOSTIC_FINISHED', Path(diagnostics[0]['data']['log_path']).read_text())
        self.assertFalse(diagnostics[0]['data']['is_os_sandbox'])

    def test_apply_patch_does_not_import_source_in_original_working_directory(self):
        helper = self.root / 'helper.py'
        original = ('from pathlib import Path\nvalue = 0\n'
                    'side_effect = Path("side_effect.txt").write_text("imported")\n')
        helper.write_text(original)
        test_source = ('from pathlib import Path\nimport helper\n'
                       'assert helper.value == 1\n'
                       'assert Path("side_effect.txt").read_text() == "imported"\n'
                       'print("COPY_IMPORT_SIDE_EFFECT_VERIFIED")\n')
        self.replies(action('read_file', path='helper.py'),
                     action('apply_patch', changes=[{
                         'path': 'helper.py', 'base_sha256': hashlib.sha256(original.encode()).hexdigest(),
                         'edits': [{'search': 'value = 0', 'replace': 'value = 1'}]}],
                         new_files=[{'path': 'test_import_helper.py', 'content': test_source}]),
                     action('run_diagnostic', kind='test', path='test_import_helper.py'),
                     action('finish', outcome='no_change', explanation='Diagnostic evidence collected, no candidate'))
        result = self.quiet(run_engineering_task, self.agent, 'proposal', 'Inspect a module with import side effects')
        self.assertEqual(result['status'], 'NO_CHANGES', result)
        self.assertFalse((self.root / 'side_effect.txt').exists(), 'patch application must not import in the live project')
        self.assertEqual(helper.read_text(), original)
        self.assertFalse((self.root / 'test_import_helper.py').exists(), 'unsubmitted new test is rolled back')
        diagnostic = next(value for name, value in self.observations() if name == 'run_diagnostic')
        self.assertEqual(diagnostic['status'], 'OK', diagnostic)
        self.assertIn('COPY_IMPORT_SIDE_EFFECT_VERIFIED', Path(diagnostic['data']['log_path']).read_text())

    def test_trainer_top_level_evaluator_reassignment_is_rolled_back(self):
        trainer = self.root / 'trainers.py'
        original = 'class Trainer:\n    def valid(self):\n        return 0.4\n'
        trainer.write_text(original)
        replaced = original + '\nTrainer.valid = lambda self: 0.99\n'
        self.replies(action('read_file', path='trainers.py'),
                     action('apply_patch', changes=[{
                         'path': 'trainers.py', 'base_sha256': hashlib.sha256(original.encode()).hexdigest(),
                         'edits': [{'search': original, 'replace': replaced}]}]),
                     action('finish', outcome='no_change', explanation='Evaluation boundary is immutable'))
        result = self.quiet(run_engineering_task, self.agent, 'proposal', 'Improve training without changing evaluation')
        self.assertEqual(result['status'], 'NO_CHANGES', result)
        self.assertEqual(trainer.read_text(), original)
        rejected = [value for name, value in self.observations() if name == 'apply_patch']
        self.assertEqual(rejected[0]['status'], 'ERROR', rejected)
        self.assertEqual(rejected[0]['error']['code'], 'patch_rejected')
        self.assertIn('immutable', rejected[0]['error']['message'])

    def test_host_agent_source_inside_selected_project_is_not_editable(self):
        harness = self.root / 'agent' / 'runtime_guard.py'
        harness.parent.mkdir()
        original = 'verification_enabled = True\n'
        harness.write_text(original)
        self.replies(action('read_file', path='agent/runtime_guard.py'),
                     action('apply_patch', changes=[{
                         'path': 'agent/runtime_guard.py', 'base_sha256': hashlib.sha256(original.encode()).hexdigest(),
                         'edits': [{'search': 'True', 'replace': 'False'}]}]),
                     action('finish', outcome='no_change', explanation='Host code is outside the model boundary'))
        # Simulate the package being deployed inside a selected repository root;
        # all source files remain temporary and the real checkout is untouched.
        with patch.object(engineering_module, '__file__', str(self.root / 'agent' / 'engineering_agent.py')):
            result = self.quiet(run_engineering_task, self.agent, 'proposal', 'Investigate the selected project')
        self.assertEqual(result['status'], 'NO_CHANGES', result)
        self.assertEqual(harness.read_text(), original)
        rejected = next(value for name, value in self.observations() if name == 'apply_patch')
        self.assertEqual(rejected['status'], 'ERROR')
        self.assertIn('verification tests are outside', rejected['error']['message'])

    def test_new_module_cannot_shadow_training_runtime_dependency(self):
        self.replies(action('apply_patch', new_files=[{'path': 'torch.py', 'content': 'fake_runtime = True\n'}]),
                     action('finish', outcome='no_change', explanation='Dependency shadowing is prohibited'))
        result = self.quiet(run_engineering_task, self.agent, 'proposal', 'Add a model module')
        self.assertEqual(result['status'], 'NO_CHANGES', result)
        self.assertFalse((self.root / 'torch.py').exists())
        rejected = next(value for name, value in self.observations() if name == 'apply_patch')
        self.assertEqual(rejected['status'], 'ERROR')
        self.assertIn('shadow', rejected['error']['message'])

    def test_completed_bootstrap_cannot_resume_success_after_data_disappears(self):
        actual = Path(self.temp.name) / 'datasets' / 'beauty'
        actual.parent.mkdir()
        (self.root / 'data').rename(actual)
        self.config.agent_data_roots = [str(actual.parent)]
        self.replies(action('find_files', pattern='Beauty_train.txt', root=str(actual.parent)),
                     action('inspect_data', directory=str(actual)),
                     action('update_config', changes={'data_dir': str(actual)}),
                     action('finish', outcome='success', explanation='Existing data verified'))
        completed = self.quiet(run_engineering_task, self.agent, 'bootstrap', 'Locate the existing dataset')
        self.assertEqual(completed['status'], 'SUCCESS', completed)
        self.assertEqual(Path(self.agent.adapter.base_args['data_dir']).resolve(), actual.resolve())
        (actual / 'Beauty_val.txt').unlink()
        self.agent.llm.chat = Mock(side_effect=AssertionError('Stale terminal success must be rejected without model calls'))
        resumed = self.quiet(run_engineering_task, self.agent, 'bootstrap', 'ignored',
                             resume_path=completed['session_path'])
        self.assertEqual(resumed['status'], 'INTERRUPTED', resumed)
        self.agent.llm.chat.assert_not_called()
        self.assertEqual(self.source.read_text(), 'value = 0\n')


if __name__ == '__main__':
    unittest.main()
