"""Autonomous engineering tasks, with verified tools and transactional completion.

The model chooses tools. Tools, not model prose, determine whether a task is
complete. Source edits use the existing atomic applier; training uses the same
experiment controller in both V1 and V2.
"""
import ast
import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from .autonomous_loop import AutonomousLoop
from .experiment_controller import ExperimentController
from .runtime_session import RuntimeSession
from .runtime_tools import RuntimeInspectionTools


def source_digest(agent):
    files = agent.struct_applier._managed_files()
    values = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()}
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def tool_schema(name, description, properties=None, required=(), mutating=False):
    return {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties or {},
                           "required": list(required), "additionalProperties": False},
            "mutating": mutating}


class EngineeringTools:
    """One tool surface for observation, editing, diagnostics and verification."""

    def __init__(self, agent, session, mode, manifest, initial_result=None):
        self.agent, self.session, self.mode, self.manifest = agent, session, mode, manifest
        self.root = Path(agent.config.project_root).resolve()
        self.session_dir = Path(session.directory)
        initial_config = manifest["initial_config"]
        self.controller = ExperimentController(
            agent, self.session_dir, mode, initial_config=initial_config,
            training_budget=agent.config.agent_training_budget,
            time_budget_seconds=agent.config.agent_time_budget_seconds,
            expected_data_identity=(initial_result or {}).get("data_identity"),
        )
        roots = [Path(value).expanduser().resolve() for value in agent.config.agent_data_roots]
        data_dir = initial_config.get("data_dir")
        if data_dir:
            cwd = Path(agent.adapter.build_train_invocation()["cwd"])
            roots.append((cwd / data_dir).resolve())
        self.data_roots = list(dict.fromkeys(roots))
        self.inspection = RuntimeInspectionTools(
            str(self.root), data_roots=[str(p) for p in self.data_roots],
            log_roots=[str(Path(agent.config.log_dir).resolve()), str(agent.trainer.log_dir.resolve()), str(self.session_dir)],
            max_output_chars=agent.config.code_query_max_chars_per_result,
            command_timeout=agent.config.agent_diagnostic_timeout,
            blocked_read_globs=("*_test.txt",),
            artifact_dir=str(self.session_dir / 'diagnostics'),
        )
        self.read_evidence = {}
        self.notes = {}
        self.patches = []
        self.workspace_checkpoint = manifest["base_snapshot"]
        self.preflight_revision = None
        self.protected_files = {
            "utils.py", "datasets.py", "surprise_eval.py", "error_case_extractor.py",
            Path(agent.adapter.script_name).name,
        }
        self.protected_symbols = self._evaluation_symbols()

    def describe(self):
        tools = [item for item in self.inspection.describe() if item["name"] != "inspect_data"]
        edit_schema = {"type": "object", "properties": {
            "search": {"type": "string", "minLength": 1}, "replace": {"type": "string"}},
            "required": ["search", "replace"], "additionalProperties": False}
        change_schema = {"type": "object", "properties": {
            "path": {"type": "string", "minLength": 1},
            "base_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
            "edits": {"type": "array", "minItems": 1, "items": edit_schema}},
            "required": ["path", "base_sha256", "edits"], "additionalProperties": False}
        addition_schema = {"type": "object", "properties": {
            "path": {"type": "string", "minLength": 1}, "content": {"type": "string", "minLength": 1}},
            "required": ["path", "content"], "additionalProperties": False}
        tools.extend([
            tool_schema("inspect_data", "Inspect actual train/validation files; never infer existence from code.",
                        {"directory": {"type": "string"}}),
            tool_schema("update_config", "Change actual training configuration. Dataset identity and evaluation rules remain fixed.",
                        {"changes": {"type": "object"}, "evidence_refs": {"type": "array"}}, ["changes"], True),
            tool_schema("apply_patch", "Atomically edit Python source previously read at its current SHA256. "
                        "changes=[{path,base_sha256,edits:[{search,replace}]}]. "
                        "new_files=[{path,content}] may add model modules or test_*.py. Evaluator/data code is protected.",
                        {"changes": {"type": "array", "items": change_schema},
                         "new_files": {"type": "array", "items": addition_schema}}, mutating=True),
            tool_schema("run_checks", "Execute preflight, smoke, or full training. Only a verified full run can finish a repair.",
                        {"stage": {"type": "string", "enum": ["preflight", "smoke", "full"]}}, ["stage"], True),
            tool_schema("update_notes", "Keep hypotheses and next steps separate from observed facts.",
                        {"notes": {"type": "object"}}, ["notes"], True),
            tool_schema("submit_candidate", "Submit prepared source/config to the experiment controller after current preflight passes.",
                        {"explanation": {"type": "string"}}, ["explanation"], True),
            tool_schema("request_input", "Stop with a precise missing prerequisite or ambiguity; no invented paths or data.",
                        {"question": {"type": "string"}, "evidence_refs": {"type": "array"}}, ["question"]),
            tool_schema("finish", "Finish only when tool-verified conditions hold; a patch alone is not success.",
                        {"outcome": {"type": "string", "enum": ["success", "no_change", "failed"]},
                         "explanation": {"type": "string"}}, ["outcome", "explanation"]),
        ])
        if self.mode == 'bootstrap':
            tools = [item for item in tools if item['name'] not in {'apply_patch', 'run_checks', 'submit_candidate'}]
        elif self.mode == 'proposal':
            for item in tools:
                if item['name'] == 'run_checks':
                    item['parameters']['properties']['stage']['enum'] = ['preflight']
                    item['description'] = 'Check the current candidate before submission; GPU training is owned by the outer experiment controller.'
        else:
            tools = [item for item in tools if item['name'] != 'submit_candidate']
        return tools

    @staticmethod
    def error(code, message):
        return {"status": "ERROR", "error": {"code": code, "message": message}, "retryable": True}

    def _path(self, value):
        if not isinstance(value, str) or not value:
            raise ValueError("A nonempty relative project path is required")
        candidate = (self.root / value).resolve()
        if not candidate.is_relative_to(self.root) or candidate.suffix != ".py":
            raise ValueError("Only project Python source may be edited")
        harness_root = Path(__file__).resolve().parent.parent
        if (candidate.is_relative_to(harness_root / 'agent')
                or candidate.is_relative_to(harness_root / 'tests')
                or candidate in (harness_root / 'run_evolve.py', harness_root / 'run_evolve_v2.py')):
            raise ValueError('The runtime and its verification tests are outside the model editing boundary')
        model_root = Path(self.agent.adapter.build_train_invocation()['cwd']).resolve()
        if not candidate.is_relative_to(model_root):
            raise ValueError('Edits must stay within the actual model working directory')
        if candidate.name in self.protected_files:
            raise ValueError(f"Evaluator/input protocol is read-only: {value}")
        relative = candidate.relative_to(self.root)
        if any(part.startswith('.') or part in {'data', 'output', 'logs', 'checkpoints', 'venv', '__pycache__'}
               for part in relative.parts[:-1]):
            raise ValueError("Data, outputs, logs and environments are not writable source")
        return candidate

    def _evaluation_symbols(self):
        """Protect metrics and the evaluation branch inside the mixed trainer."""
        protected = {}
        train_methods = {'_DNS', '_random_neg_sampling', '_CL_Gentle', 'cross_entropy', 'bpr_loss', 'info_nce_loss'}
        for path in (self.root / 'trainers.py', self.root / 'Recmodel' / 'trainers.py'):
            if not path.is_file():
                continue
            source = path.read_text(encoding='utf-8')
            try:
                tree = ast.parse(source)
            except SyntaxError as exc:
                # A broken trusted evaluator must still be inspectable. Until
                # its boundary can be parsed, keep that file frozen and let the
                # agent report/request maintenance instead of crashing startup.
                protected[str(path.relative_to(self.root))] = {
                    'unparseable_evaluator_sha256': hashlib.sha256(source.encode()).hexdigest(),
                    'error': f'{exc.msg} at line {exc.lineno}'}
                continue
            # Freeze the entire module except explicitly writable training
            # bodies. Comparing only evaluator methods misses top-level method
            # reassignment and import-shadowing changes.
            for cls in (node for node in tree.body if isinstance(node, ast.ClassDef)):
                for node in cls.body:
                    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        continue
                    if node.name in train_methods:
                        node.body = [ast.Pass()]
                    if node.name == 'iteration':
                        for branch in ast.walk(node):
                            if isinstance(branch, ast.If) and isinstance(branch.test, ast.Name) and branch.test.id == 'train':
                                branch.body = [ast.Pass()]
            protected[str(path.relative_to(self.root))] = ast.dump(tree, include_attributes=False)
        return protected

    def _apply_patch(self, arguments):
        if self.mode == 'bootstrap':
            return self.error('bootstrap_read_only', 'Resolve data/configuration; do not modify source to invent inputs.')
        changes, additions = arguments.get('changes', []), arguments.get('new_files', [])
        if not isinstance(changes, list) or not isinstance(additions, list) or not (changes or additions):
            return self.error('invalid_patch', 'Provide nonempty changes or new_files arrays')
        normalized, new_files, touched = [], [], set()
        try:
            for change in changes:
                path = self._path(change['path'])
                if str(path) in touched:
                    raise ValueError('Put all edits for one file into one change')
                touched.add(str(path))
                current_hash = hashlib.sha256(path.read_bytes()).hexdigest()
                evidence = self.read_evidence.get(str(path), {})
                if change.get('base_sha256') != current_hash or evidence.get('hash') != current_hash:
                    raise ValueError(f'Read the current source before editing {change["path"]}; stale/missing SHA256')
                edits = change.get('edits')
                if not isinstance(edits, list) or not edits:
                    raise ValueError('edits must be a nonempty array')
                for edit in edits:
                    search = edit.get('search')
                    if not isinstance(search, str) or not search or not isinstance(edit.get('replace'), str):
                        raise ValueError('Each edit needs nonempty search and a replacement string')
                    if not any(search in text for text in evidence.get('chunks', [])):
                        raise ValueError('SEARCH must be present verbatim in a source range already read')
                normalized.append({'target_file': str(path.relative_to(self.root)), 'edits': edits,
                                   'description': 'Autonomous evidence-backed edit'})
            for entry in additions:
                path = self._path(entry['path'])
                reserved = set(getattr(sys, 'stdlib_module_names', ())) | {
                    'torch', 'numpy', 'scipy', 'pandas', 'json', 'os', 'sys', 'pathlib',
                    'openai', 'requests', 'sitecustomize', 'usercustomize', 'builtins', 'importlib'}
                if path.stem in reserved:
                    raise ValueError('New model files may not shadow runtime/standard/dependency modules')
                if path.exists() or str(path) in touched:
                    raise ValueError('new_files must not replace an existing file')
                touched.add(str(path))
                content = entry['content']
                if not isinstance(content, str) or not content.strip():
                    raise ValueError('New Python files require nonempty source')
                ast.parse(content, filename=str(path))
                new_files.append((path, content))
        except (KeyError, TypeError, ValueError, OSError, SyntaxError) as exc:
            return self.error('invalid_patch', str(exc))

        checkpoint = self.agent.struct_applier.create_checkpoint()
        try:
            for path, content in new_files:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding='utf-8')
            # Applying source is not an execution tool. Imports and tests run
            # only through the bounded diagnostic copy or experiment controller.
            applied = (self.agent.struct_applier.apply_structural_changes(normalized, execute_validation=False)
                       if normalized else {'status': 'SUCCESS'})
            if applied.get('status') != 'SUCCESS':
                raise ValueError(applied.get('error') or applied.get('rollback_reason') or 'Patch validation failed')
            if self._evaluation_symbols() != self.protected_symbols:
                raise ValueError('Evaluation functions/branches are immutable during model evolution')
            self.controller.invalidate()
            self.preflight_revision = None
            self.patches.extend(normalized)
            self.patches.extend({'target_file': str(p.relative_to(self.root)), 'new_file': True} for p, _ in new_files)
            self.read_evidence = {key: value for key, value in self.read_evidence.items() if key not in touched}
            self.workspace_checkpoint = self.agent.struct_applier.create_checkpoint()
            return {'status': 'OK', 'data': {'patch_status': 'APPLIED', 'files': sorted(touched),
                                           'revision': self.controller.revision()}, 'retryable': False}
        except Exception as exc:
            restored = self.agent.struct_applier.restore_checkpoint(checkpoint)
            if not restored.get('ok'):
                raise RuntimeError(f'Patch rollback failed: {restored}') from exc
            return self.error('patch_rejected', str(exc))

    def _terminal(self, arguments):
        outcome = arguments.get('outcome')
        if outcome == 'failed':
            return {'terminal': True, 'status': 'FAILED', 'stop_reason': 'agent_reported_failure',
                    'explanation': arguments.get('explanation', '')}
        if outcome == 'no_change' and self.mode == 'proposal':
            return {'terminal': True, 'status': 'NO_CHANGES', 'stop_reason': 'no_supported_improvement'}
        if outcome != 'success':
            return self.error('invalid_finish', 'Use success, failed, or proposal-mode no_change')
        if self.mode == 'bootstrap':
            checked = self.controller.inspect_data()
            if not checked.get('ok'):
                return self.error('inputs_unverified', 'Required data inputs have not been verified')
            return {'terminal': True, 'status': 'SUCCESS', 'stop_reason': 'data_verified',
                    'effective_config': copy.deepcopy(self.controller.config)}
        if self.mode == 'proposal':
            return self.error('use_submit_candidate', 'Submit the prepared candidate; do not claim measured improvement')
        verification = self.controller.verification_status()
        if not verification.get('ok'):
            return self.error('verification_required', 'Run full checks on the current revision/configuration before finishing')
        verified = copy.deepcopy(self.controller.last_verified_result)
        if not verified or verified.get('status') != 'SUCCESS':
            return self.error('verification_required', 'There is no successful measured run')
        return {'terminal': True, 'status': 'SUCCESS', 'stop_reason': 'verified', 'run_result': verified,
                'effective_config': copy.deepcopy(self.controller.config)}

    def _submit(self, arguments):
        if self.mode != 'proposal':
            return self.error('wrong_mode', 'Candidate submission is only available in proposal tasks')
        if self.preflight_revision != self.controller.revision():
            return self.error('preflight_required', 'Run preflight on the current candidate before submitting')
        if (source_digest(self.agent) == self.manifest['base_source_hash']
                and self.controller.config == self.manifest['initial_config']):
            return self.error('no_changes', 'No source or configuration changes exist; use finish(no_change)')
        snapshot = self.agent.struct_applier.create_checkpoint()
        config = copy.deepcopy(self.controller.config)
        delta = {key: value for key, value in config.items() if self.manifest['initial_config'].get(key) != value}
        return {'terminal': True, 'status': 'PROPOSAL_READY', 'stop_reason': 'candidate_preflight_passed',
                'proposal': {'prepared_candidate': {
                    'snapshot_id': snapshot, 'parent_snapshot_id': self.manifest.get('parent_snapshot_id'),
                    'effective_config': config, 'source_hash': source_digest(self.agent),
                    'session_id': self.session.session_id},
                    'param_changes': delta, 'structural_changes': copy.deepcopy(self.patches),
                    'explanation': arguments.get('explanation', '')}}

    def remaining_seconds(self):
        return max(0.0, self.controller.deadline - time.time())

    def execute(self, action, arguments):
        remaining = self.remaining_seconds()
        if remaining <= 0:
            return {'terminal': True, 'status': 'BLOCKED', 'blocking': True,
                    'stop_reason': 'time_budget_exhausted', 'required_action': 'Start a new explicitly budgeted task'}
        original_timeout = self.inspection.command_timeout
        self.inspection.command_timeout = min(original_timeout, remaining)
        try:
            return self._execute(action, arguments)
        finally:
            self.inspection.command_timeout = original_timeout

    def _execute(self, action, arguments):
        if not isinstance(arguments, dict):
            return self.error('invalid_arguments', 'Tool arguments must be an object')
        if action == 'inspect_data':
            directory = arguments.get('directory')
            if directory:
                path = Path(directory).expanduser()
                path = (self.root / path).resolve()
                if not any(path.is_relative_to(root) for root in [self.root, *self.data_roots]):
                    return self.error('outside_data_roots', 'Data must be inside the project or an explicit --data-root')
                directory = str(path)
            return self.controller.inspect_data(directory)
        if action == 'update_config':
            changes = arguments.get('changes')
            if not isinstance(changes, dict):
                return self.error('invalid_config', 'changes must be an object')
            if self.mode == 'bootstrap' and set(changes) - {'data_dir'}:
                return self.error('bootstrap_scope', 'Bootstrap can only choose a verified data directory')
            if 'data_dir' in changes:
                if not isinstance(changes['data_dir'], str) or not changes['data_dir'].strip():
                    return self.error('invalid_config', 'data_dir must name a nonempty directory')
                inspection = self.execute('inspect_data', {'directory': changes['data_dir']})
                if not inspection.get('ok'):
                    return inspection
                changes = {**changes, 'data_dir': str((self.root / Path(changes['data_dir']).expanduser()).resolve())}
            result = self.controller.update_config(changes, arguments.get('evidence_refs'))
            if result.get('ok'):
                self.preflight_revision = None
            return result
        if action == 'apply_patch':
            return self._apply_patch(arguments)
        if action == 'submit_candidate':
            return self._submit(arguments)
        if action == 'run_checks':
            stage = arguments.get('stage')
            if self.mode == 'bootstrap':
                return self.error('bootstrap_scope', 'Use inspect_data; bootstrap does not train models')
            if self.mode == 'proposal' and stage != 'preflight':
                return self.error('submit_before_training', 'Use CPU diagnostics/preflight, then submit_candidate for budgeted training')
            result = self.controller.evaluate(stage)
            if stage == 'preflight' and result.get('status') in ('PASS', 'SUCCESS'):
                self.preflight_revision = self.controller.revision()
            if result.get('blocking'):
                # The agent may collect more evidence/request input, but cannot
                # turn a blocked training result into a successful finish.
                result['terminal'] = False
            return result
        if action == 'update_notes':
            if not isinstance(arguments.get('notes'), dict):
                return self.error('invalid_notes', 'notes must be an object')
            self.notes = copy.deepcopy(arguments['notes'])
            return {'status': 'OK', 'data': {'notes': self.notes}}
        if action == 'request_input':
            question = arguments.get('question')
            if not isinstance(question, str) or not question.strip():
                return self.error('missing_question', 'Specify the exact input or prerequisite that is missing')
            return {'terminal': True, 'status': 'BLOCKED', 'blocking': True,
                    'stop_reason': 'agent_requested_input', 'required_action': question,
                    'run_result': copy.deepcopy(self.controller.last_result)}
        if action == 'finish':
            return self._terminal(arguments)
        if action in ('read_file', 'search_code', 'get_outline'):
            path = str(arguments.get('path', ''))
            if Path(path).name.endswith('_test.txt'):
                return self.error('heldout_data', 'Held-out test content cannot guide automatic evolution')
        result = self.inspection.execute(action, arguments)
        if action == 'read_file' and result.get('status') == 'OK':
            data = result.get('data', {})
            path = (self.root / arguments.get('path', '')).resolve()
            if path.is_file() and path.suffix == '.py' and path.is_relative_to(self.root):
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                text = data.get('content', data.get('text', ''))
                previous = self.read_evidence.get(str(path), {})
                chunks = previous.get('chunks', []) if previous.get('hash') == digest else []
                self.read_evidence[str(path)] = {'hash': digest, 'chunks': (chunks + [text])[-8:]}
                data['file_sha256'] = digest
        return result

    def export_state(self):
        return {'controller': self.controller.export_state(), 'workspace_checkpoint': self.workspace_checkpoint,
                'source_hash': source_digest(self.agent), 'read_evidence': self.read_evidence,
                'notes': self.notes, 'patches': self.patches, 'preflight_revision': self.preflight_revision}

    def import_state(self, state):
        if source_digest(self.agent) != state.get('source_hash'):
            return {'ok': False, 'error': 'Source changed outside the saved engineering task'}
        restored = self.controller.import_state(state.get('controller', {}))
        if not restored.get('ok'):
            return restored
        if (state.get('controller', {}).get('last_verified_revision')
                and not self.controller.verification_status().get('ok')):
            return {'ok': False, 'error': 'Previously successful verification is no longer valid'}
        previous = self.session.load_state().get('result') or {}
        if (self.mode == 'bootstrap' and previous.get('status') == 'SUCCESS'
                and not self.controller.inspect_data().get('ok')):
            return {'ok': False, 'error': 'Previously located input files are no longer valid'}
        if (previous.get('status') == 'PROPOSAL_READY'
                and state.get('preflight_revision') != self.controller.revision()):
            return {'ok': False, 'error': 'Previously submitted candidate requires fresh verification'}
        self.workspace_checkpoint = state['workspace_checkpoint']
        self.read_evidence = state.get('read_evidence', {})
        self.notes = state.get('notes', {})
        self.patches = state.get('patches', [])
        self.preflight_revision = state.get('preflight_revision')
        return {'ok': True}


def run_engineering_task(agent, mode, task, *, initial_result=None, initial_config=None,
                         parent=None, resume_path=None, autostart=False, task_context=None):
    """Run/resume a bounded task; failed tasks leave the original source intact."""
    initial_result = initial_result or {}
    initial_config = copy.deepcopy(initial_config or agent.adapter.base_args)
    if resume_path:
        directory = Path(resume_path).expanduser().resolve()
        if directory.parent.name != 'agent_sessions':
            directory = Path(agent.config.log_dir).resolve() / 'agent_sessions' / str(resume_path)
        manifest = json.loads((directory / 'task.json').read_text(encoding='utf-8'))
        if Path(manifest['project_root']).resolve() != Path(agent.config.project_root).resolve():
            raise ValueError('Cannot resume an engineering task in a different project')
        agent.struct_applier._snapshot_dir = Path(manifest['snapshot_store']).resolve()
        agent.struct_applier._log_dir = agent.struct_applier._snapshot_dir.parent
        mode, task = manifest['mode'], manifest['task']
        session = RuntimeSession(str(directory.parent.parent), session_id=directory.name)
        saved = session.load_state()
        state = saved.get('tool_state', {})
        current = source_digest(agent)
        if current not in (manifest['base_source_hash'], state.get('source_hash')):
            return {'status': 'INTERRUPTED', 'stop_reason': 'workspace_changed', 'session_path': str(directory),
                    'error': 'Project changed since this task; source was not overwritten'}
        if state.get('workspace_checkpoint'):
            restored = agent.struct_applier.restore_checkpoint(state['workspace_checkpoint'])
            if not restored.get('ok'):
                raise RuntimeError(f'Cannot restore saved task source: {restored}')
        initial_result = manifest.get('initial_result', {})
    else:
        session = RuntimeSession(agent.config.log_dir)
        directory = Path(session.directory)
        manifest = {
            'version': 1, 'project_root': str(Path(agent.config.project_root).resolve()),
            'mode': mode, 'task': task, 'base_source_hash': source_digest(agent),
            'base_snapshot': agent.struct_applier.create_checkpoint(),
            'snapshot_store': str(agent.struct_applier._snapshot_dir.resolve()),
            'initial_config': initial_config, 'parent_snapshot_id': parent.snapshot_id if parent else None,
            'initial_result': {key: value for key, value in initial_result.items() if key not in ('log', 'raw_output')},
            'domain_context_path': session.write_artifact('domain_context', task_context or {}),
        }
        directory.mkdir(parents=True, exist_ok=True)
        RuntimeSession._atomic_write(directory / 'task.json', manifest)
    tools = None
    result = None
    try:
        tools = EngineeringTools(agent, session, mode, manifest, initial_result)
        if resume_path and saved.get('fast_terminal'):
            if tools.controller.verification_status().get('ok'):
                result = copy.deepcopy(saved['fast_terminal'])
                return result
            return {'status': 'INTERRUPTED', 'stop_reason': 'verification_changed',
                    'error': 'Saved training result no longer matches source/data/checkpoint',
                    'session_path': str(directory)}
        if autostart and not resume_path:
            check = tools.controller.evaluate('preflight')
            session.observe(check)
            if check.get('status') in ('PASS', 'SUCCESS'):
                check = tools.controller.evaluate('full')
                session.observe(check)
            initial_result = check
            manifest['initial_result'] = {key: value for key, value in check.items() if key not in ('log', 'raw_output')}
            RuntimeSession._atomic_write(directory / 'task.json', manifest)
            if check.get('status') == 'SUCCESS':
                result = {**check, 'status': 'SUCCESS', 'session_id': session.session_id,
                          'session_path': str(directory), 'stop_reason': 'verified', 'verified_terminal': True}
                session.observe({'terminal': True, **result})
                session.save_state({'tool_state': tools.export_state(), 'fast_terminal': result})
                agent.journal.record({'iteration': agent.current_iteration, 'status': 'ENGINEERING_TASK',
                                      'task_mode': mode, 'session_id': session.session_id,
                                      'session_path': str(directory), 'outcome': 'SUCCESS', 'stop_reason': 'verified'})
                return result
        initial = manifest['initial_result']
        initial_evidence = session.write_artifact('initial_run', initial)
        brief_result = {key: initial.get(key) for key in (
            'status', 'error_category', 'stop_reason', 'blocking', 'required_action', 'returncode', 'cwd', 'log_path', 'run_id')}
        if initial.get('error'):
            brief_result['error_excerpt'] = str(initial['error'])[:2000]
        brief_result['full_evidence_path'] = initial_evidence
        max_chars = min(agent.config.agent_context_chars, max(1024, int(
            agent.config.llm_max_context_tokens * agent.config.llm_prompt_safety_ratio)
            - agent.config.llm_max_tokens) * 3 - 512)
        loop = AutonomousLoop(agent.llm, session, tools, max_steps=agent.config.agent_max_steps,
                              max_prompt_chars=max_chars, temperature=agent.config.coder_temperature,
                              max_output_tokens=min(agent.config.llm_max_tokens, 8192))
        result = loop.run(task, context={
            'session_identity': {'project_root': manifest['project_root']},
            'facts': {'initial_config': manifest['initial_config'], 'initial_run': brief_result,
                      'domain_context_path': manifest.get('domain_context_path'),
                      'allowed_data_roots': [str(p) for p in tools.data_roots],
                      'protected_source_files': sorted(tools.protected_files),
                      'training_budget': agent.config.agent_training_budget,
                      'experiment_journal': str(agent.journal.file_path.resolve()),
                      'recent_experiments': [{key: entry.get(key) for key in (
                          'iteration', 'status', 'metrics', 'stop_reason', 'required_action', 'session_path')}
                          for entry in agent.journal.get_latest(n=4)]},
            'user_input': agent.config.agent_user_input,
        }, mode=mode, resume=bool(resume_path))
        if result.get('status') == 'SUCCESS':
            if mode == 'repair':
                result = {**(result.get('run_result') or {}), **result}
                result.pop('run_result', None)
            agent.adapter.base_args = copy.deepcopy(tools.controller.config)
        agent.journal.record({'iteration': agent.current_iteration, 'status': 'ENGINEERING_TASK',
                              'task_mode': mode, 'session_id': session.session_id,
                              'session_path': str(directory), 'outcome': result.get('status'),
                              'stop_reason': result.get('stop_reason'),
                              'required_action': result.get('required_action')})
        return result
    finally:
        if mode == 'proposal' or not result or result.get('status') != 'SUCCESS':
            restored = agent.struct_applier.restore_checkpoint(manifest['base_snapshot'])
            agent.adapter.base_args = copy.deepcopy(manifest['initial_config'])
            if not restored.get('ok'):
                raise RuntimeError(f'Engineering task rollback failed: {restored}')


def run_autonomous_training(agent, iteration, param_overrides=None, phase_name='baseline', **unused):
    """Train once, then let the engineering agent investigate failures with tools."""
    config = {**agent.adapter.base_args, **(param_overrides or {})}
    initial = getattr(agent, '_current_train_result', {})
    result = run_engineering_task(
        agent, 'repair',
        f"完成 {phase_name} 的训练验证。先依据真实错误调查根因，可读文件、执行CPU诊断、修改配置或模型源码。"
        "修改后必须对当前源码和配置运行full检查才能成功。不可更改评估规则、数据划分、seed或伪造数据。"
        "缺外部依赖时request_input；无证据时先查工具，不要猜路径。",
        initial_result=initial, initial_config=config, autostart=True,
    )
    result.setdefault('error', result.get('required_action') or result.get('explanation') or result.get('stop_reason', ''))
    result.setdefault('fixable', False)
    result.setdefault('blocking', result.get('status') in ('BLOCKED', 'INTERRUPTED'))
    result.setdefault('effective_config', config)
    return result


def propose_with_tools(agent, parent, research=None):
    """Prepare a real, preflight-checked candidate while leaving its parent intact."""
    context = {
        'metrics': parent.metrics, 'research': research,
        'case_analysis': agent._last_case_analysis,
        'strategy': agent.current_strategy,
    }
    task = ("提出并实现一个可检验的推荐模型改进。使用工具调查源码和调用关系，先提出假设并记录notes；"
            "修改要有原文/hash证据，诊断和preflight通过后submit_candidate。"
            "这里不运行完整训练，不自行声称指标提高；训练和选择由实验控制器负责。"
            "父版本指标、研究计划和案例分析在facts.domain_context_path，按需用read_json读取。")
    return run_engineering_task(agent, 'proposal', task, initial_result=parent.run,
                                initial_config=parent.config, parent=parent, task_context=context)


def recover_data_configuration(agent, blocked_result):
    """Search only explicit data roots, never guess a missing external dataset."""
    roots = agent.config.agent_data_roots
    if not roots:
        return blocked_result
    task = ("当前声明的数据文件不存在。只在明确授权的数据目录中使用find_files/list_files/inspect_data查证。"
            "数据格式是物品序列加最后的时间戳，不能生成、分割或改写数据，不能修改源码。"
            "存在唯一完整的正确数据集时update_config(data_dir)，然后finish(success)；"
            "找不到或存在不同版本无法确定时request_input列出证据。\n"
            + json.dumps({'expected': blocked_result.get('diagnostics'), 'data_roots': roots}, ensure_ascii=False))
    result = run_engineering_task(agent, 'bootstrap', task, initial_result=blocked_result)
    if result.get('status') == 'SUCCESS':
        return None
    return {**blocked_result, **result, 'blocking': True,
            'error': result.get('required_action') or result.get('error') or blocked_result.get('error')}
