"""All LLM roles honor the configured context window and generated-token cap."""

import asyncio
import contextlib
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.coder import CoderAgent
from agent.config import AgentConfig
from agent.core import RecSelfEvolveAgent
from agent.evolve_engine import EvolutionEngine
from agent.llm_client import LLMClient
from agent.researcher import ResearcherAgent
from run_evolve_v2 import parse_args, build_config, build_engine_config


def mock_api(client):
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="valid response"))])
    create = Mock(return_value=response)
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return create, response


class RoleBudgetTests(unittest.TestCase):
    def assert_budget(self, client, window, ratio, output):
        self.assertEqual(client.max_context_tokens, window)
        self.assertEqual(client.prompt_safety_ratio, ratio)
        self.assertEqual(client.max_output_tokens, output)

    def test_role_constructor_defaults_remain_compatible(self):
        for role in (ResearcherAgent(), CoderAgent()):
            self.assert_budget(role.llm_client, 32768, 0.75, None)

    def test_role_fixed_request_sizes_are_capped_at_the_client(self):
        for role_class in (ResearcherAgent, CoderAgent):
            role = role_class(max_context_tokens=4096, prompt_safety_ratio=0.5, max_output_tokens=256)
            self.assert_budget(role.llm_client, 4096, 0.5, 256)
            create, _ = mock_api(role.llm_client)
            for requested in (1500, 2000, 100):
                with self.subTest(role=role_class.__name__, requested=requested), \
                        contextlib.redirect_stdout(io.StringIO()):
                    output = asyncio.run(role.llm_client.async_chat("task", max_tokens=requested))
                self.assertEqual(output, "valid response")
                self.assertEqual(create.call_args.kwargs["max_tokens"], min(requested, 256))

    def test_v2_engine_uses_resolved_configuration_instead_of_role_defaults(self):
        args = parse_args(["--llm-context-tokens", "8192", "--llm-max-tokens", "1024"])
        config = build_config(args)
        config.llm_max_context_tokens = 12288
        config.llm_prompt_safety_ratio = 0.6
        config.llm_model = "resolved-service-model"
        engine = EvolutionEngine(build_engine_config(args, config), "/unused")
        for role in (engine.researcher, engine.coder):
            self.assert_budget(role.llm_client, 12288, 0.6, 1024)
            self.assertEqual(role.llm_client.model, "resolved-service-model")
        implicit = EvolutionEngine(build_engine_config(args), "/unused")
        self.assert_budget(implicit.researcher.llm_client, 8192, 0.75, 1024)

    def test_core_multirole_clients_share_the_actual_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = AgentConfig(project_root=str(root), log_dir=str(root / "logs"),
                                 enable_multi_role_workflow=True, llm_compression_enable_cache=False,
                                 llm_max_context_tokens=8192, llm_prompt_safety_ratio=0.6,
                                 llm_max_tokens=512)
            with patch.object(RecSelfEvolveAgent, "_setup_logging"):
                agent = RecSelfEvolveAgent(config)
            for client in (agent.llm, agent._researcher_agent.llm_client,
                           agent._coder_agent.llm_client, agent._debugger_llm):
                self.assert_budget(client, 8192, 0.6, 512)

    def test_context_retry_never_increases_a_small_output_cap(self):
        client = LLMClient("http://example.invalid/v1", max_output_tokens=128)
        create, response = mock_api(client)
        create.side_effect = [RuntimeError("maximum context length exceeded"), response]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(client.chat([{"role": "user", "content": "task"}], max_tokens=2000), "valid response")
        self.assertEqual([call.kwargs["max_tokens"] for call in create.call_args_list], [128, 128])

    def test_mixed_chinese_token_estimate_is_conservative(self):
        client = LLMClient("http://example.invalid/v1")
        self.assertEqual(client._estimate_tokens(""), 0)
        self.assertEqual(client._estimate_tokens("abc"), 1)
        self.assertEqual(client._estimate_tokens("abcd中文"), 6)
        self.assertEqual(client._estimate_tokens("中文" * 1000), 4000)


if __name__ == "__main__":
    unittest.main()
