import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from answer_demo.generation import read_json, write_new
from answer_demo.generation_gateway import (
    BASE_URL,
    BREAKER_FAILURE_THRESHOLD,
    MODEL,
    PROVIDER,
    CircuitBreakerOpenError,
    call_gateway,
    call_llm,
    close_pooled_clients,
    reserve_gateway_attempt,
    reset_circuit_breakers,
    resolve_provider_config,
    validate_gateway_response,
    validate_llm_response,
)


class GatewayTests(unittest.TestCase):
    def test_end_turn_preserves_raw_and_rejects_truncation(self):
        raw = read_json("answer_demo/tests/fixtures/gateway-response.json")
        before = copy.deepcopy(raw)
        config = read_json("answer_demo/config/generation.json")
        _, accounting = validate_gateway_response(raw, {"max_tokens": 512}, config)
        self.assertEqual(raw, before)
        self.assertEqual(accounting["finish_reason"], "end_turn")
        raw["choices"][0]["finish_reason"] = "length"
        with self.assertRaises(ValueError):
            validate_gateway_response(raw, {"max_tokens": 512}, config)

    def test_prior_reservations_and_interruption_block_reuse(self):
        config = {**read_json("answer_demo/config/generation.json"), "prior_reserved_usd": .3}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "attempts").mkdir()
            write_new(root / "manifest.json", {"call_ids": ["one", "two"]})
            with self.assertRaises(ValueError):
                reserve_gateway_attempt(root, "one", {}, {**config, "total_authorized_usd": .4})
            reserve_gateway_attempt(root, "one", {}, config)
            with self.assertRaises(FileExistsError):
                reserve_gateway_attempt(root, "one", {}, config)

    def test_actual_sdk_routing_and_single_attempt(self):
        import portkey_ai

        factory = portkey_ai.Portkey
        received = []
        def handler(request):
            received.append(request)
            return httpx.Response(500, json={"error": {"message": "test"}})
        transport = httpx.Client(transport=httpx.MockTransport(handler))
        def client(**kwargs):
            return factory(**kwargs, http_client=transport)
        request = {"model": MODEL, "max_tokens": 10, "messages": [{"role": "user", "content": "test"}]}
        with patch.dict("os.environ", {"PORTKEY_API_KEY": "test"}), patch.object(portkey_ai, "Portkey", client):
            with self.assertRaises(Exception):
                call_gateway(request, "test")
        self.assertEqual(len(received), 1)
        self.assertEqual(str(received[0].url), BASE_URL + "/chat/completions")
        self.assertEqual(received[0].headers["x-portkey-provider"], PROVIDER)
        self.assertEqual(json.loads(received[0].content), request)


class ProviderAbstractionTests(unittest.TestCase):
    def test_resolve_provider_config_env_variants(self):
        portkey_cfg = resolve_provider_config(env={"PORTKEY_API_KEY": "pk-test"})
        self.assertEqual(portkey_cfg["backend"], "portkey")
        self.assertEqual(portkey_cfg["model"], MODEL)
        self.assertEqual(portkey_cfg["api_key"], "pk-test")

        openai_cfg = resolve_provider_config(env={"ICR_LLM_BACKEND": "openai", "OPENAI_API_KEY": "sk-test"})
        self.assertEqual(openai_cfg["backend"], "openai")
        self.assertEqual(openai_cfg["base_url"], "https://api.openai.com/v1")
        self.assertEqual(openai_cfg["model"], "gpt-4o-mini")

        local_cfg = resolve_provider_config(env={"ICR_LLM_BACKEND": "local"})
        self.assertEqual(local_cfg["backend"], "local")
        self.assertEqual(local_cfg["model"], "Qwen/Qwen3-8B")
        self.assertFalse(local_cfg["enable_thinking"])
        self.assertEqual(local_cfg["pricing"]["output_usd_per_million"], 0.0)

        with self.assertRaises(ValueError):
            resolve_provider_config(env={"ICR_LLM_BACKEND": "invalid"})

    def test_call_llm_portkey_openai_and_local_single_attempt(self):
        config = read_json("answer_demo/config/generation.json")

        # 1. Portkey backend
        received_pk = []
        def pk_handler(req):
            received_pk.append(req)
            return httpx.Response(200, json={
                "model": MODEL,
                "choices": [{"finish_reason": "end_turn", "message": {"content": '{"claims":[],"gaps":["none"]}'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            })
        pk_client = httpx.Client(transport=httpx.MockTransport(pk_handler))
        pk_resp = call_llm(
            {"model": MODEL, "max_tokens": 100, "messages": [{"role": "user", "content": "hi"}]},
            "call-pk",
            provider_config={"backend": "portkey", "api_key": "pk-secret"},
            http_client=pk_client,
        )
        self.assertEqual(len(received_pk), 1)
        self.assertEqual(received_pk[0].headers["x-portkey-provider"], PROVIDER)
        _, pk_acc = validate_llm_response(pk_resp, {"max_tokens": 100, "model": MODEL}, config, {"backend": "portkey"})
        self.assertEqual(pk_acc["backend"], "portkey")

        # 2. Standard OpenAI backend (single attempt on 500 error)
        received_oai = []
        def oai_err(req):
            received_oai.append(req)
            return httpx.Response(500, json={"error": {"message": "server error"}})
        with self.assertRaises(Exception):
            call_llm(
                {"model": "gpt-4o-mini", "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]},
                "call-oai",
                provider_config={"backend": "openai", "api_key": "sk-test"},
                http_client=httpx.Client(transport=httpx.MockTransport(oai_err)),
            )
        self.assertEqual(len(received_oai), 1)
        self.assertEqual(str(received_oai[0].url), "https://api.openai.com/v1/chat/completions")
        self.assertEqual(received_oai[0].headers["authorization"], "Bearer sk-test")

        # 3. Local Qwen3-8B backend (strips reasoning_effort="none", disables thinking)
        received_local = []
        def local_ok(req):
            received_local.append(req)
            return httpx.Response(200, json={
                "model": "Qwen/Qwen3-8B",
                "choices": [{"finish_reason": "stop", "message": {"content": '{"claims":[],"gaps":["none"]}'}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 12, "total_tokens": 62},
            })
        local_req = {
            "model": "Qwen/Qwen3-8B",
            "max_tokens": 128,
            "reasoning_effort": "none",
            "messages": [{"role": "user", "content": "hi"}],
        }
        local_resp = call_llm(
            local_req,
            "call-local",
            provider_config={"backend": "local", "base_url": "http://127.0.0.1:8000/v1"},
            http_client=httpx.Client(transport=httpx.MockTransport(local_ok)),
        )
        self.assertEqual(len(received_local), 1)
        body = json.loads(received_local[0].content)
        self.assertNotIn("reasoning_effort", body)
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        _, local_acc = validate_llm_response(
            local_resp,
            local_req,
            config,
            provider_config={"backend": "local"},
        )
        self.assertEqual(local_acc["backend"], "local")
        self.assertEqual(local_acc["provider_cost_upper_estimate_usd"], 0.0)

    def test_role_tiered_model_resolution(self):
        base_only = resolve_provider_config(env={"PORTKEY_API_KEY": "pk"})
        self.assertEqual(base_only["role_models"]["planner"], MODEL)
        self.assertEqual(base_only["role_models"]["summarizer"], MODEL)
        self.assertEqual(base_only["read_timeout"], 45.0)
        self.assertEqual(base_only["connect_timeout"], 5.0)
        self.assertEqual(base_only["max_retries"], 2)

        tiered_env = {
            "ICR_LLM_BACKEND": "openai",
            "OPENAI_API_KEY": "sk-1",
            "ICR_LLM_MODEL": "gpt-primary",
            "ICR_LLM_FAST_MODEL": "gpt-fast",
            "ICR_PLANNER_MODEL": "gpt-planner-custom",
        }
        self.assertEqual(resolve_provider_config(env=tiered_env, role="orchestrator")["model"], "gpt-fast")
        self.assertEqual(resolve_provider_config(env=tiered_env, role="planner")["model"], "gpt-planner-custom")
        self.assertEqual(resolve_provider_config(env=tiered_env, role="commentary")["model"], "gpt-fast")
        self.assertEqual(resolve_provider_config(env=tiered_env, role="summarizer")["model"], "gpt-primary")
        self.assertEqual(resolve_provider_config(env=tiered_env, role="repair")["model"], "gpt-primary")

    def test_client_pooling_and_transient_backoff_retries(self):
        import openai as openai_pkg

        close_pooled_clients()
        created = []

        class FakeCompletions:
            def __init__(self, key):
                self.key = key

            def create(self, **kwargs):
                class Raw:
                    def __init__(self, k):
                        self.text = json.dumps({
                            "model": "gpt-4o-mini",
                            "choices": [{"finish_reason": "stop", "message": {"content": f'{{"claims":[],"gaps":["{k}"]}}'}}],
                            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
                        })
                return Raw(self.key)

        class FakeOpenAI:
            def __init__(self, **kwargs):
                created.append(kwargs.get("api_key"))
                comp = FakeCompletions(kwargs.get("api_key"))
                self.chat = type("C", (), {"completions": type("W", (), {"with_raw_response": comp})()})()

        with patch.object(openai_pkg, "OpenAI", FakeOpenAI):
            req = {"model": "gpt-4o-mini", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]}
            call_llm(req, "c1", provider_config={"backend": "openai", "api_key": "sk-pool-a"})
            call_llm(req, "c2", provider_config={"backend": "openai", "api_key": "sk-pool-a"})
            call_llm(req, "c3", provider_config={"backend": "openai", "api_key": "sk-pool-b"})
        close_pooled_clients()
        self.assertEqual(created, ["sk-pool-a", "sk-pool-b"])

        # Retry transient 429 and 503 with exponential backoff, never retrying 500
        attempts = [0]
        sleeps = []

        def flaky_handler(request):
            attempts[0] += 1
            if attempts[0] == 1:
                return httpx.Response(429, json={"error": {"message": "rate limit"}})
            if attempts[0] == 2:
                return httpx.Response(503, json={"error": {"message": "unavailable"}})
            return httpx.Response(200, json={
                "model": "gpt-4o-mini",
                "choices": [{"finish_reason": "stop", "message": {"content": '{"claims":[],"gaps":["ok"]}'}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
            })

        reset_circuit_breakers()
        resp = call_llm(
            {"model": "gpt-4o-mini", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]},
            "c-retry",
            provider_config={"backend": "openai", "api_key": "sk-retry", "max_retries": 2},
            http_client=httpx.Client(transport=httpx.MockTransport(flaky_handler)),
            sleep_fn=sleeps.append,
            retry_backoff_base=0.5,
        )
        self.assertEqual(attempts[0], 3)
        self.assertEqual(len(sleeps), 2)
        self.assertTrue(0.0 <= sleeps[0] <= 0.5)
        self.assertTrue(0.0 <= sleeps[1] <= 1.0)
        self.assertIn("ok", resp["choices"][0]["message"]["content"])

        err500_calls = [0]
        err500_sleeps = []

        def err500_handler(request):
            err500_calls[0] += 1
            return httpx.Response(500, json={"error": {"message": "fatal"}})

        with self.assertRaises(Exception):
            call_llm(
                {"model": "gpt-4o-mini", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]},
                "c-500",
                provider_config={"backend": "openai", "api_key": "sk-500", "max_retries": 2},
                http_client=httpx.Client(transport=httpx.MockTransport(err500_handler)),
                sleep_fn=err500_sleeps.append,
                retry_backoff_base=0.5,
            )
        self.assertEqual(err500_calls[0], 1)
        self.assertEqual(err500_sleeps, [])

        # Retry-After honored on 429 + per-turn deadline rejection + sliding-window circuit breaker
        ra_sleeps = []
        ra_calls = [0]

        def retry_after_handler(req):
            ra_calls[0] += 1
            if ra_calls[0] == 1:
                return httpx.Response(429, headers={"Retry-After": "1.25"}, json={"error": {"message": "rl"}})
            return httpx.Response(200, json={
                "model": "gpt-4o-mini",
                "choices": [{"finish_reason": "stop", "message": {"content": '{"claims":[],"gaps":["ra"]}'}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
            })

        call_llm(
            {"model": "gpt-4o-mini", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]},
            "c-ra",
            provider_config={"backend": "openai", "api_key": "sk-ra", "max_retries": 1},
            http_client=httpx.Client(transport=httpx.MockTransport(retry_after_handler)),
            sleep_fn=ra_sleeps.append,
        )
        self.assertEqual(ra_sleeps, [1.25])

        with self.assertRaises(TimeoutError):
            call_llm(
                {"model": "gpt-4o-mini", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]},
                "c-expired",
                provider_config={"backend": "openai", "api_key": "sk-ra", "max_retries": 0},
                http_client=httpx.Client(transport=httpx.MockTransport(retry_after_handler)),
                deadline_monotonic=0.0,
            )

        reset_circuit_breakers()
        try:
            for k in range(BREAKER_FAILURE_THRESHOLD):
                with self.assertRaises(Exception):
                    call_llm(
                        {"model": "gpt-4o-mini", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]},
                        f"c-brk-{k}",
                        provider_config={"backend": "openai", "base_url": "http://brk.invalid/v1", "api_key": "sk-brk", "max_retries": 0},
                        http_client=httpx.Client(transport=httpx.MockTransport(err500_handler)),
                    )
            with self.assertRaises(CircuitBreakerOpenError):
                call_llm(
                    {"model": "gpt-4o-mini", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]},
                    "c-brk-open",
                    provider_config={"backend": "openai", "base_url": "http://brk.invalid/v1", "api_key": "sk-brk", "max_retries": 0},
                    http_client=httpx.Client(transport=httpx.MockTransport(err500_handler)),
                )
        finally:
            reset_circuit_breakers()


if __name__ == "__main__":
    unittest.main()
