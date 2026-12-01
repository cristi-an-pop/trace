import json
import tempfile
import threading
import unittest
from http.server import HTTPServer
from pathlib import Path
from urllib.request import Request, urlopen

from webapp.engine import ClinicalEngine
from webapp.server import make_handler


class WebappBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.uploads_dir = Path(cls.tmp.name) / "uploads"
        cls.sessions_dir = Path(cls.tmp.name) / "sessions"
        cls.engine = ClinicalEngine(
            uploads_dir=cls.uploads_dir,
            sessions_dir=cls.sessions_dir,
            preload_encoder=False,
        )

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_catalog_loads_all_112_patients_with_splits(self):
        all_pts = self.engine.list_patients()
        self.assertGreaterEqual(len(all_pts), 112)
        dev_pts = self.engine.list_patients(split="development")
        eval_pts = self.engine.list_patients(split="evaluation")
        self.assertEqual(len(dev_pts), 80)
        self.assertEqual(len(eval_pts), 32)

    def test_patient_overview_resources_source_and_graph(self):
        ov = self.engine.get_patient_overview("stanley")
        self.assertEqual(ov["patient"]["alias"], "stanley")
        self.assertIn("Claim", ov["coverage"]["excluded_counts"])
        self.assertTrue(len(ov["suggested_questions"]) >= 3)

        res = self.engine.list_patient_resources("stanley", resource_type="Observation", limit=15)
        self.assertGreater(res["total"], 0)
        first_idx = res["items"][0]["entry_index"]
        src = self.engine.get_source_entry("stanley", first_idx)
        self.assertEqual(src["pointer"], f"/entry/{first_idx}")
        self.assertEqual(src["entry"]["resource"]["resourceType"], "Observation")

        graph = self.engine.build_patient_graph("stanley", limit=60)
        self.assertGreater(len(graph["nodes"]), 5)
        self.assertGreater(len(graph["edges"]), 4)
        self.assertTrue(any(n["is_center"] for n in graph["nodes"]))

    def test_ontology_exposes_17_clinical_plus_3_unindexed(self):
        ont = self.engine.build_ontology()
        self.assertEqual(ont["indexed_types_count"], 17)
        self.assertEqual(ont["unindexed_types_count"], 3)
        self.assertEqual(len(ont["nodes"]), 20)
        self.assertGreater(len(ont["edges"]), 20)

    def test_upload_bundle_validation_and_indexing(self):
        with self.assertRaises(ValueError):
            self.engine.upload_bundle("bad.json", b"{not json")
        with self.assertRaises(ValueError):
            self.engine.upload_bundle("patient.json", b'{"resourceType": "Patient"}')

        bundle = {
            "resourceType": "Bundle",
            "type": "collection",
            "entry": [
                {
                    "fullUrl": "urn:uuid:p-1",
                    "resource": {
                        "resourceType": "Patient",
                        "id": "p-1",
                        "gender": "female",
                        "birthDate": "1985-05-12",
                        "name": [{"given": ["Elena"], "family": "Ionescu"}],
                    },
                },
                {
                    "fullUrl": "urn:uuid:obs-1",
                    "resource": {
                        "resourceType": "Observation",
                        "id": "obs-1",
                        "status": "final",
                        "code": {"coding": [{"system": "http://loinc.org", "code": "38483-4", "display": "Creatinine"}]},
                        "subject": {"reference": "urn:uuid:p-1"},
                        "effectiveDateTime": "2026-01-10T10:00:00Z",
                        "valueQuantity": {"value": 0.9, "unit": "mg/dL", "system": "http://unitsofmeasure.org", "code": "mg/dL"},
                    },
                },
            ],
        }
        created = self.engine.upload_bundle("elena_test.json", json.dumps(bundle).encode("utf-8"))
        self.assertTrue(created["patient_id"].startswith("upload-"))
        self.assertEqual(created["split"], "uploaded")
        ov = self.engine.get_patient_overview(created["patient_id"])
        self.assertEqual(ov["coverage"]["indexed_total"], 2)

    def test_router_preview_stream_emits_verified_stages_at_zero_cost(self):
        events = []
        res = self.engine.stream_query(
            "stanley",
            "What are the earliest and latest blood creatinine values (LOINC 38483-4)?",
            mode="router_preview",
            budget="adaptive",
            emit=lambda ev, data: events.append((ev, data)),
        )
        ev_names = [e[0] for e in events]
        self.assertEqual(ev_names[0], "verify_hash")
        self.assertIn("router", ev_names)
        self.assertIn("tools", ev_names)
        self.assertIn("pack", ev_names)
        self.assertEqual(ev_names[-1], "complete")
        self.assertEqual(res["provider_cost_upper_estimate_usd"], 0.0)
        self.assertIn("[COMPLETENESS CERTIFICATE]", res["certificate"]["certificate_text"])
        widgets = res.get("ui_widgets") or {}
        self.assertGreater(len(widgets.get("lab_trends") or []), 0)
        self.assertGreater(len(widgets["lab_trends"][0]["points"]), 1)
        self.assertGreater((widgets.get("evidence_strip") or {}).get("total_packed", 0), 0)

    def test_agent_mode_stream_with_mocked_llm(self):
        def fake_llm(request, call_id, provider_config=None):
            sys_txt = request["messages"][0]["content"]
            if "TOOL" in sys_txt or "tool_calls" in sys_txt:
                payload = {
                    "expanded_terms": ["creatinine"],
                    "tool_calls": [
                        {"tool": "temporal_extremes", "args": {"code": "38483-4"}}
                    ],
                    "needs_hybrid_fallback": False,
                    "rationale": "Temporal creatinine check.",
                }
            else:
                payload = {
                    "claims": [
                        {
                            "text": "Stanley's earliest blood creatinine is 1.27 mg/dL on 2016-12-25.",
                            "citations": [{"id": "e53", "fields": ["valueQuantity/value", "effectiveDateTime"]}],
                        }
                    ],
                    "gaps": [],
                }
            from answer_demo.generation_gateway import resolve_provider_config
            return {
                "id": "mock-1",
                "model": resolve_provider_config()["model"],
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(payload)}}],
                "usage": {"prompt_tokens": 500, "completion_tokens": 90, "total_tokens": 590},
            }

        mock_engine = ClinicalEngine(
            uploads_dir=self.uploads_dir,
            sessions_dir=self.sessions_dir,
            preload_encoder=False,
            llm_caller=fake_llm,
        )
        events = []
        res = mock_engine.stream_query(
            "stanley",
            "What are the earliest and latest blood creatinine values (LOINC 38483-4)?",
            mode="agent",
            budget="4096",
            emit=lambda ev, data: events.append((ev, data)),
        )
        ev_names = [e[0] for e in events]
        self.assertIn("planner", ev_names)
        self.assertIn("summarizer", ev_names)
        self.assertIn("verifier", ev_names)
        self.assertEqual(ev_names[-1], "complete")
        self.assertEqual(res["status"], "passed_integrity")
        self.assertGreater(len(res["evidence_graph"]["nodes"]), 0)

    def test_http_server_endpoints(self):
        srv = HTTPServer(("127.0.0.1", 0), make_handler(self.engine))
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/api/ontology") as resp:
                self.assertEqual(resp.status, 200)
                ont = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(ont["indexed_types_count"], 17)

            with urlopen(f"http://127.0.0.1:{port}/api/system") as resp:
                sys_info = json.loads(resp.read().decode("utf-8"))
                self.assertIn("provider", sys_info)
                self.assertNotIn("api_key", sys_info["provider"])
                sanitized = json.dumps(sys_info).lower()
                for token in ("api_key_env", "api_key_configured", "portkey_api_key", "openai_api_key", "icr_llm_api_key"):
                    sanitized = sanitized.replace(token, "")
                self.assertNotIn("api_key", sanitized)

            req = Request(
                f"http://127.0.0.1:{port}/api/chat/stream",
                data=json.dumps({"patient_id": "stanley", "question": "Summarize active allergies.", "mode": "router_preview"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req) as resp:
                body = resp.read().decode("utf-8")
                self.assertIn("event: verify_hash", body)
                self.assertIn("event: complete", body)

            with urlopen(f"http://127.0.0.1:{port}/api/patients/stanley/timeline") as resp:
                self.assertEqual(resp.status, 200)
                tl = json.loads(resp.read().decode("utf-8"))
                self.assertGreater(tl["encounters_count"], 0)
                self.assertLessEqual(len(tl["encounters"][0]["subgraph"]["nodes"]), 13)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_langgraph_direct_chat_and_memory_saver_thread_persistence(self):
        seen_orchestrator_contexts = []

        def fake_llm(request, call_id, provider_config=None):
            sys_txt = request["messages"][0]["content"]
            user_obj = json.loads(request["messages"][1]["content"])
            from answer_demo.generation_gateway import resolve_provider_config

            if "CONVERSATIONAL ORCHESTRATOR" in sys_txt:
                ctx = json.loads(user_obj["evidence"])
                seen_orchestrator_contexts.append(ctx)
                q = user_obj["question"].lower()
                if "last question" in q:
                    prior_user = [m["content"] for m in ctx["conversation_history"] if m["role"] == "user"][-1]
                    out = {
                        "action": "direct_chat",
                        "standalone_question": "",
                        "reply": f'Your previous question was: "{prior_user}".',
                        "reason": "Meta-conversation question answered from MemorySaver thread history.",
                    }
                else:
                    out = {
                        "action": "direct_chat",
                        "standalone_question": "",
                        "reply": "Hello! Ready to help explore Stanley Satterfield's verified FHIR record.",
                        "reason": "Greeting requires no FHIR lookup.",
                    }
            else:
                raise AssertionError(f"Unexpected downstream LLM call during direct_chat: {sys_txt[:80]}")

            return {
                "id": f"mock-{len(seen_orchestrator_contexts)}",
                "model": resolve_provider_config()["model"],
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(out)}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 40, "total_tokens": 160},
            }

        mock_engine = ClinicalEngine(
            uploads_dir=self.uploads_dir,
            sessions_dir=self.sessions_dir,
            preload_encoder=False,
            llm_caller=fake_llm,
        )
        tid = "thr-langgraph-mem-1"
        events1 = []
        res1 = mock_engine.stream_query(
            "stanley",
            "hello",
            mode="agent",
            budget="adaptive",
            thread_id=tid,
            emit=lambda ev, data: events1.append((ev, data)),
        )
        self.assertEqual([e[0] for e in events1], ["orchestrate", "complete"])
        self.assertEqual(res1["turn_type"], "direct_chat")
        self.assertEqual(res1["tool_trace"], [])
        self.assertIsNone(res1["certificate"])
        self.assertEqual(res1["answer"]["gaps"], [])
        self.assertEqual(res1["thread_id"], tid)

        # Second turn passes history=None: MemorySaver must provide Turn 1 to orchestrate
        res2 = mock_engine.stream_query(
            "stanley",
            "what was my last question?",
            mode="agent",
            budget="adaptive",
            history=None,
            thread_id=tid,
        )
        self.assertEqual(res2["turn_type"], "direct_chat")
        self.assertGreater(len(seen_orchestrator_contexts[1]["conversation_history"]), 0)
        self.assertIn("hello", res2["answer"]["claims"][0]["text"].lower())

    def test_langgraph_chart_lookup_resolves_pronouns_into_frozen_v9(self):
        captured_questions = []

        def fake_llm(request, call_id, provider_config=None):
            sys_txt = request["messages"][0]["content"]
            user_obj = json.loads(request["messages"][1]["content"])
            from answer_demo.generation_gateway import resolve_provider_config

            if "CONVERSATIONAL ORCHESTRATOR" in sys_txt:
                q = user_obj["question"]
                if "allergies" in q.lower():
                    out = {
                        "action": "chart_lookup",
                        "standalone_question": "Does Stanley Satterfield have any recorded allergies or active creatinine observations?",
                        "reply": "",
                        "reason": "Resolved pronoun 'his allergies' using prior conversation turn.",
                    }
                else:
                    out = {
                        "action": "chart_lookup",
                        "standalone_question": q,
                        "reply": "",
                        "reason": "Explicit clinical chart query.",
                    }
                usage = {"prompt_tokens": 110, "completion_tokens": 35, "total_tokens": 145}
            elif "TOOL" in sys_txt or "tool_calls" in sys_txt:
                captured_questions.append(user_obj.get("question", ""))
                out = {
                    "expanded_terms": ["creatinine"],
                    "tool_calls": [{"tool": "temporal_extremes", "args": {"code": "38483-4"}}],
                    "needs_hybrid_fallback": False,
                    "rationale": "Check creatinine observations.",
                }
                usage = {"prompt_tokens": 250, "completion_tokens": 45, "total_tokens": 295}
            else:
                out = {
                    "claims": [
                        {
                            "text": "Stanley's earliest blood creatinine is 1.27 mg/dL on 2016-12-25.",
                            "citations": [{"id": "e53", "fields": ["valueQuantity/value", "effectiveDateTime"]}],
                        }
                    ],
                    "gaps": [],
                }
                usage = {"prompt_tokens": 350, "completion_tokens": 60, "total_tokens": 410}

            return {
                "id": "mock-lookup",
                "model": resolve_provider_config()["model"],
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(out)}}],
                "usage": usage,
            }

        mock_engine = ClinicalEngine(
            uploads_dir=self.uploads_dir,
            sessions_dir=self.sessions_dir,
            preload_encoder=False,
            llm_caller=fake_llm,
        )
        tid = "thr-langgraph-pronoun-1"
        res1 = mock_engine.stream_query(
            "stanley",
            "What are the earliest and latest blood creatinine values (LOINC 38483-4)?",
            mode="agent",
            budget="4096",
            thread_id=tid,
        )
        self.assertEqual(res1["turn_type"], "chart_lookup")
        self.assertEqual(res1["status"], "passed_integrity")

        res2 = mock_engine.stream_query(
            "stanley",
            "and what about his allergies?",
            mode="agent",
            budget="4096",
            thread_id=tid,
        )
        self.assertEqual(res2["turn_type"], "chart_lookup")
        self.assertEqual(res2["status"], "passed_integrity")
        self.assertIn("Stanley Satterfield", res2["rewritten_question"])
        self.assertIn("Stanley Satterfield", captured_questions[-1])

    def test_langgraph_chart_lookup_and_discuss_preserves_verified_claims_and_adds_commentary(self):
        events = []

        def fake_llm(request, call_id, provider_config=None):
            sys_txt = request["messages"][0]["content"]
            from answer_demo.generation_gateway import resolve_provider_config

            if "CONVERSATIONAL ORCHESTRATOR" in sys_txt:
                out = {
                    "action": "chart_lookup_and_discuss",
                    "standalone_question": "What are the earliest and latest blood creatinine values (LOINC 38483-4)?",
                    "reply": "",
                    "reason": "Needs verified creatinine measurements plus general clinical context.",
                }
            elif "TOOL" in sys_txt or "tool_calls" in sys_txt:
                out = {
                    "expanded_terms": ["creatinine"],
                    "tool_calls": [{"tool": "temporal_extremes", "args": {"code": "38483-4"}}],
                    "needs_hybrid_fallback": False,
                    "rationale": "Retrieve creatinine series.",
                }
            elif "CLINICAL COMMENTARY" in sys_txt:
                out = {
                    "clinical_context": "General medical context (not clinical advice): longitudinal creatinine changes should be interpreted alongside baseline eGFR, hydration status, and medications."
                }
            else:
                out = {
                    "claims": [
                        {
                            "text": "Stanley's earliest blood creatinine is 1.27 mg/dL on 2016-12-25.",
                            "citations": [{"id": "e53", "fields": ["valueQuantity/value", "effectiveDateTime"]}],
                        }
                    ],
                    "gaps": [],
                }
            return {
                "id": "mock-discuss",
                "model": resolve_provider_config()["model"],
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(out)}}],
                "usage": {"prompt_tokens": 220, "completion_tokens": 55, "total_tokens": 275},
            }

        mock_engine = ClinicalEngine(
            uploads_dir=self.uploads_dir,
            sessions_dir=self.sessions_dir,
            preload_encoder=False,
            llm_caller=fake_llm,
        )
        res = mock_engine.stream_query(
            "stanley",
            "what do you think about his creatinine trend?",
            mode="agent",
            budget="4096",
            thread_id="thr-langgraph-discuss-1",
            emit=lambda ev, data: events.append((ev, data)),
        )
        ev_names = [e[0] for e in events]
        self.assertIn("orchestrate", ev_names)
        self.assertIn("verifier", ev_names)
        self.assertIn("commentary", ev_names)
        self.assertEqual(ev_names[-1], "complete")
        self.assertEqual(res["turn_type"], "chart_lookup_and_discuss")
        self.assertEqual(res["status"], "passed_integrity")
        self.assertEqual(res["answer"]["claims"][0]["citations"][0]["pointer"], "/entry/53/resource/valueQuantity/value")
        self.assertIn("not clinical advice", res["answer"]["clinical_context"])

    def test_langgraph_orchestrator_json_failure_falls_back_safely_to_chart_lookup(self):
        def fake_llm(request, call_id, provider_config=None):
            sys_txt = request["messages"][0]["content"]
            from answer_demo.generation_gateway import resolve_provider_config

            if "CONVERSATIONAL ORCHESTRATOR" in sys_txt:
                content = "NOT VALID JSON AT ALL {{{{"
            elif "TOOL" in sys_txt or "tool_calls" in sys_txt:
                content = json.dumps(
                    {
                        "expanded_terms": ["creatinine"],
                        "tool_calls": [{"tool": "temporal_extremes", "args": {"code": "38483-4"}}],
                        "needs_hybrid_fallback": False,
                        "rationale": "Fallback chart lookup.",
                    }
                )
            else:
                content = json.dumps(
                    {
                        "claims": [
                            {
                                "text": "Stanley's earliest blood creatinine is 1.27 mg/dL on 2016-12-25.",
                                "citations": [{"id": "e53", "fields": ["valueQuantity/value", "effectiveDateTime"]}],
                            }
                        ],
                        "gaps": [],
                    }
                )
            return {
                "id": "mock-fallback",
                "model": resolve_provider_config()["model"],
                "choices": [{"finish_reason": "stop", "message": {"content": content}}],
                "usage": {"prompt_tokens": 200, "completion_tokens": 50, "total_tokens": 250},
            }

        mock_engine = ClinicalEngine(
            uploads_dir=self.uploads_dir,
            sessions_dir=self.sessions_dir,
            preload_encoder=False,
            llm_caller=fake_llm,
        )
        res = mock_engine.stream_query(
            "stanley",
            "Check blood creatinine 38483-4.",
            mode="agent",
            budget="4096",
            history=[{"role": "user", "content": "hello"}],
            thread_id="thr-langgraph-fallback-1",
        )
        self.assertEqual(res["status"], "passed_integrity")
        self.assertEqual(res["turn_type"], "chart_lookup")
        self.assertTrue(res["route_decision"]["fallback"])

    def test_router_preview_bypasses_orchestrator_at_zero_cost(self):
        def forbid_llm(*args, **kwargs):
            raise AssertionError("LLM caller must NEVER be invoked in router_preview mode")

        strict_engine = ClinicalEngine(
            uploads_dir=self.uploads_dir,
            sessions_dir=self.sessions_dir,
            preload_encoder=False,
            llm_caller=forbid_llm,
        )
        res = strict_engine.stream_query(
            "stanley",
            "hello, also check creatinine 38483-4",
            mode="router_preview",
            budget="adaptive",
        )
        self.assertEqual(res["provider_cost_upper_estimate_usd"], 0.0)
        self.assertEqual(res["status"], "router_preview_verified")

    def test_med_safety_widget_separates_packed_and_omitted_without_misleading_counts(self):
        state = self.engine.get_patient_state("stanley")
        med_indices = [
            u["entry_index"]
            for u in state["projection_v2"]["units"]
            if u["fields"].get("resourceType") in {"MedicationRequest", "Medication", "MedicationAdministration"}
        ]
        self.assertGreaterEqual(len(med_indices), 4)
        total_req = sum(
            1 for u in state["projection_v2"]["units"] if u["fields"].get("resourceType") == "MedicationRequest"
        )
        fake_trace = [
            {
                "tool": "filter_resources",
                "filters_applied": {"resource_types": ["MedicationRequest", "Medication"]},
                "scanned_by_type": {"MedicationRequest": total_req, "Medication": 1},
                "scanned_total": total_req + 1,
                "entries": med_indices[:4],
            },
            {
                "tool": "filter_resources",
                "filters_applied": {"resource_types": ["MedicationRequest"]},
                "scanned_by_type": {"MedicationRequest": total_req},
                "scanned_total": total_req,
                "entries": med_indices[:4],
            },
        ]
        widgets = self.engine.build_ui_widgets(
            state,
            {"query_family": "medication_allergy_check"},
            fake_trace,
            packed_entries=med_indices[:2],
        )
        ms = widgets["med_safety"]
        self.assertLessEqual(ms["scanned_med_requests"], total_req)
        self.assertEqual(ms["packed_count"], 2)
        self.assertEqual(ms["unpacked_count"], 2)
        self.assertEqual(len(ms["matched_items"]), 2)
        self.assertEqual(len(ms["omitted_items"]), 2)
        self.assertFalse(ms["verified_true_negative"])

    def test_patient_timeline_groups_encounters_and_caps_subgraphs(self):
        tl = self.engine.build_patient_timeline("stanley")
        self.assertGreater(tl["encounters_count"], 0)
        dates = [e["date"] for e in tl["encounters"] if e["date"]]
        self.assertEqual(dates, sorted(dates, reverse=True))
        for enc in tl["encounters"][:5]:
            self.assertLessEqual(len(enc["subgraph"]["nodes"]), 13)
            self.assertTrue(any(n["is_center"] for n in enc["subgraph"]["nodes"]))

    def test_bounded_memory_saver_lru_and_ttl_eviction(self):
        from webapp.chat_graph import BoundedMemorySaver

        now = [100.0]
        saver = BoundedMemorySaver(max_threads=2, ttl_seconds=10.0, clock=lambda: now[0])
        for tid in ("t1", "t2", "t3"):
            cfg = {"configurable": {"thread_id": tid, "checkpoint_ns": "", "checkpoint_id": "ckpt-1"}}
            saver.put(
                cfg,
                {"v": 1, "id": "ckpt-1", "ts": "2026-01-01T00:00:00Z", "channel_values": {"x": tid}, "channel_versions": {"x": 1}, "versions_seen": {}},
                {"source": "input", "step": 0},
                {"x": 1},
            )
            saver.put_writes(cfg, [("x", tid)], task_id="task-1")
        # t1 evicted by max_threads=2
        self.assertEqual(saver.active_thread_count(), 2)
        self.assertIsNone(saver.get_tuple({"configurable": {"thread_id": "t1", "checkpoint_ns": ""}}))
        self.assertNotIn("t1", saver.storage)
        self.assertFalse(any(k[0] == "t1" for k in saver.blobs))
        self.assertFalse(any(k[0] == "t1" for k in saver.writes))

        # Touch t2 so t3 becomes oldest, then advance past TTL to evict both
        self.assertIsNotNone(saver.get_tuple({"configurable": {"thread_id": "t2", "checkpoint_ns": ""}}))
        now[0] = 115.0
        self.assertEqual(saver.active_thread_count(), 0)
        self.assertEqual(len(saver.storage), 0)
        self.assertEqual(len(saver.blobs), 0)
        self.assertEqual(len(saver.writes), 0)

    def test_query_vec_lru_infer_lock_and_unit_tokens_concurrency(self):
        import concurrent.futures
        import numpy as np
        import webapp.engine as engine_mod

        active_calls = [0]
        max_concurrent = [0]
        count_lock = threading.Lock()

        eng = ClinicalEngine(
            uploads_dir=self.uploads_dir,
            sessions_dir=self.sessions_dir,
            preload_encoder=False,
            max_query_vec_cache=2,
        )
        eng._encoder_model = object()
        eng._tokenizers = {"qwen": object(), "budget": object()}

        def fake_embed(texts, spec, tok, name, cfg, sha, cache=None, model=None):
            with count_lock:
                active_calls[0] += 1
                max_concurrent[0] = max(max_concurrent[0], active_calls[0])
            import time as _t
            _t.sleep(0.02)
            with count_lock:
                active_calls[0] -= 1
            return np.ones((len(texts), 1024), dtype=np.float32), {"cache_hit": False}

        orig_embed = engine_mod.embed
        engine_mod.embed = fake_embed
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                futs = [pool.submit(eng._encode_query_fast, f"q-{i}", "sha-1") for i in range(4)]
                for f in futs:
                    vec, _ = f.result()
                    self.assertEqual(vec.shape, (1024,))
        finally:
            engine_mod.embed = orig_embed

        self.assertEqual(max_concurrent[0], 1)
        self.assertLessEqual(len(eng._query_vec_cache), 2)

        # Verify unit_tokens snapshot prevents shared-dict mutation across concurrent pack calls
        state = eng.get_patient_state("stanley")
        snap = eng._snapshot_unit_tokens(state)
        self.assertIsNot(snap, state["unit_tokens"])
        snap["probe_key"] = 123
        self.assertNotIn("probe_key", state["unit_tokens"])
        eng._merge_unit_tokens(state, {"probe_key": 123})
        self.assertEqual(state["unit_tokens"]["probe_key"], 123)

    def test_zero_vector_fallback_propagates_to_bm25_without_dot_product(self):
        from unittest.mock import patch

        def fail_llm(*args, **kwargs):
            return {
                "id": "mock-1",
                "model": "global.openai.gpt-6-luna",
                "choices": [{"finish_reason": "stop", "message": {"content": '{"claims":[],"gaps":["none"]}'}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
            }

        eng = ClinicalEngine(
            uploads_dir=self.uploads_dir,
            sessions_dir=self.sessions_dir,
            preload_encoder=False,
            llm_caller=fail_llm,
        )
        with patch.object(eng, "_ensure_encoder", side_effect=RuntimeError("MPS OOM")):
            events = []
            res = eng.stream_query(
                "stanley",
                "Check blood creatinine trend",
                mode="router_preview",
                budget="4096",
                emit=lambda ev, d: events.append((ev, d)),
            )
            self.assertEqual(res["router"]["fallback_to_hybrid"], True)
            self.assertEqual(res["router"]["fallback_reason"], "encoder_fallback_bm25_only")
            hs_steps = [s for s in res["tool_trace"] if s["tool"] == "hybrid_search"]
            if hs_steps:
                self.assertFalse(hs_steps[0].get("used_dense"))

            # Baseline qwen mode must also degrade safely to BM25 instead of vectors @ zeros
            res_qwen = eng.stream_query(
                "stanley",
                "Check creatinine 38483-4",
                mode="qwen",
                budget="4096",
            )
            self.assertTrue(res_qwen["router"]["fallback_to_hybrid"])
            self.assertEqual(res_qwen["router"]["fallback_reason"], "encoder_fallback_bm25_only")

    def test_baseline_tier2_repair_sse_event_and_system_status_api_key(self):
        from unittest.mock import patch
        from answer_demo.generation_gateway import resolve_provider_config

        # 1) System status accurately reports api_key_configured without leaking key
        with patch.dict("os.environ", {"PORTKEY_API_KEY": "secret-pk-value"}, clear=False):
            st = self.engine.get_system_status()
            self.assertTrue(st["provider"]["api_key_configured"])
            self.assertEqual(st["provider"]["api_key_env"], "PORTKEY_API_KEY")
            self.assertNotIn("secret-pk-value", json.dumps(st))
            self.assertIn("caches", st)

        with patch.dict("os.environ", {"PORTKEY_API_KEY": "", "ICR_LLM_API_KEY": "", "ICR_LLM_BACKEND": "portkey"}, clear=False):
            st_missing = self.engine.get_system_status()
            self.assertFalse(st_missing["provider"]["api_key_configured"])

        # 2) Flat bm25 baseline runs real Tier-2 verifier and fails hallucinated numbers
        model_name = resolve_provider_config()["model"]

        def hallucinating_baseline(req, call_id, provider_config=None):
            return {
                "id": "mock-base",
                "model": model_name,
                "choices": [{
                    "finish_reason": "stop",
                    "message": {
                        "content": json.dumps({
                            "claims": [{
                                "text": "Creatinine was 999.9 mg/dL on 2026-01-23.",
                                "citations": [{"id": "e559", "fields": ["valueQuantity/value", "effectiveDateTime"]}],
                            }],
                            "gaps": [],
                        })
                    },
                }],
                "usage": {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130},
            }

        eng_base = ClinicalEngine(
            uploads_dir=self.uploads_dir,
            sessions_dir=self.sessions_dir,
            preload_encoder=False,
            llm_caller=hallucinating_baseline,
        )
        res_bad = eng_base.stream_query("stanley", "Latest creatinine e559?", mode="bm25", budget="4096")
        self.assertEqual(res_bad["status"], "failed")
        self.assertFalse(res_bad["verification"]["final"]["tier2_passed"])

        # 3) _streaming_llm emits "repair" SSE stage when call_id ends with "-repair"
        def repair_agent_caller(req, call_id, provider_config=None):
            if call_id.endswith("-plan"):
                content = {
                    "expanded_terms": ["creatinine"],
                    "tool_calls": [{"tool": "temporal_extremes", "args": {"code": "38483-4"}}],
                    "needs_hybrid_fallback": False,
                    "rationale": "Check creatinine.",
                }
            elif call_id.endswith("-sum"):
                content = {
                    "claims": [{
                        "text": "Latest creatinine was 999.9 mg/dL on 2026-01-23.",
                        "citations": [{"id": "e559", "fields": ["valueQuantity/value", "effectiveDateTime"]}],
                    }],
                    "gaps": [],
                }
            else:
                content = {
                    "claims": [{
                        "text": "Latest creatinine was 2.6491 mg/dL on 2026-01-23.",
                        "citations": [{"id": "e559", "fields": ["valueQuantity/value", "effectiveDateTime"]}],
                    }],
                    "gaps": [],
                }
            return {
                "id": f"mock-{call_id}",
                "model": model_name,
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(content)}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130},
            }

        eng_rep = ClinicalEngine(
            uploads_dir=self.uploads_dir,
            sessions_dir=self.sessions_dir,
            preload_encoder=False,
            llm_caller=repair_agent_caller,
        )
        events = []
        res_rep = eng_rep.stream_query(
            "stanley",
            "Latest creatinine?",
            mode="agent",
            budget="4096",
            emit=lambda ev, d: events.append((ev, d)),
        )
        self.assertIn("repair", [e[0] for e in events])
        self.assertEqual(res_rep["status"], "passed_integrity")

    def test_pr3_turn1_fast_path_patient_switch_guard_and_adaptive_budgets(self):
        from answer_demo.generation_gateway import resolve_provider_config
        from webapp.engine import _resolve_adaptive_budget

        # 1) Adaptive budget policy parity (4k / 8k / 16k)
        self.assertEqual(_resolve_adaptive_budget({"query_family": "medication_allergy_check", "fallback_to_hybrid": False}, "Check metformin"), 4096)
        self.assertEqual(_resolve_adaptive_budget({"query_family": "temporal_lab_trend", "fallback_to_hybrid": False}, "Check creatinine"), 8192)
        self.assertEqual(_resolve_adaptive_budget({"query_family": "open_clinical_summary", "fallback_to_hybrid": False}, "Summarize history"), 16384)
        self.assertEqual(_resolve_adaptive_budget({"query_family": "temporal_lab_trend", "fallback_to_hybrid": True}, "Ambiguous query"), 16384)
        self.assertEqual(_resolve_adaptive_budget({"query_family": "condition_episode_join", "fallback_to_hybrid": False}, "Show recent Claim costs"), 16384)

        # 2) Turn-1 clinical query bypasses orchestrator LLM cleanly + patient-switch history filter
        seen_orch_histories = []
        model_name = resolve_provider_config()["model"]

        def spy_caller(req, call_id, provider_config=None):
            sys_txt = req["messages"][0]["content"]
            if "CONVERSATIONAL ORCHESTRATOR" in sys_txt:
                user_obj = json.loads(req["messages"][1]["content"])
                ctx = json.loads(user_obj["evidence"])
                seen_orch_histories.append(ctx["conversation_history"])
                out = {
                    "action": "direct_chat",
                    "standalone_question": "",
                    "reply": "Clean patient thread.",
                    "reason": "Meta/turn-2 check.",
                }
            elif "TOOL" in sys_txt or "tool_calls" in sys_txt:
                out = {
                    "expanded_terms": ["creatinine"],
                    "tool_calls": [{"tool": "temporal_extremes", "args": {"code": "38483-4"}}],
                    "needs_hybrid_fallback": False,
                    "rationale": "Check creatinine.",
                }
            else:
                out = {
                    "claims": [{
                        "text": "Stanley's earliest blood creatinine is 1.27 mg/dL on 2016-12-25.",
                        "citations": [{"id": "e53", "fields": ["valueQuantity/value", "effectiveDateTime"]}],
                    }],
                    "gaps": [],
                }
            return {
                "id": f"mock-{call_id}",
                "model": model_name,
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(out)}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 15, "total_tokens": 65},
            }

        eng = ClinicalEngine(
            uploads_dir=self.uploads_dir,
            sessions_dir=self.sessions_dir,
            preload_encoder=False,
            llm_caller=spy_caller,
        )
        tid = "thr-pr3-switch"
        res1 = eng.stream_query(
            "stanley",
            "What are the earliest and latest blood creatinine values (LOINC 38483-4)?",
            mode="agent",
            budget="adaptive",
            thread_id=tid,
        )
        self.assertTrue(res1["route_decision"]["fast_path"])
        self.assertEqual(len(seen_orch_histories), 0)  # Turn-1 skipped orchestrate LLM
        self.assertEqual(res1["budget_resolved"], 8192)

        # Switch to Gregoria on the same thread_id with untagged stale history: must drop Stanley turns
        res2 = eng.stream_query(
            "gregoria",
            "hello",
            mode="agent",
            budget="adaptive",
            history=[{"role": "user", "content": "Stanley creatinine secret"}],
            thread_id=tid,
        )
        self.assertEqual(res2["turn_type"], "direct_chat")
        self.assertEqual(seen_orch_histories[-1], [])


if __name__ == "__main__":
    unittest.main()
