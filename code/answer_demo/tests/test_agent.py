import json
import unittest
from pathlib import Path

from answer_demo.agent import ContextRouterAgent
from answer_demo.generation import read_json
from answer_demo.planner import (
    MAX_TOOL_ROUNDS,
    build_planner_request,
    parse_planner_output,
)
from answer_demo.verifier import MAX_REPAIR_ATTEMPTS, verify_answer
from data_eda.evidence import Snapshot
from data_eda.normalize import project, render_units
from retrieval.retrieval import BM25


class WordTokenizer:
    def encode(self, text, add_special_tokens=False, **kwargs):
        return [0] * (len(text) // 4 + (1 if text else 0))


class FakeRouter:
    def __init__(self, family, resource_types, confidence=0.92, fallback=False):
        self.family = family
        self.resource_types = resource_types
        self.confidence = confidence
        self.fallback = fallback

    def predict(self, question, query_embedding=None):
        return {
            "query_family": self.family,
            "family_confidence": self.confidence,
            "family_probabilities": {self.family: self.confidence},
            "predicted_resource_types": self.resource_types,
            "resource_probabilities": {rt: 0.9 for rt in self.resource_types},
            "effective_resource_types": self.resource_types,
            "fallback_to_hybrid": self.fallback,
            "fallback_reason": "low_family_confidence" if self.fallback else None,
            "inference_ms": 0.15,
        }


def _make_patient_state(case_path):
    case = read_json(case_path)
    snap = Snapshot(case["source_path"], case["source_sha256"])
    proj_v2 = project(snap, schema="v2")
    units = proj_v2["units"]
    return {
        "case": case,
        "snapshot": snap,
        "projection_v2": proj_v2,
        "fragments_v2": [{"entry_index": u["entry_index"]} for u in units],
        "bm25_v2": BM25([render_units([u]) for u in units]),
        "unit_tokens": {},
        "_precomputed_query_vector": None,
    }


def _mock_llm_resp(content_obj, model="global.openai.gpt-6-luna"):
    return {
        "model": model,
        "choices": [{"finish_reason": "end_turn", "message": {"content": json.dumps(content_obj)}}],
        "usage": {"prompt_tokens": 120, "completion_tokens": 45, "total_tokens": 165},
    }


class AgentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gen_config = read_json("answer_demo/config/generation.json")
        cls.stanley_state = _make_patient_state("data_eda/config/cases/stanley.json")
        cls.gregoria_state = _make_patient_state("data_eda/config/cases/gregoria.json")

    def test_planner_schema_validation_and_unknown_tool_rejection(self):
        req = build_planner_request(
            "Check paracetamol prescriptions",
            FakeRouter("medication_allergy_check", ["MedicationRequest"]).predict("q"),
            self.gregoria_state["projection_v2"]["coverage"],
            {**self.gen_config, "model": "global.openai.gpt-6-luna"},
        )
        user_payload = json.loads(req["messages"][1]["content"])
        self.assertIn("raw_bundle_type_counts", user_payload)
        self.assertEqual(user_payload["unindexed_type_counts"]["Claim"], 41)

        valid = parse_planner_output(
            '```json\n{"expanded_terms": ["paracetamol", "acetaminophen"], '
            '"tool_calls": [{"tool": "discover_patient_codes", "args": {"expanded_terms": ["paracetamol", "acetaminophen"]}}], '
            '"needs_hybrid_fallback": false, "rationale": "Match medication name."}\n```'
        )
        self.assertEqual(valid["expanded_terms"], ["paracetamol", "acetaminophen"])

        for bad in (
            '{"expanded_terms": []}',
            '{"expanded_terms": [], "tool_calls": [], "needs_hybrid_fallback": false, "rationale": "x"}',
            '{"expanded_terms": [], "tool_calls": [{"tool": "sql_exec", "args": {}}], "needs_hybrid_fallback": false, "rationale": "x"}',
        ):
            with self.assertRaises(ValueError):
                parse_planner_output(bad)

    def test_tier2_verifier_catches_hallucinated_numbers_and_dates(self):
        snap = self.stanley_state["snapshot"]
        selected = [u for u in self.stanley_state["projection_v2"]["units"] if u["entry_index"] in (53, 559)]

        good = json.dumps({
            "claims": [{
                "text": "Earliest creatinine was 1.27 mg/dL on 2016-12-25 and latest was 2.6491 mg/dL on 2026-01-23.",
                "citations": [
                    {"id": "e53", "fields": ["valueQuantity/value", "effectiveDateTime"]},
                    {"id": "e559", "fields": ["valueQuantity/value", "effectiveDateTime"]},
                ],
            }],
            "gaps": [],
        })
        res_good = verify_answer(good, snap, selected)
        self.assertTrue(res_good["all_passed"], res_good)
        self.assertGreaterEqual(res_good["checked_numbers"], 2)
        self.assertEqual(res_good["checked_dates"], 2)

        bad_num = json.dumps({
            "claims": [{
                "text": "Latest creatinine rose to 9.99 mg/dL on 2026-01-23.",
                "citations": [{"id": "e559", "fields": ["valueQuantity/value", "effectiveDateTime"]}],
            }],
            "gaps": [],
        })
        res_bad_num = verify_answer(bad_num, snap, selected)
        self.assertTrue(res_bad_num["tier1_passed"])
        self.assertFalse(res_bad_num["tier2_passed"])
        self.assertIn("9.99", res_bad_num["tier2_errors"][0])

        bad_date = json.dumps({
            "claims": [{
                "text": "Latest creatinine was 2.6491 mg/dL on 2029-05-01T16:12:51+00:00.",
                "citations": [{"id": "e559", "fields": ["valueQuantity/value", "effectiveDateTime"]}],
            }],
            "gaps": [],
        })
        res_bad_date = verify_answer(bad_date, snap, selected)
        self.assertFalse(res_bad_date["tier2_passed"])
        self.assertEqual(res_bad_date["checked_dates"], 1)
        self.assertIn("2029-05-01", res_bad_date["tier2_errors"][0])

    def test_agent_paracetamol_synonym_and_safety_banner_mocked_llm(self):
        calls = []

        def fake_caller(req, call_id, provider_config=None):
            calls.append(call_id)
            if call_id.endswith("-plan"):
                return _mock_llm_resp({
                    "expanded_terms": ["paracetamol", "acetaminophen", "APAP"],
                    "tool_calls": [
                        {
                            "tool": "discover_patient_codes",
                            "args": {
                                "expanded_terms": ["paracetamol", "acetaminophen", "APAP"],
                                "resource_types": ["MedicationRequest", "Medication"],
                            },
                        },
                        {
                            "tool": "filter_resources",
                            "args": {"resource_types": ["MedicationRequest"], "text_terms": ["paracetamol"]},
                        },
                    ],
                    "needs_hybrid_fallback": False,
                    "rationale": "Expand paracetamol synonyms and check medication orders.",
                })
            return _mock_llm_resp({
                "claims": [
                    {
                        "text": "Acetaminophen 325 MG Oral Tablet was ordered on 2017-02-23 and 2022-04-28 (both completed).",
                        "citations": [
                            {"id": "e4", "fields": ["medicationCodeableConcept/text", "authoredOn", "status"]},
                            {"id": "e248", "fields": ["medicationCodeableConcept/text", "authoredOn", "status"]},
                        ],
                    }
                ],
                "gaps": ["0/0 AllergyIntolerance resources are recorded in this bundle (verified)."],
            })

        agent = ContextRouterAgent(
            router=FakeRouter("medication_allergy_check", ["MedicationRequest", "Medication", "AllergyIntolerance"]),
            budget_tokenizer=WordTokenizer(),
            generation_config=self.gen_config,
            provider_config={"backend": "portkey", "api_key": "test"},
            llm_caller=fake_caller,
        )
        res = agent.run(self.gregoria_state, "Has this patient ever been prescribed paracetamol?", budget=4096, call_id="greg-para")
        self.assertEqual(res["status"], "passed_integrity", res["verification"])
        self.assertEqual(len(calls), 2)
        self.assertLessEqual(res["plan"]["rounds_executed"], MAX_TOOL_ROUNDS)
        self.assertIn(4, res["pack"]["entries"])
        self.assertIn(248, res["pack"]["entries"])
        self.assertIn("[SAFETY CONTEXT]", res["pack"]["text"])
        self.assertIn("[COMPLETENESS CERTIFICATE]", res["pack"]["text"])
        self.assertLessEqual(res["pack"]["tokens"], 4096)
        self.assertGreater(res["token_tiers"]["reduction_vs_raw"], 0.99)

    def test_agent_creatinine_collision_and_max_2_rounds_cap(self):
        def fake_caller(req, call_id, provider_config=None):
            if call_id.endswith("-plan"):
                return _mock_llm_resp({
                    "expanded_terms": ["creatinine", "38483-4"],
                    "tool_calls": [
                        {"tool": "discover_patient_codes", "args": {"expanded_terms": ["creatinine", "38483-4"], "resource_types": ["Observation"]}},
                    ],
                    "needs_hybrid_fallback": False,
                    "rationale": "Discover creatinine code then compute endpoints.",
                })
            return _mock_llm_resp({
                "claims": [
                    {
                        "text": "Creatinine changed from 1.27 mg/dL on 2016-12-25 to 2.6491 mg/dL on 2026-01-23 (+1.3791 mg/dL).",
                        "citations": [
                            {"id": "e53", "fields": ["valueQuantity/value", "effectiveDateTime"]},
                            {"id": "e559", "fields": ["valueQuantity/value", "effectiveDateTime"]},
                        ],
                    },
                    {
                        "text": "Two same-timestamp creatinine values on 2021-01-03 disagree: 2.5828 mg/dL and 1.33 mg/dL.",
                        "citations": [
                            {"id": "e169", "fields": ["valueQuantity/value", "effectiveDateTime"]},
                            {"id": "e192", "fields": ["valueQuantity/value", "effectiveDateTime"]},
                        ],
                    },
                ],
                "gaps": [],
            })

        agent = ContextRouterAgent(
            router=FakeRouter("temporal_lab_trend", ["Observation", "DiagnosticReport"]),
            budget_tokenizer=WordTokenizer(),
            generation_config=self.gen_config,
            provider_config={"backend": "portkey", "api_key": "test"},
            llm_caller=fake_caller,
        )
        res = agent.run(self.stanley_state, "Compare earliest and latest creatinine and check discrepancies.", budget=4096, call_id="stan-creat")
        self.assertEqual(res["status"], "passed_integrity", res["verification"])
        self.assertEqual(res["plan"]["rounds_executed"], 2)
        self.assertEqual(res["tool_trace"][-1]["tool"], "temporal_extremes")
        self.assertEqual(res["tool_trace"][-1]["total_collisions"], 1)
        for idx in (53, 169, 192, 559):
            self.assertIn(idx, res["pack"]["entries"])

    def test_agent_max_1_repair_recovers_and_caps_retries(self):
        calls = []

        def recovering_caller(req, call_id, provider_config=None):
            calls.append(call_id)
            if call_id.endswith("-plan"):
                return _mock_llm_resp({
                    "expanded_terms": [],
                    "tool_calls": [{"tool": "filter_resources", "args": {"resource_types": ["MedicationRequest"], "status": "active"}}],
                    "needs_hybrid_fallback": False,
                    "rationale": "Filter active orders.",
                })
            if call_id.endswith("-sum"):
                return _mock_llm_resp({
                    "claims": [{
                        "text": "Active Simvastatin 999 mg tablet ordered on 2026-01-23.",
                        "citations": [{"id": "e577", "fields": ["medicationCodeableConcept/text", "authoredOn", "status"]}],
                    }],
                    "gaps": [],
                })
            # Repair pass fixes 999 -> 10
            return _mock_llm_resp({
                "claims": [{
                    "text": "Active Simvastatin 10 mg oral tablet ordered on 2026-01-23.",
                    "citations": [{"id": "e577", "fields": ["medicationCodeableConcept/text", "authoredOn", "status"]}],
                }],
                "gaps": [],
            })

        agent = ContextRouterAgent(
            router=FakeRouter("medication_allergy_check", ["MedicationRequest"]),
            budget_tokenizer=WordTokenizer(),
            generation_config=self.gen_config,
            provider_config={"backend": "portkey", "api_key": "test"},
            llm_caller=recovering_caller,
        )
        res = agent.run(self.stanley_state, "Which medication orders are active?", budget=4096, call_id="stan-rep")
        self.assertEqual(res["status"], "passed_integrity")
        self.assertFalse(res["verification"]["initial"]["all_passed"])
        self.assertTrue(res["verification"]["final"]["all_passed"])
        self.assertEqual(res["verification"]["repair_attempts"], 1)
        self.assertEqual(calls, ["icr-stan-rep-plan", "icr-stan-rep-sum", "icr-stan-rep-repair"])

        # Persistent failure stops strictly at MAX_REPAIR_ATTEMPTS == 1
        bad_calls = []

        def persistent_bad_caller(req, call_id, provider_config=None):
            bad_calls.append(call_id)
            if call_id.endswith("-plan"):
                return _mock_llm_resp({
                    "expanded_terms": [],
                    "tool_calls": [{"tool": "filter_resources", "args": {"resource_types": ["MedicationRequest"], "status": "active"}}],
                    "needs_hybrid_fallback": False,
                    "rationale": "Filter active orders.",
                })
            return _mock_llm_resp({
                "claims": [{
                    "text": "Active Simvastatin 999 mg ordered on 2026-01-23.",
                    "citations": [{"id": "e577", "fields": ["medicationCodeableConcept/text", "authoredOn"]}],
                }],
                "gaps": [],
            })

        agent_bad = ContextRouterAgent(
            router=FakeRouter("medication_allergy_check", ["MedicationRequest"]),
            budget_tokenizer=WordTokenizer(),
            generation_config=self.gen_config,
            provider_config={"backend": "portkey", "api_key": "test"},
            llm_caller=persistent_bad_caller,
        )
        res_bad = agent_bad.run(self.stanley_state, "Which medication orders are active?", budget=4096, call_id="stan-fail")
        self.assertEqual(res_bad["status"], "failed")
        self.assertEqual(res_bad["verification"]["repair_attempts"], MAX_REPAIR_ATTEMPTS)
        self.assertEqual(len(bad_calls), 3)

    def test_agent_unindexed_claim_query_passes_tier1_verification(self):
        # Stanley's most recent Claim is returned first by newest-first query_unindexed_resources().
        from retrieval.fhir_tools import query_unindexed_resources

        newest_claim = query_unindexed_resources(self.stanley_state["snapshot"], ["Claim"], max_entries=1)["units"][0]
        claim_idx = newest_claim["entry_index"]
        claim_res = newest_claim["fields"]
        claim_id = f"e{claim_idx}"

        def claim_caller(req, call_id, provider_config=None):
            if call_id.endswith("-plan"):
                return _mock_llm_resp({
                    "expanded_terms": [],
                    "tool_calls": [{"tool": "query_unindexed_resources", "args": {"resource_types": ["Claim"], "max_entries": 5}}],
                    "needs_hybrid_fallback": False,
                    "rationale": "User explicitly asked about unindexed Claim records.",
                })
            return _mock_llm_resp({
                "claims": [{
                    "text": f"Claim {claim_id} has status {claim_res['status']} and billablePeriod starting {claim_res['billablePeriod']['start'][:10]}.",
                    "citations": [{"id": claim_id, "fields": ["status", "billablePeriod/start"]}],
                }],
                "gaps": [],
            })

        agent = ContextRouterAgent(
            router=FakeRouter("open_clinical_summary", ["Patient"], confidence=0.35, fallback=True),
            budget_tokenizer=WordTokenizer(),
            generation_config=self.gen_config,
            provider_config={"backend": "portkey", "api_key": "test"},
            llm_caller=claim_caller,
        )
        res = agent.run(self.stanley_state, "Show the first Claim status and billable period.", budget=4096, call_id="stan-claim")
        self.assertEqual(res["status"], "passed_integrity", res["verification"])
        self.assertIn(claim_idx, res["pack"]["entries"])
        self.assertIn("raw_counts={'Claim': 31}", res["certificate"]["certificate_text"])

    def test_agent_v8_prioritizes_endpoints_and_collisions_under_tight_budget(self):
        def caller(req, call_id, provider_config=None):
            if call_id.endswith("-plan"):
                return _mock_llm_resp({
                    "expanded_terms": ["creatinine", "38483-4"],
                    "tool_calls": [{"tool": "temporal_extremes", "args": {"code": "38483-4"}}],
                    "needs_hybrid_fallback": False,
                    "rationale": "Compute endpoints and collisions for LOINC 38483-4.",
                })
            return _mock_llm_resp({
                "claims": [
                    {
                        "text": "Creatinine was 1.27 mg/dL on 2016-12-25 and 2.6491 mg/dL on 2026-01-23.",
                        "citations": [
                            {"id": "e53", "fields": ["valueQuantity/value", "effectiveDateTime"]},
                            {"id": "e559", "fields": ["valueQuantity/value", "effectiveDateTime"]},
                        ],
                    },
                    {
                        "text": "Same-timestamp collision on 2021-01-03: 2.5828 mg/dL vs 1.33 mg/dL.",
                        "citations": [
                            {"id": "e169", "fields": ["valueQuantity/value", "effectiveDateTime"]},
                            {"id": "e192", "fields": ["valueQuantity/value", "effectiveDateTime"]},
                        ],
                    },
                ],
                "gaps": [],
            })

        # Stratified graph packing saves ~700 Patient JSON tokens, so all 12 fit at 2048; test truncation at 1024.
        stanley_copy = {**self.stanley_state, "unit_tokens": {}}
        agent = ContextRouterAgent(
            router=FakeRouter("temporal_lab_trend", ["Observation"]),
            budget_tokenizer=WordTokenizer(),
            generation_config=self.gen_config,
            provider_config={"backend": "portkey", "api_key": "test"},
            llm_caller=caller,
        )
        res = agent.run(stanley_copy, "Earliest and latest creatinine and collisions?", budget=1024, call_id="v8-prio")
        self.assertEqual(res["status"], "passed_integrity", res["verification"])
        self.assertLessEqual(res["pack"]["tokens"], 1024)
        # Verify truncation actually occurred (< 12 series entries fit), yet all 4 endpoints/collisions survived
        for critical in (53, 559, 169, 192):
            self.assertIn(critical, res["pack"]["entries"])
        self.assertLess(res["certificate"]["packed_matched_count"], 12)

    def test_agent_v8_skips_unfiltered_round2_temporal_extremes_on_unindexed_query(self):
        from retrieval.fhir_tools import query_unindexed_resources

        newest_claim = query_unindexed_resources(self.stanley_state["snapshot"], ["Claim"], max_entries=1)["units"][0]
        claim_idx = newest_claim["entry_index"]
        claim_res = newest_claim["fields"]
        claim_id = f"e{claim_idx}"

        def caller(req, call_id, provider_config=None):
            if call_id.endswith("-plan"):
                return _mock_llm_resp({
                    "expanded_terms": [],
                    "tool_calls": [{"tool": "query_unindexed_resources", "args": {"resource_types": ["Claim"], "max_entries": 5}}],
                    "needs_hybrid_fallback": False,
                    "rationale": "Fetch unindexed Claim records.",
                })
            return _mock_llm_resp({
                "claims": [{
                    "text": f"Claim {claim_id} has status {claim_res['status']}.",
                    "citations": [{"id": claim_id, "fields": ["status"]}],
                }],
                "gaps": [],
            })

        # Even if router mispredicts temporal_lab_trend, unfiltered Round-2 temporal_extremes must NOT fire.
        agent = ContextRouterAgent(
            router=FakeRouter("temporal_lab_trend", ["Observation"]),
            budget_tokenizer=WordTokenizer(),
            generation_config=self.gen_config,
            provider_config={"backend": "portkey", "api_key": "test"},
            llm_caller=caller,
        )
        res = agent.run(self.stanley_state, "How many unindexed Claim billing records exist?", budget=4096, call_id="v8-unidx")
        self.assertEqual(res["status"], "passed_integrity", res["verification"])
        self.assertEqual([t["tool"] for t in res["tool_trace"]], ["query_unindexed_resources"])
        self.assertLessEqual(res["pack"]["tokens"], 4096)
        self.assertIn(claim_idx, res["pack"]["entries"])

    def test_agent_v9_deduplicates_discover_plus_filter_temporal_extremes(self):
        def caller(req, call_id, provider_config=None):
            if call_id.endswith("-plan"):
                return _mock_llm_resp({
                    "expanded_terms": ["creatinine", "blood creatinine"],
                    "tool_calls": [
                        {"tool": "discover_patient_codes", "args": {"expanded_terms": ["creatinine"], "resource_types": ["Observation"]}},
                        {"tool": "filter_resources", "args": {"resource_types": ["Observation"], "text_terms": ["creatinine"]}},
                        {"tool": "temporal_extremes", "args": {}},
                    ],
                    "needs_hybrid_fallback": False,
                    "rationale": "Run discover + filter + temporal_extremes without duplication.",
                })
            return _mock_llm_resp({
                "claims": [
                    {
                        "text": "Earliest creatinine was 1.27 mg/dL on 2016-12-25 and latest was 2.6491 mg/dL on 2026-01-23 (delta 1.3791 mg/dL).",
                        "citations": [
                            {"id": "e53", "fields": ["valueQuantity/value", "effectiveDateTime"]},
                            {"id": "e559", "fields": ["valueQuantity/value", "effectiveDateTime"]},
                        ],
                    }
                ],
                "gaps": [],
            })

        agent = ContextRouterAgent(
            router=FakeRouter("temporal_lab_trend", ["Observation"]),
            budget_tokenizer=WordTokenizer(),
            generation_config=self.gen_config,
            provider_config={"backend": "portkey", "api_key": "test"},
            llm_caller=caller,
        )
        res = agent.run(self.stanley_state, "Report creatinine endpoints and delta.", budget=4096, call_id="v9-dedup")
        self.assertEqual(res["status"], "passed_integrity", res["verification"])
        te_steps = [s for s in res["tool_trace"] if s["tool"] == "temporal_extremes"]
        self.assertEqual(len(te_steps), 1)
        s = te_steps[0]["series"][0]
        self.assertEqual(s["count"], 12)
        self.assertEqual(s["delta_status"], "computed")
        self.assertEqual(s["delta"], "1.3791")

    def test_agent_prioritizes_active_and_recent_under_tight_budget(self):
        def caller(req, call_id, provider_config=None):
            if call_id.endswith("-plan"):
                return _mock_llm_resp({
                    "expanded_terms": [],
                    "tool_calls": [{"tool": "filter_resources", "args": {"resource_types": ["MedicationRequest"]}}],
                    "needs_hybrid_fallback": False,
                    "rationale": "Filter medication requests.",
                })
            return _mock_llm_resp({
                "claims": [{
                    "text": "Active Simvastatin 10 MG Oral Tablet ordered on 2026-01-23.",
                    "citations": [{"id": "e577", "fields": ["medicationCodeableConcept/text", "authoredOn", "status"]}],
                }],
                "gaps": [],
            })

        agent = ContextRouterAgent(
            router=FakeRouter("medication_allergy_check", ["MedicationRequest"]),
            budget_tokenizer=WordTokenizer(),
            generation_config=self.gen_config,
            provider_config={"backend": "portkey", "api_key": "test"},
            llm_caller=caller,
        )
        res = agent.run({**self.stanley_state, "unit_tokens": {}}, "What active or recent medications does the patient take?", budget=2048, call_id="pr1-recent")
        self.assertEqual(res["status"], "passed_integrity", res["verification"])
        self.assertEqual(res["pack"]["entries"][1], 577)  # right after Patient banner e0
        self.assertLess(len([e for e in res["pack"]["entries"] if e in (res["tool_trace"][0]["entries"])]), 7)

    def test_tier2_verifier_scoping_unitless_bp_and_delta_sign(self):
        snap = self.stanley_state["snapshot"]
        selected_lab = [u for u in self.stanley_state["projection_v2"]["units"] if u["entry_index"] in (53, 559)]
        fake_cert = {"raw_bundle_type_counts": {"Claim": 31, "Condition": 9}}
        fake_trace = [{
            "tool": "temporal_extremes",
            "series": [
                {"code": "38483-4", "count": 12, "delta": "1.3791", "entries": [53, 559], "earliest": {"id": "e53", "value": "1.27"}, "latest": {"id": "e559", "value": "2.6491"}, "collisions": []},
                {"code": "4548-4", "count": 5, "delta": "-0.5", "entries": [999], "earliest": {"id": "e999", "value": "7.5"}, "latest": {"id": "e999", "value": "7.0"}, "collisions": []},
            ],
        }]

        # 1) Certificate raw counts must NOT whitelist hallucinated numbers
        leaked_cert_num = json.dumps({
            "claims": [{
                "text": "Creatinine was 31 mg/dL on 2026-01-23.",
                "citations": [{"id": "e559", "fields": ["valueQuantity/value", "effectiveDateTime"]}],
            }],
            "gaps": [],
        })
        res_leak = verify_answer(leaked_cert_num, snap, selected_lab, certificate=fake_cert, tool_trace=fake_trace)
        self.assertFalse(res_leak["tier2_passed"])

        # 2) Unitless clinical integer must be caught
        unitless_bad = json.dumps({
            "claims": [{
                "text": "Patient had 4 active readings up to 2026-01-23.",
                "citations": [{"id": "e559", "fields": ["valueQuantity/value", "effectiveDateTime"]}],
            }],
            "gaps": [],
        })
        res_unitless = verify_answer(unitless_bad, snap, selected_lab, certificate=fake_cert, tool_trace=fake_trace)
        self.assertFalse(res_unitless["tier2_passed"])

        # 3) Direction/sign mismatch fails, valid negative decrease passes
        sign_flip = json.dumps({
            "claims": [{
                "text": "Creatinine decreased by 1.3791 mg/dL through 2026-01-23.",
                "citations": [
                    {"id": "e53", "fields": ["valueQuantity/value", "effectiveDateTime"]},
                    {"id": "e559", "fields": ["valueQuantity/value", "effectiveDateTime"]},
                ],
            }],
            "gaps": [],
        })
        res_flip = verify_answer(sign_flip, snap, selected_lab, tool_trace=fake_trace)
        self.assertFalse(res_flip["tier2_passed"])

        # Negative series: claiming increase conflicts with delta -0.5; claiming decrease passes
        neg_unit = {
            "id": "e999",
            "entry_index": 999,
            "fields": {"resourceType": "Observation", "code": {"coding": [{"code": "4548-4"}]}, "effectiveDateTime": "2025-01-01", "valueQuantity": {"value": 7.0}},
        }
        class FakeSnap:
            def __init__(self, doc):
                self.document = doc
        fake_snap = FakeSnap({"entry": [{} for _ in range(1000)]})
        fake_snap.document["entry"][999] = {"resource": neg_unit["fields"]}

        up_on_neg = json.dumps({
            "claims": [{"text": "HbA1c 4548-4 increased by 0.5 % on 2025-01-01.", "citations": [{"id": "e999", "fields": ["valueQuantity/value", "effectiveDateTime"]}]}],
            "gaps": [],
        })
        self.assertFalse(verify_answer(up_on_neg, fake_snap, [neg_unit], tool_trace=fake_trace)["tier2_passed"])

        down_on_neg = json.dumps({
            "claims": [{"text": "HbA1c 4548-4 decreased by 0.5 % on 2025-01-01.", "citations": [{"id": "e999", "fields": ["valueQuantity/value", "effectiveDateTime"]}]}],
            "gaps": [],
        })
        self.assertTrue(verify_answer(down_on_neg, fake_snap, [neg_unit], tool_trace=fake_trace)["tier2_passed"])

        # 4) Blood pressure ratios (good passes, hallucinated fails)
        bp_unit = next(u for u in self.stanley_state["projection_v2"]["units"] if u["fields"].get("resourceType") == "Observation" and u["fields"].get("component"))
        bp_good = json.dumps({
            "claims": [{
                "text": "Blood pressure was 102/77 mm[Hg] on 2016-12-25.",
                "citations": [{"id": bp_unit["id"], "fields": ["component/0/valueQuantity/value", "component/1/valueQuantity/value", "effectiveDateTime"]}],
            }],
            "gaps": [],
        })
        self.assertTrue(verify_answer(bp_good, snap, [bp_unit])["all_passed"])

        bp_bad = json.dumps({
            "claims": [{
                "text": "Blood pressure was 180/110 on 2016-12-25.",
                "citations": [{"id": bp_unit["id"], "fields": ["component/0/valueQuantity/value", "component/1/valueQuantity/value", "effectiveDateTime"]}],
            }],
            "gaps": [],
        })
        self.assertFalse(verify_answer(bp_bad, snap, [bp_unit])["tier2_passed"])

    def test_agent_conditional_allergy_pack_16k_budget_and_tiered_models(self):
        from answer_demo.agent import _is_protected_header_line
        from data_eda.splits import get_split_patients
        from retrieval.fhir_tools import safety_context

        indira_row = next(p for p in get_split_patients("development") if "Indira327" in p["path"])
        indira_snap = Snapshot(indira_row["path"], indira_row["sha256"])
        indira_proj = project(indira_snap, schema="v2")
        indira_units = indira_proj["units"]
        indira_state = {
            "case": {"patient_id": indira_row["patient_id"], "source_path": indira_row["path"], "source_sha256": indira_row["sha256"]},
            "snapshot": indira_snap,
            "projection_v2": indira_proj,
            "fragments_v2": [{"entry_index": u["entry_index"]} for u in indira_units],
            "bm25_v2": BM25([render_units([u]) for u in indira_units]),
            "unit_tokens": {},
            "_precomputed_query_vector": None,
        }
        safety = safety_context(indira_proj, indira_snap)
        self.assertGreater(safety["allergy_count"], 1)
        allergy_set = set(safety["allergy_entries"])

        seen_models = []

        def tiered_caller(req, call_id, provider_config=None):
            seen_models.append((call_id, req["model"]))
            model_used = req["model"]
            if call_id.endswith("-plan"):
                content = {
                    "expanded_terms": ["creatinine", "38483-4"],
                    "tool_calls": [{"tool": "temporal_extremes", "args": {}}],
                    "needs_hybrid_fallback": False,
                    "rationale": "Check lab trends.",
                }
            else:
                content = {"claims": [], "gaps": ["No 38483-4 readings reported in test mock."]}
            return {
                "model": model_used,
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(content)}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125},
            }

        tiered_cfg = {
            "backend": "openai",
            "api_key": "sk-test",
            "model": "gpt-strong",
            "fast_model": "gpt-fast",
        }
        agent = ContextRouterAgent(
            router=FakeRouter("temporal_lab_trend", ["Observation"]),
            budget_tokenizer=WordTokenizer(),
            generation_config=self.gen_config,
            provider_config=tiered_cfg,
            llm_caller=tiered_caller,
        )
        res_lab = agent.run({**indira_state, "unit_tokens": {}}, "What are the earliest and latest creatinine values?", budget=16384, call_id="indira-lab")
        self.assertEqual(res_lab["status"], "passed_integrity")
        self.assertIn(("icr-indira-lab-plan", "gpt-fast"), seen_models)
        self.assertIn(("icr-indira-lab-sum", "gpt-strong"), seen_models)
        # Safety banner stays in header, while full AllergyIntolerance JSON is NOT injected for lab query
        self.assertIn("[SAFETY CONTEXT]", res_lab["pack"]["text"])
        self.assertFalse(set(res_lab["pack"]["entries"]) & allergy_set)

        # Medication/allergy query MUST still pack full AllergyIntolerance JSON entries
        res_med = ContextRouterAgent(
            router=FakeRouter("medication_allergy_check", ["MedicationRequest", "AllergyIntolerance"]),
            budget_tokenizer=WordTokenizer(),
            generation_config=self.gen_config,
            provider_config=tiered_cfg,
            llm_caller=tiered_caller,
        ).run({**indira_state, "unit_tokens": {}}, "Does this patient have recorded allergies?", budget=4096, call_id="indira-allergy")
        self.assertTrue(set(res_med["pack"]["entries"]) & allergy_set)

        # Collision line protection helper check
        self.assertTrue(_is_protected_header_line("Series 38483-4: SAME-TIME COLLISION retained: 2021-01-03"))
        self.assertFalse(_is_protected_header_line("filter_resources(resource_types=['Condition']): scanned 10 -> 2 matched"))


if __name__ == "__main__":
    unittest.main()
