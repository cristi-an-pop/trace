import copy
import json
import re
import threading
import time
import uuid
from collections import OrderedDict
from typing import Any, Literal, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from answer_demo.generation import request_for
from answer_demo.generation_gateway import resolve_provider_config, validate_llm_response


ORCHESTRATOR_SYSTEM_PROMPT = """You are the CONVERSATIONAL ORCHESTRATOR for an evidence-verified HL7 FHIR clinical assistant.
Given patient overview context, conversation history, already-verified facts from this thread, and the latest user message, choose the single best next action.

Return ONLY valid JSON with these exact keys:
{
  "action": "direct_chat" | "chart_lookup" | "chart_lookup_and_discuss",
  "standalone_question": "<self-contained clinical chart question when action uses chart data, else empty string>",
  "reply": "<helpful conversational reply ONLY when action is direct_chat, else empty string>",
  "reason": "<brief 1-sentence reason>"
}

Action rules:
1. "direct_chat": Use for greetings, pleasantries, meta-questions about this conversation (e.g. "what was my last question?", "what can you check?"), or general medical questions that do not need a new lookup of this patient's FHIR records. Reply naturally using conversation_history, patient_summary, safety_banner, and verified_thread_facts. NEVER invent unverified patient facts; if discussing general medical knowledge, state briefly that it is general context and not clinical advice.
2. "chart_lookup": Use whenever answering accurately requires checking or retrieving records from the patient's FHIR bundle (labs, medications, allergies, conditions, encounters, notes, summaries, billing claims). Resolve pronouns or ellipsis using conversation_history into a clear standalone_question.
3. "chart_lookup_and_discuss": Use when the user wants both verified facts from the patient's chart AND clinical interpretation, reasoning, or significance discussion. Provide a clear standalone_question to fetch the verified chart evidence first.
"""

COMMENTARY_SYSTEM_PROMPT = """You are the CLINICAL COMMENTARY assistant for an evidence-verified clinical workspace.
The verified patient chart facts and citations have already been extracted separately and will be shown verbatim above your note.

Return ONLY valid JSON with this exact shape:
{
  "clinical_context": "<concise general medical interpretation and context grounded in the verified chart facts, clearly noting it is general medical context rather than clinical advice>"
}

Rules:
- Never contradict or alter the verified chart facts or invent new patient dates, measurements, medications, or diagnoses.
- Focus on explaining what these verified findings generally represent clinically, common differential considerations, or sensible follow-up topics for a clinician.
"""

VALID_ACTIONS = {"direct_chat", "chart_lookup", "chart_lookup_and_discuss"}
COMMENTARY_TAG = "[UNVERIFIED GENERAL COMMENTARY — DO NOT CITE AS PATIENT FACT]"
_COMMENTARY_STRIP_RE = re.compile(
    r"\[UNVERIFIED GENERAL COMMENTARY[^\]]*\].*",
    re.IGNORECASE | re.DOTALL,
)
_DIRECT_CHAT_HINT_RE = re.compile(
    r"^(?:hi+|hello+|hey+|good\s+(?:morning|afternoon|evening)|thank(?:s|\s+you)|thx|bye|goodbye|help)\b"
    r"|\b(?:last\s+question|previous\s+question|what\s+can\s+you|who\s+are\s+you)\b",
    re.IGNORECASE,
)
_DISCUSS_HINT_RE = re.compile(
    r"\b(?:what\s+do\s+you\s+think|interpret\w*|explain|significan\w*|clinical\s+context|discuss|recommend\w*"
    r"|differential|implication\w*|what\s+does|why\s+(?:is|are|was|did)|should\s+|opinion|worried)\b",
    re.IGNORECASE,
)


def _should_fast_path_turn1(
    user_q: str,
    prior_msgs: list[dict[str, str]],
    router_pred: dict[str, Any] | None = None,
) -> bool:
    """Bypass Orchestrator LLM only when router is confident this is a clinical chart lookup."""
    if prior_msgs:
        return False
    clean = (user_q or "").strip()
    if not clean:
        return False
    if _DIRECT_CHAT_HINT_RE.search(clean) or _DISCUSS_HINT_RE.search(clean):
        return False
    if router_pred is None:
        return False
    if router_pred.get("fallback_to_hybrid"):
        return False
    return float(router_pred.get("family_confidence", 0.0)) >= 0.70 or bool(router_pred.get("is_multi_intent"))


class ChatGraphState(TypedDict, total=False):
    thread_id: str
    patient_id: str
    last_patient_id: str
    patient_name: str
    patient_summary: str
    safety_banner: str
    mode: str
    budget: str
    user_question: str
    client_history: list[dict[str, str]]
    messages: list[dict[str, str]]
    verified_thread_facts: list[str]
    route_decision: dict[str, Any]
    standalone_question: str
    orchestrator_cost_usd: float
    commentary_cost_usd: float
    chart_result: dict[str, Any] | None
    clinical_context: str
    final_payload: dict[str, Any] | None


def _parse_json_object(raw_text: str) -> dict[str, Any]:
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty JSON response")
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip().startswith("```"):
            text = "\n".join(lines[1:-1]).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            raise
        parsed = json.loads(text[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Expected JSON object")
    return parsed


def _normalize_history(
    raw_history: list[dict[str, Any]] | None,
    patient_id: str | None = None,
    strict_patient_match: bool = False,
) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for item in raw_history or []:
        if not isinstance(item, dict):
            continue
        item_pid = item.get("patient_id")
        if patient_id:
            if item_pid is not None and str(item_pid).strip() and str(item_pid).strip() != patient_id:
                continue
            if strict_patient_match and not item_pid:
                continue
        role = str(item.get("role") or "user").strip().lower()
        if role not in {"user", "assistant"}:
            role = "user"
        content = _COMMENTARY_STRIP_RE.sub("", str(item.get("content") or "")).strip()
        if content:
            entry = {"role": role, "content": content[:1200]}
            if item_pid:
                entry["patient_id"] = str(item_pid).strip()
            out.append(entry)
    return out[-16:]


def _append_turn_messages(
    prior_msgs: list[dict[str, str]],
    user_q: str,
    assistant_reply: str,
    patient_id: str | None = None,
) -> list[dict[str, str]]:
    msgs = list(prior_msgs)
    u_entry = {"role": "user", "content": user_q}
    if patient_id:
        u_entry["patient_id"] = patient_id
    msgs.append(u_entry)
    if assistant_reply.strip():
        a_entry = {"role": "assistant", "content": assistant_reply.strip()[:1600]}
        if patient_id:
            a_entry["patient_id"] = patient_id
        msgs.append(a_entry)
    return msgs[-20:]


def _claims_summary_text(answer: dict[str, Any] | None) -> str:
    claims = (answer or {}).get("claims") or []
    parts = [str(c.get("text") or c.get("statement") or "").strip() for c in claims if isinstance(c, dict)]
    return " ".join(p for p in parts if p)


def _merge_verified_facts(existing: list[str], answer: dict[str, Any] | None) -> list[str]:
    merged = list(existing)
    seen = set(merged)
    for c in (answer or {}).get("claims") or []:
        if not isinstance(c, dict):
            continue
        txt = str(c.get("text") or c.get("statement") or "").strip()
        if txt and txt not in seen:
            seen.add(txt)
            merged.append(txt[:500])
    return merged[-24:]


class BoundedMemorySaver(MemorySaver):
    """Thread-safe LangGraph MemorySaver bounded by max_threads (LRU) and ttl_seconds."""

    def __init__(self, max_threads: int = 256, ttl_seconds: float = 3600.0, clock=None):
        super().__init__()
        self.max_threads = max(int(max_threads), 1)
        self.ttl_seconds = float(ttl_seconds)
        self._clock = clock or time.monotonic
        self._thread_lock = threading.RLock()
        self._last_seen: OrderedDict[str, float] = OrderedDict()
        self._per_thread_locks: dict[str, threading.RLock] = {}

    def thread_lock(self, thread_id: str) -> threading.RLock:
        with self._thread_lock:
            lock = self._per_thread_locks.get(thread_id)
            if lock is None:
                lock = threading.RLock()
                self._per_thread_locks[thread_id] = lock
            return lock

    def _evict_locked(self, now: float) -> None:
        if self.ttl_seconds >= 0:
            expired = [tid for tid, ts in self._last_seen.items() if (now - ts) > self.ttl_seconds]
            for tid in expired:
                self._last_seen.pop(tid, None)
                self._per_thread_locks.pop(tid, None)
                super().delete_thread(tid)
        while len(self._last_seen) > self.max_threads:
            oldest_tid, _ = self._last_seen.popitem(last=False)
            self._per_thread_locks.pop(oldest_tid, None)
            super().delete_thread(oldest_tid)

    def _touch_locked(self, thread_id: str, now: float) -> None:
        self._last_seen[thread_id] = now
        self._last_seen.move_to_end(thread_id)
        self._evict_locked(now)

    def active_thread_count(self) -> int:
        with self._thread_lock:
            self._evict_locked(self._clock())
            return len(self._last_seen)

    def get_tuple(self, config: RunnableConfig):
        thread_id = config["configurable"]["thread_id"]
        now = self._clock()
        with self._thread_lock:
            self._evict_locked(now)
            if thread_id not in self._last_seen:
                return None
            self._touch_locked(thread_id, now)
            return super().get_tuple(config)

    def put(self, config: RunnableConfig, checkpoint, metadata, new_versions):
        thread_id = config["configurable"]["thread_id"]
        now = self._clock()
        with self._thread_lock:
            self._evict_locked(now)
            result = super().put(config, checkpoint, metadata, new_versions)
            self._touch_locked(thread_id, now)
            return result

    def put_writes(self, config: RunnableConfig, writes, task_id: str, task_path: str = ""):
        thread_id = config["configurable"]["thread_id"]
        now = self._clock()
        with self._thread_lock:
            self._evict_locked(now)
            super().put_writes(config, writes, task_id, task_path=task_path)
            self._touch_locked(thread_id, now)

    def list(self, config: RunnableConfig | None, *, filter=None, before=None, limit=None):
        now = self._clock()
        with self._thread_lock:
            self._evict_locked(now)
            return list(super().list(config, filter=filter, before=before, limit=limit))

    def delete_thread(self, thread_id: str) -> None:
        with self._thread_lock:
            self._last_seen.pop(thread_id, None)
            self._per_thread_locks.pop(thread_id, None)
            super().delete_thread(thread_id)


def build_chat_graph(
    engine: Any,
    max_threads: int = 256,
    ttl_seconds: float = 3600.0,
    clock=None,
    enable_turn1_fast_path: bool = True,
):
    """Build the 3-node LangGraph conversational orchestrator backed by BoundedMemorySaver."""

    def orchestrate(state: ChatGraphState, config: RunnableConfig) -> dict[str, Any]:
        emit = (config.get("configurable") or {}).get("emit")
        user_q = (state.get("user_question") or "").strip()
        patient_id = state.get("patient_id")
        last_patient_id = state.get("last_patient_id")
        checkpointed = list(state.get("messages") or [])
        same_patient = patient_id == last_patient_id
        switched_patient = bool(last_patient_id) and not same_patient
        if checkpointed and same_patient:
            prior_msgs = checkpointed
            prior_facts = list(state.get("verified_thread_facts") or [])
        else:
            prior_msgs = _normalize_history(
                state.get("client_history"),
                patient_id=patient_id,
                strict_patient_match=switched_patient,
            )
            if prior_msgs and prior_msgs[-1]["role"] == "user" and prior_msgs[-1]["content"].strip().lower() == user_q.lower():
                prior_msgs = prior_msgs[:-1]
            prior_facts = []

        pre_router_pred = None
        if (
            enable_turn1_fast_path
            and not prior_msgs
            and user_q
            and not _DIRECT_CHAT_HINT_RE.search(user_q)
            and not _DISCUSS_HINT_RE.search(user_q)
            and getattr(engine, "router", None) is not None
        ):
            try:
                pstate = engine.get_patient_state(state["patient_id"])
                qvec, vr = engine._encode_query_fast(user_q, pstate["snapshot"].sha256)
                eff_qvec = None if (vr or {}).get("fallback_zero_vec") else qvec
                pre_router_pred = engine._predict_router_safe(user_q, eff_qvec, vr)
            except Exception:
                pre_router_pred = None

        if enable_turn1_fast_path and _should_fast_path_turn1(user_q, prior_msgs, router_pred=pre_router_pred):
            if emit:
                emit("orchestrate", {"status": "fast_path_chart_lookup", "bypassed_llm": True})
            route_decision = {
                "action": "chart_lookup",
                "reason": "turn1_fast_path",
                "fallback": False,
                "fast_path": True,
            }
            return {
                "last_patient_id": patient_id,
                "messages": prior_msgs,
                "verified_thread_facts": prior_facts,
                "route_decision": route_decision,
                "standalone_question": user_q,
                "orchestrator_cost_usd": 0.0,
                "commentary_cost_usd": 0.0,
                "chart_result": None,
                "clinical_context": "",
                "final_payload": None,
            }

        if emit:
            emit("orchestrate", {"status": "routing_conversation"})

        provider_cfg = resolve_provider_config(role="orchestrator")
        active_cfg = {**engine.generation_config, "model": provider_cfg["model"]}

        orch_context = {
            "patient_name": state.get("patient_name", ""),
            "patient_summary": state.get("patient_summary", ""),
            "safety_banner": state.get("safety_banner", ""),
            "verified_thread_facts": prior_facts[-12:],
            "conversation_history": [{"role": m["role"], "content": m["content"]} for m in prior_msgs[-10:]],
            "user_question": user_q,
        }

        try:
            req = request_for(
                user_q,
                json.dumps(orch_context, ensure_ascii=False),
                active_cfg,
                system_prompt=ORCHESTRATOR_SYSTEM_PROMPT,
            )
            raw = engine.llm_caller(req, f"webapp-orch-{uuid.uuid4().hex[:8]}", provider_config=provider_cfg)
            content, accounting = validate_llm_response(raw, req, active_cfg, provider_config=provider_cfg)
            orch_cost = float(accounting.get("provider_cost_upper_estimate_usd") or 0.0)
            parsed = _parse_json_object(content)
            action = str(parsed.get("action") or "").strip()
            if action not in VALID_ACTIONS:
                raise ValueError(f"Unsupported orchestrator action: {action}")
            reason = str(parsed.get("reason") or "").strip()
            route_decision = {"action": action, "reason": reason, "fallback": False}

            if action == "direct_chat":
                reply = str(parsed.get("reply") or "").strip()
                if not reply:
                    raise ValueError("Empty reply for direct_chat")
                next_msgs = _append_turn_messages(prior_msgs, user_q, reply, patient_id=patient_id)
                final_payload = {
                    "session_id": f"sess-{uuid.uuid4().hex[:10]}",
                    "mode": state.get("mode", "agent"),
                    "turn_type": "direct_chat",
                    "patient_id": state["patient_id"],
                    "patient_name": state.get("patient_name", ""),
                    "question": user_q,
                    "status": "conversational",
                    "route_decision": route_decision,
                    "answer": {"claims": [{"text": reply, "citations": []}], "gaps": []},
                    "tool_trace": [],
                    "certificate": None,
                    "ui_blocks": [],
                    "citation_previews": {},
                    "ui_widgets": None,
                    "evidence_graph": None,
                    "provider_cost_upper_estimate_usd": orch_cost,
                }
                return {
                    "last_patient_id": state["patient_id"],
                    "messages": next_msgs,
                    "verified_thread_facts": prior_facts,
                    "route_decision": route_decision,
                    "standalone_question": "",
                    "orchestrator_cost_usd": orch_cost,
                    "commentary_cost_usd": 0.0,
                    "chart_result": None,
                    "clinical_context": "",
                    "final_payload": final_payload,
                }

            standalone_q = str(parsed.get("standalone_question") or "").strip() or user_q
            return {
                "last_patient_id": state["patient_id"],
                "messages": prior_msgs,
                "verified_thread_facts": prior_facts,
                "route_decision": route_decision,
                "standalone_question": standalone_q,
                "orchestrator_cost_usd": orch_cost,
                "commentary_cost_usd": 0.0,
                "chart_result": None,
                "clinical_context": "",
                "final_payload": None,
            }
        except Exception as err:
            # Fail-safe directly into verified_chart_agent with the raw user question.
            fallback_decision = {
                "action": "chart_lookup",
                "reason": f"orchestrator_fallback: {type(err).__name__}",
                "fallback": True,
            }
            return {
                "last_patient_id": state["patient_id"],
                "messages": prior_msgs,
                "verified_thread_facts": prior_facts,
                "route_decision": fallback_decision,
                "standalone_question": user_q,
                "orchestrator_cost_usd": 0.0,
                "commentary_cost_usd": 0.0,
                "chart_result": None,
                "clinical_context": "",
                "final_payload": None,
            }

    def route_after_orchestrate(state: ChatGraphState) -> Literal["verified_chart_agent", "__end__"]:
        action = (state.get("route_decision") or {}).get("action")
        if action == "direct_chat" and state.get("final_payload") is not None:
            return END
        return "verified_chart_agent"

    def verified_chart_agent(state: ChatGraphState, config: RunnableConfig) -> dict[str, Any]:
        emit = (config.get("configurable") or {}).get("emit")
        patient_state = engine.get_patient_state(state["patient_id"])
        if emit:
            emit(
                "verify_hash",
                {
                    "patient_id": patient_state["meta"]["patient_id"],
                    "patient_name": patient_state["meta"]["name"],
                    "sha256": patient_state["snapshot"].sha256,
                    "verified": True,
                },
            )
            emit(
                "safety_context",
                {
                    "banner_text": patient_state["safety"]["banner_text"],
                    "allergy_count": patient_state["safety"]["allergy_count"],
                },
            )

        user_q = (state.get("user_question") or "").strip()
        standalone_q = (state.get("standalone_question") or user_q).strip() or user_q
        rewritten = standalone_q if standalone_q.lower() != user_q.lower() else None

        payload = engine._execute_verified_chart_pipeline(
            patient_state,
            effective_q=standalone_q,
            display_q=user_q,
            mode=state.get("mode", "agent"),
            budget=state.get("budget", "4096"),
            emit=emit,
            rewritten_question=rewritten,
        )
        orch_cost = float(state.get("orchestrator_cost_usd") or 0.0)
        payload["provider_cost_upper_estimate_usd"] = round(
            float(payload.get("provider_cost_upper_estimate_usd") or 0.0) + orch_cost,
            6,
        )
        route_decision = state.get("route_decision") or {"action": "chart_lookup", "fallback": False}
        payload["route_decision"] = route_decision

        next_facts = _merge_verified_facts(list(state.get("verified_thread_facts") or []), payload.get("answer"))
        action = route_decision.get("action")

        if action == "chart_lookup_and_discuss":
            return {
                "last_patient_id": state["patient_id"],
                "verified_thread_facts": next_facts,
                "chart_result": payload,
                "final_payload": None,
            }

        payload["turn_type"] = "chart_lookup"
        summary = _claims_summary_text(payload.get("answer"))
        next_msgs = _append_turn_messages(list(state.get("messages") or []), user_q, summary, patient_id=state["patient_id"])
        return {
            "last_patient_id": state["patient_id"],
            "messages": next_msgs,
            "verified_thread_facts": next_facts,
            "chart_result": payload,
            "final_payload": payload,
        }

    def route_after_chart(state: ChatGraphState) -> Literal["clinical_commentary", "__end__"]:
        action = (state.get("route_decision") or {}).get("action")
        if action == "chart_lookup_and_discuss":
            return "clinical_commentary"
        return END

    def clinical_commentary(state: ChatGraphState, config: RunnableConfig) -> dict[str, Any]:
        emit = (config.get("configurable") or {}).get("emit")
        if emit:
            emit("commentary", {"status": "generating_clinical_context"})

        final_payload = copy.deepcopy(state.get("chart_result") or {})
        user_q = (state.get("user_question") or "").strip()
        prior_msgs = list(state.get("messages") or [])
        claims_summary = _claims_summary_text(final_payload.get("answer"))

        clinical_context = ""
        commentary_cost = 0.0
        try:
            provider_cfg = resolve_provider_config(role="commentary")
            active_cfg = {**engine.generation_config, "model": provider_cfg["model"]}
            evidence_payload = {
                "safety_banner": state.get("safety_banner", ""),
                "conversation_history": [{"role": m["role"], "content": m["content"]} for m in prior_msgs[-6:]],
                "verified_claims": [
                    str(c.get("text") or c.get("statement") or "").strip()
                    for c in ((final_payload.get("answer") or {}).get("claims") or [])
                    if isinstance(c, dict)
                ],
                "user_question": user_q,
            }
            req = request_for(
                user_q,
                json.dumps(evidence_payload, ensure_ascii=False),
                active_cfg,
                system_prompt=COMMENTARY_SYSTEM_PROMPT,
            )
            raw = engine.llm_caller(req, f"webapp-comm-{uuid.uuid4().hex[:8]}", provider_config=provider_cfg)
            content, accounting = validate_llm_response(raw, req, active_cfg, provider_config=provider_cfg)
            commentary_cost = float(accounting.get("provider_cost_upper_estimate_usd") or 0.0)
            parsed = _parse_json_object(content)
            ctx_val = str(parsed.get("clinical_context") or "").strip()
            if ctx_val:
                clinical_context = ctx_val
        except Exception:
            clinical_context = ""

        final_payload["turn_type"] = "chart_lookup_and_discuss"
        final_payload["route_decision"] = state.get("route_decision") or {"action": "chart_lookup_and_discuss"}
        final_payload["provider_cost_upper_estimate_usd"] = round(
            float(final_payload.get("provider_cost_upper_estimate_usd") or 0.0) + commentary_cost,
            6,
        )
        if clinical_context:
            ans = dict(final_payload.get("answer") or {})
            ans["clinical_context"] = f"{COMMENTARY_TAG}\n{clinical_context}"
            ans["clinical_context_unverified"] = True
            final_payload["answer"] = ans

        # Store ONLY verified chart claims in checkpointed conversation history & thread facts; never mix unverified commentary.
        next_msgs = _append_turn_messages(prior_msgs, user_q, claims_summary, patient_id=state["patient_id"])
        return {
            "last_patient_id": state["patient_id"],
            "messages": next_msgs,
            "clinical_context": clinical_context,
            "commentary_cost_usd": commentary_cost,
            "final_payload": final_payload,
        }

    builder = StateGraph(ChatGraphState)
    builder.add_node("orchestrate", orchestrate)
    builder.add_node("verified_chart_agent", verified_chart_agent)
    builder.add_node("clinical_commentary", clinical_commentary)

    builder.add_edge(START, "orchestrate")
    builder.add_conditional_edges("orchestrate", route_after_orchestrate)
    builder.add_conditional_edges("verified_chart_agent", route_after_chart)
    builder.add_edge("clinical_commentary", END)

    checkpointer = BoundedMemorySaver(
        max_threads=max_threads,
        ttl_seconds=ttl_seconds,
        clock=clock,
    )
    if hasattr(engine, "__dict__"):
        engine._checkpointer = checkpointer
    return builder.compile(checkpointer=checkpointer)
