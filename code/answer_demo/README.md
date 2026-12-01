# `answer_demo/` — Planning, Multi-Backbone Generation & 3-Tier Verification

Implements TRACE's end-to-end clinical reasoning agent and verification pipeline:

- `agent.py`: `ContextRouterAgent` orchestrating graph caching, high-confidence System One planner bypass, `GraphOp` execution, stratified packing, cited generation, and bounded 1-shot repair.
- `planner.py`: Structured JSON `GraphOp` planner with deterministic fallback.
- `generation.py` & `generation_gateway.py`: Grounded generation prompts, Tier-1 RFC 6901 + `#cert_N` citation resolution (`check_answer()`), and multi-backbone LLM gateway (OpenAI / Bedrock / Portkey / local Qwen3).
- `verifier.py`: Tier-2 exact `Decimal`, date, and negation-polarity checks plus Tier-3 local `DeBERTa-v3-large` NLI semantic entailment (`LocalNLIVerifier`).
- `eval_milestone3_part_b.py`: Locked multi-model held-out Synthea & real-world MIMIC-IV evaluation harness.
