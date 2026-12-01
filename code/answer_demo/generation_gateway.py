import copy
import hashlib
import json
import os
import random
import threading
import time
from collections import deque
from decimal import Decimal

import httpx

from .generation import reserve_attempt, validate_response


BASE_URL = "https://portkey.syngenta.com/v1"
PROVIDER = "@bedrock-aifoundry-euc1-001"
MODEL = "global.openai.gpt-6-luna"

SUPPORTED_BACKENDS = {"portkey", "openai", "local"}
SUPPORTED_ROLES = {"orchestrator", "planner", "summarizer", "repair", "commentary"}
TRANSIENT_STATUS_CODES = {429, 502, 503}
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_LOCAL_BASE_URL = "http://127.0.0.1:11434/v1"
DEFAULT_LOCAL_MODEL = "Qwen/Qwen3-8B"
DEFAULT_CONNECT_TIMEOUT = 5.0
DEFAULT_READ_TIMEOUT = 45.0
DEFAULT_MAX_RETRIES = 2
BREAKER_FAILURE_THRESHOLD = 5
BREAKER_OPEN_SECONDS = 30.0
BREAKER_WINDOW_SECONDS = 60.0

_POOL_LOCK = threading.Lock()
_CLIENT_POOL = {}
_BREAKER_LOCK = threading.Lock()
_CIRCUIT_BREAKERS = {}


class CircuitBreakerOpenError(RuntimeError):
    """Raised immediately when an upstream LLM provider circuit breaker is open."""


def reset_circuit_breakers():
    """Clear all upstream circuit breaker states (useful between test suites)."""
    with _BREAKER_LOCK:
        _CIRCUIT_BREAKERS.clear()


def _breaker_key(cfg):
    return (cfg["backend"], cfg["base_url"], cfg.get("provider") or "")


def _check_breaker(key, now=None):
    ts = time.monotonic() if now is None else now
    with _BREAKER_LOCK:
        st = _CIRCUIT_BREAKERS.get(key)
        if not st:
            return
        if st["open_until"] > ts:
            wait_s = round(st["open_until"] - ts, 1)
            raise CircuitBreakerOpenError(f"LLM circuit breaker open for {key[0]} ({wait_s}s remaining)")
        st["open_until"] = 0.0


def _record_breaker_success(key):
    with _BREAKER_LOCK:
        _CIRCUIT_BREAKERS.pop(key, None)


def _record_breaker_failure(key, err, now=None):
    status = getattr(err, "status_code", None)
    if status is None and getattr(err, "response", None) is not None:
        status = getattr(err.response, "status_code", None)
    is_upstream = _is_transient_error(err) or (isinstance(status, int) and status >= 500)
    if not is_upstream:
        return
    ts = time.monotonic() if now is None else now
    with _BREAKER_LOCK:
        st = _CIRCUIT_BREAKERS.setdefault(key, {"failures": deque(), "open_until": 0.0})
        failures = st["failures"]
        while failures and (ts - failures[0]) > BREAKER_WINDOW_SECONDS:
            failures.popleft()
        failures.append(ts)
        if len(failures) >= BREAKER_FAILURE_THRESHOLD:
            st["open_until"] = ts + BREAKER_OPEN_SECONDS


def _parse_retry_after(err):
    resp = getattr(err, "response", None)
    headers = getattr(resp, "headers", None)
    if not headers:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw is None:
        return None
    try:
        val = float(str(raw).strip())
        return val if val >= 0 else None
    except ValueError:
        return None


def close_pooled_clients():
    """Close and clear all cached HTTPX/SDK clients (useful for clean shutdown/tests)."""
    with _POOL_LOCK:
        entries = list(_CLIENT_POOL.values())
        _CLIENT_POOL.clear()
    for http_cli, _ in entries:
        try:
            http_cli.close()
        except Exception:
            pass


def _resolve_role_models(backend, primary_model, opts, environ):
    fast_model = (
        opts.get("fast_model")
        or environ.get("ICR_LLM_FAST_MODEL")
        or primary_model
    )
    return {
        "orchestrator": opts.get("orchestrator_model") or environ.get("ICR_ORCHESTRATOR_MODEL") or fast_model,
        "planner": opts.get("planner_model") or environ.get("ICR_PLANNER_MODEL") or fast_model,
        "commentary": opts.get("commentary_model") or environ.get("ICR_COMMENTARY_MODEL") or fast_model,
        "summarizer": opts.get("summarizer_model") or environ.get("ICR_SUMMARIZER_MODEL") or primary_model,
        "repair": opts.get("repair_model") or environ.get("ICR_REPAIR_MODEL") or primary_model,
    }


def resolve_provider_config(overrides=None, env=None, role=None):
    """Resolve OpenAI-compatible backend settings, tiered role models, timeouts, and retries."""
    environ = os.environ if env is None else env
    opts = overrides or {}
    if role is not None and role not in SUPPORTED_ROLES:
        raise ValueError(f"Unsupported LLM role: {role}")
    backend = (opts.get("backend") or environ.get("ICR_LLM_BACKEND") or "portkey").strip().lower()
    if backend not in SUPPORTED_BACKENDS:
        raise ValueError(f"Unsupported LLM backend: {backend}")
    connect_timeout = float(opts.get("connect_timeout") or environ.get("ICR_LLM_CONNECT_TIMEOUT") or DEFAULT_CONNECT_TIMEOUT)
    read_timeout = float(
        opts.get("read_timeout")
        or opts.get("timeout")
        or environ.get("ICR_LLM_TIMEOUT")
        or DEFAULT_READ_TIMEOUT
    )
    raw_retries = opts["max_retries"] if opts.get("max_retries") is not None else environ.get("ICR_LLM_MAX_RETRIES", DEFAULT_MAX_RETRIES)
    max_retries = max(0, int(raw_retries))

    if backend == "portkey":
        primary_model = opts.get("model") or environ.get("ICR_LLM_MODEL") or MODEL
        role_models = opts.get("role_models") or _resolve_role_models(backend, primary_model, opts, environ)
        cfg = {
            "backend": "portkey",
            "base_url": opts.get("base_url") or environ.get("ICR_LLM_BASE_URL") or BASE_URL,
            "provider": opts.get("provider") or environ.get("ICR_PORTKEY_PROVIDER") or PROVIDER,
            "model": role_models[role] if role else primary_model,
            "primary_model": primary_model,
            "role_models": dict(role_models),
            "api_key": opts.get("api_key") or environ.get("ICR_LLM_API_KEY") or environ.get("PORTKEY_API_KEY") or "",
            "connect_timeout": connect_timeout,
            "read_timeout": read_timeout,
            "timeout": read_timeout,
            "max_retries": max_retries,
            "enable_thinking": opts.get("enable_thinking"),
            "pricing": opts.get("pricing"),
        }
    elif backend == "openai":
        primary_model = opts.get("model") or environ.get("ICR_LLM_MODEL") or DEFAULT_OPENAI_MODEL
        role_models = opts.get("role_models") or _resolve_role_models(backend, primary_model, opts, environ)
        cfg = {
            "backend": "openai",
            "base_url": opts.get("base_url") or environ.get("ICR_LLM_BASE_URL") or DEFAULT_OPENAI_BASE_URL,
            "provider": None,
            "model": role_models[role] if role else primary_model,
            "primary_model": primary_model,
            "role_models": dict(role_models),
            "api_key": opts.get("api_key") or environ.get("ICR_LLM_API_KEY") or environ.get("OPENAI_API_KEY") or "",
            "connect_timeout": connect_timeout,
            "read_timeout": read_timeout,
            "timeout": read_timeout,
            "max_retries": max_retries,
            "enable_thinking": opts.get("enable_thinking"),
            "pricing": opts.get("pricing"),
        }
    else:
        raw_thinking = opts.get("enable_thinking")
        if raw_thinking is None:
            raw_thinking = environ.get("ICR_LOCAL_ENABLE_THINKING", "false").strip().lower() == "true"
        primary_model = opts.get("model") or environ.get("ICR_LLM_MODEL") or DEFAULT_LOCAL_MODEL
        role_models = opts.get("role_models") or _resolve_role_models(backend, primary_model, opts, environ)
        cfg = {
            "backend": "local",
            "base_url": opts.get("base_url") or environ.get("ICR_LLM_BASE_URL") or DEFAULT_LOCAL_BASE_URL,
            "provider": None,
            "model": role_models[role] if role else primary_model,
            "primary_model": primary_model,
            "role_models": dict(role_models),
            "api_key": opts.get("api_key") or environ.get("ICR_LLM_API_KEY") or "local-no-key-required",
            "connect_timeout": connect_timeout,
            "read_timeout": read_timeout,
            "timeout": read_timeout,
            "max_retries": max_retries,
            "enable_thinking": bool(raw_thinking),
            "pricing": opts.get("pricing") or {
                "input_usd_per_million": 0.0,
                "cache_write_usd_per_million": 0.0,
                "output_usd_per_million": 0.0,
            },
        }
    return cfg


def _get_pooled_sdk_client(cfg):
    key_hash = hashlib.sha256((cfg["api_key"] or "").encode("utf-8")).hexdigest()
    pool_key = (
        cfg["backend"],
        cfg.get("provider") or "",
        cfg["base_url"],
        key_hash,
        cfg["connect_timeout"],
        cfg["read_timeout"],
    )
    with _POOL_LOCK:
        cached = _CLIENT_POOL.get(pool_key)
        if cached is not None:
            return cached[1]
        pooled_http = httpx.Client(
            timeout=httpx.Timeout(
                connect=cfg["connect_timeout"],
                read=cfg["read_timeout"],
                write=30.0,
                pool=10.0,
            ),
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
        )
        if cfg["backend"] == "portkey":
            from portkey_ai import Portkey

            sdk_client = Portkey(
                api_key=cfg["api_key"],
                base_url=cfg["base_url"],
                provider=cfg["provider"],
                config={"retry": {"attempts": 0}},
                http_client=pooled_http,
            )
            sdk_client.openai_client.max_retries = 0
        else:
            from openai import OpenAI

            sdk_client = OpenAI(
                api_key=cfg["api_key"],
                base_url=cfg["base_url"],
                max_retries=0,
                timeout=httpx.Timeout(
                    connect=cfg["connect_timeout"],
                    read=cfg["read_timeout"],
                    write=30.0,
                    pool=10.0,
                ),
                http_client=pooled_http,
            )
        _CLIENT_POOL[pool_key] = (pooled_http, sdk_client)
        return sdk_client


def _is_transient_error(err):
    status = getattr(err, "status_code", None)
    if status is None and getattr(err, "response", None) is not None:
        status = getattr(err.response, "status_code", None)
    if status in TRANSIENT_STATUS_CODES:
        return True
    return isinstance(err, (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError))


def validate_gateway_response(raw, request, config):
    # Normalize only the verified Bedrock terminal reason, never the saved body.
    normalized = copy.deepcopy(raw)
    if len(normalized.get("choices", [])) == 1:
        if normalized["choices"][0].get("finish_reason") == "end_turn":
            normalized["choices"][0]["finish_reason"] = "stop"
    content, accounting = validate_response(normalized, request, config)
    return content, {**accounting, "finish_reason": raw["choices"][0]["finish_reason"]}


def validate_llm_response(raw, request, config, provider_config=None):
    cfg = resolve_provider_config(provider_config)
    effective_config = {
        **config,
        "backend": cfg["backend"],
        "model": request.get("model", cfg["model"]),
    }
    if cfg.get("pricing") is not None:
        effective_config["pricing"] = cfg["pricing"]
    content, accounting = validate_gateway_response(raw, request, effective_config)
    return content, {**accounting, "backend": cfg["backend"]}


def reserve_gateway_attempt(root, call_id, request, config):
    remaining = Decimal(str(config["total_authorized_usd"])) - Decimal(str(config["prior_reserved_usd"]))
    if remaining < 0:
        raise ValueError("Prior reservations exceed cap")
    return reserve_attempt(root, call_id, request, {**config, "total_authorized_usd": str(remaining)})


def call_gateway(request, call_id):
    from portkey_ai import Portkey

    if request["model"] != MODEL:
        raise ValueError("Unexpected gateway model")
    with Portkey(api_key=os.environ["PORTKEY_API_KEY"], base_url=BASE_URL,
                 provider=PROVIDER, config={"retry": {"attempts": 0}},
                 trace_id=call_id) as client:
        client.openai_client.max_retries = 0
        raw = client.openai_client.with_raw_response.chat.completions.create(**request, timeout=120)
        return json.loads(raw.text)


def call_llm(
    request,
    call_id,
    provider_config=None,
    http_client=None,
    sleep_fn=time.sleep,
    retry_backoff_base=0.5,
    deadline_monotonic=None,
    jitter_fn=None,
):
    """Dispatch chat completion over pooled clients with jittered backoff, Retry-After, deadlines, and circuit breaker."""
    cfg = resolve_provider_config(provider_config)
    payload = copy.deepcopy(request)
    if "model" not in payload:
        payload["model"] = cfg["model"]
    elif payload["model"] != cfg["model"] and payload["model"] not in set((cfg.get("role_models") or {}).values()):
        raise ValueError("Unexpected model for configured provider")

    if cfg["backend"] == "portkey" and not cfg["api_key"]:
        raise ValueError("Missing PORTKEY_API_KEY / ICR_LLM_API_KEY")
    if cfg["backend"] == "openai" and not cfg["api_key"]:
        raise ValueError("Missing OPENAI_API_KEY / ICR_LLM_API_KEY")

    if cfg["backend"] == "local":
        if payload.get("reasoning_effort") == "none":
            payload.pop("reasoning_effort", None)
        if cfg.get("enable_thinking") is False and "extra_body" not in payload:
            payload["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

    eff_deadline = deadline_monotonic
    if eff_deadline is None and isinstance(provider_config, dict):
        eff_deadline = provider_config.get("_deadline_monotonic")

    breaker_key = _breaker_key(cfg)
    _check_breaker(breaker_key)

    def _effective_timeout():
        if eff_deadline is None:
            return cfg["read_timeout"]
        remaining = eff_deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Turn deadline exceeded before LLM attempt")
        return max(min(cfg["read_timeout"], remaining), 0.05)

    if http_client is not None:
        # Caller owns injected http_client; build SDK wrapper once without auto-closing on retry.
        if cfg["backend"] == "portkey":
            from portkey_ai import Portkey

            unpooled_client = Portkey(
                api_key=cfg["api_key"],
                base_url=cfg["base_url"],
                provider=cfg["provider"],
                config={"retry": {"attempts": 0}},
                trace_id=call_id,
                http_client=http_client,
            )
            unpooled_client.openai_client.max_retries = 0
        else:
            from openai import OpenAI

            unpooled_client = OpenAI(
                api_key=cfg["api_key"],
                base_url=cfg["base_url"],
                max_retries=0,
                timeout=cfg["read_timeout"],
                http_client=http_client,
            )

        def _invoke_once():
            timeout_s = _effective_timeout()
            if cfg["backend"] == "portkey":
                raw = unpooled_client.openai_client.with_raw_response.chat.completions.create(
                    **payload, timeout=timeout_s
                )
                return json.loads(raw.text)
            raw = unpooled_client.chat.completions.with_raw_response.create(**payload, timeout=timeout_s)
            return json.loads(raw.text)
    else:
        pooled_client = _get_pooled_sdk_client(cfg)

        def _invoke_once():
            timeout_s = _effective_timeout()
            if cfg["backend"] == "portkey":
                raw = pooled_client.openai_client.with_raw_response.chat.completions.create(
                    **payload,
                    extra_headers={"x-portkey-trace-id": call_id},
                    timeout=timeout_s,
                )
                return json.loads(raw.text)
            raw = pooled_client.chat.completions.with_raw_response.create(**payload, timeout=timeout_s)
            return json.loads(raw.text)

    max_retries = int(cfg.get("max_retries", DEFAULT_MAX_RETRIES))
    sampler = jitter_fn or random.uniform
    for attempt in range(max_retries + 1):
        try:
            res = _invoke_once()
            _record_breaker_success(breaker_key)
            return res
        except TimeoutError:
            _record_breaker_failure(breaker_key, httpx.ReadTimeout("deadline"))
            raise
        except Exception as err:
            _record_breaker_failure(breaker_key, err)
            if attempt >= max_retries or not _is_transient_error(err):
                raise
            retry_after = _parse_retry_after(err)
            if retry_after is not None:
                delay = retry_after
            elif retry_backoff_base > 0:
                delay = max(0.0, float(sampler(0.0, retry_backoff_base * (2 ** attempt))))
            else:
                delay = 0.0
            if eff_deadline is not None:
                remaining = eff_deadline - time.monotonic()
                if remaining <= 0 or delay >= remaining:
                    raise TimeoutError("Turn deadline exceeded during retry backoff") from err
            if delay > 0 or retry_backoff_base > 0 or retry_after is not None:
                sleep_fn(delay)
