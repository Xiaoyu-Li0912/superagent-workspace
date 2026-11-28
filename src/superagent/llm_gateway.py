import hashlib
import http.client
import json
import math
import os
import ssl
import threading
import time
import urllib.error
import urllib.request
import uuid

from .audit import write_json
from .budget import BudgetStop
from .contracts import CANDIDATE_CONTRACT


class TransientLLMError(RuntimeError):
    """A bounded network recovery attempt failed without proving the call was free."""


class Gateway:
    def __init__(self, policy, ledger, audit, max_output_tokens=8192, request_timeout_seconds=240,
                 network_retry_attempts=0, network_retry_backoff_seconds=0,
                 network_cooldown_seconds=0, content_retry_attempts=0, unknown_estimate_rmb=None):
        self.policy, self.ledger, self.audit = policy, ledger, audit
        self.max_output_tokens = max_output_tokens
        if type(self.max_output_tokens) is not int or self.max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be a positive integer")
        if (type(request_timeout_seconds) not in (int, float) or not math.isfinite(request_timeout_seconds)
                or request_timeout_seconds <= 0):
            raise ValueError("request_timeout_seconds must be positive and finite")
        self.request_timeout_seconds = request_timeout_seconds
        if type(network_retry_attempts) is not int or network_retry_attempts < 0:
            raise ValueError("network_retry_attempts must be a non-negative integer")
        if (type(network_retry_backoff_seconds) not in (int, float)
                or not math.isfinite(network_retry_backoff_seconds)
                or network_retry_backoff_seconds < 0):
            raise ValueError("network_retry_backoff_seconds must be non-negative and finite")
        self.network_retry_attempts = network_retry_attempts
        self.network_retry_backoff_seconds = network_retry_backoff_seconds
        if (type(network_cooldown_seconds) not in (int, float) or not math.isfinite(network_cooldown_seconds)
                or network_cooldown_seconds < 0):
            raise ValueError("network_cooldown_seconds must be non-negative and finite")
        self.network_cooldown_seconds = network_cooldown_seconds
        if type(content_retry_attempts) is not int or content_retry_attempts < 0:
            raise ValueError("content_retry_attempts must be a non-negative integer")
        self.content_retry_attempts = content_retry_attempts
        if unknown_estimate_rmb is not None and (type(unknown_estimate_rmb) not in (int, float)
                or not math.isfinite(unknown_estimate_rmb) or unknown_estimate_rmb < 0):
            raise ValueError("unknown_estimate_rmb must be a non-negative number or None")
        self.unknown_estimate_rmb = unknown_estimate_rmb
        # Memory for wasted re-dispatches: identical prompts that already failed are
        # retried with variation instead of byte-identically, and identical successful
        # payloads are served from a local cache instead of being billed twice.
        self._memo_lock = threading.Lock()
        self._fail_counts = {}     # base payload hash -> content-failure count
        self._response_cache = {}  # exact payload hash -> validated return value
        self.stopped = threading.Event()
        self.stop_reason = None
        self.deadline = None
        self._condition = threading.Condition()
        self._cooldown_until = None
        self._probe_active = False
        self._failure_epoch = 0
        if not policy.get("verified"):
            raise ValueError("Model identity and historical price policy not verified; paid calls disabled")
        if policy["release_date"] > policy["cutoff_date"] or not policy["official_family"].startswith(("DeepSeek", "Qwen")):
            raise ValueError("Model outside course policy")
        self.key = os.environ.get("SUPERAGENT_API_KEY", "")
        if not self.key:
            raise ValueError("Export SUPERAGENT_API_KEY in trusted supervisor")
        self.url = os.environ.get("SUPERAGENT_BASE_URL", "https://aigc-api.hkust-gz.edu.cn/api/v2").rstrip("/") + "/chat/completions"

    def _halt(self, reason, message):
        with self._condition:
            if self.stop_reason is None:
                self.stop_reason = reason
                self.audit.event("dispatch_stopped", reason=reason)
            self.stopped.set()
            self._condition.notify_all()
        raise BudgetStop(message, self.stop_reason)

    def _check_running(self):
        if self.stopped.is_set():
            raise BudgetStop("Search stopped; no further dispatch", self.stop_reason or "budget_or_uncertain_usage")
        if self.deadline is not None and time.monotonic() >= self.deadline:
            self._halt("time_limit", "Search deadline reached")

    def _check_budget(self, output_limit):
        self._check_running()
        try:
            self.ledger.check_dispatch(self.policy["context_tokens_upper_bound"], output_limit)
        except BudgetStop as error:
            self._halt(error.reason, str(error))

    def _admit(self):
        # After a transport failure, only one new request probes the service.
        # Older in-flight successes cannot close a newer circuit opening.
        with self._condition:
            while True:
                self._check_running()
                if self._cooldown_until is None:
                    return False, self._failure_epoch
                remaining = self._cooldown_until - time.monotonic()
                if remaining <= 0 and not self._probe_active:
                    self._probe_active = True
                    self.audit.event("network_probe", failure_epoch=self._failure_epoch)
                    return True, self._failure_epoch
                self._condition.wait(timeout=min(1, remaining) if remaining > 0 else 1)

    def _healthy(self, probe, epoch):
        with self._condition:
            if probe:
                self._probe_active = False
                if epoch == self._failure_epoch:
                    self._cooldown_until = None
                    self.audit.event("network_recovered", failure_epoch=epoch)
            self._condition.notify_all()

    def _unhealthy(self, probe):
        with self._condition:
            self._failure_epoch += 1
            self._cooldown_until = time.monotonic() + self.network_cooldown_seconds
            if probe:
                self._probe_active = False
            self.audit.event("network_cooldown", seconds=self.network_cooldown_seconds,
                             failure_epoch=self._failure_epoch)
            self._condition.notify_all()

    def _backoff(self, attempt):
        until = time.monotonic() + self.network_retry_backoff_seconds * (2 ** attempt)
        while True:
            self._check_running()
            remaining = until - time.monotonic()
            if remaining <= 0:
                return
            self.stopped.wait(timeout=min(1, remaining))

    def call(self, messages, function=None, temperature=None, max_tokens=None, json_schema=None, stop_tokens=None,
             provider_options=None):
        self._check_running()
        messages = [{"role": "system", "content": CANDIDATE_CONTRACT}] + messages
        schema = function.json_schema if function else json_schema
        if schema:
            messages.append({"role": "user", "content": "Return only a JSON object satisfying this schema:\n" + json.dumps(schema)})
        if max_tokens is not None and (type(max_tokens) is not int or max_tokens <= 0):
            raise ValueError("max_tokens must be a positive integer")
        output_limit = min(max_tokens or self.max_output_tokens, self.max_output_tokens)
        if {"model", "messages", "max_tokens", "stream"}.intersection(provider_options or {}):
            raise ValueError("Provider options cannot override audited request fields")
        base_temperature = 1 if temperature is None else temperature
        base_messages = messages

        def build_payload(variation):
            if variation > 0:
                varied = base_messages + [{"role": "user", "content": (
                    "Your previous response to this exact request was empty or did not satisfy the required "
                    "format. Respond again with the complete, valid content in the required format. "
                    "Never return empty text and never use null for required fields.")}]
                temp = min(1.4, base_temperature + 0.15 * variation)
            else:
                varied, temp = base_messages, base_temperature
            payload = {"model": self.policy["model"], "messages": varied, "max_tokens": output_limit,
                       "temperature": temp, "stream": False}
            if stop_tokens:
                payload["stop"] = stop_tokens
            payload.update(provider_options or {})
            key = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            return payload, key

        base_payload, base_key = build_payload(0)
        with self._memo_lock:
            variation = min(self._fail_counts.get(base_key, 0), self.content_retry_attempts)
        logical_id = uuid.uuid4().hex
        previous_call = None
        transport_retries = 0
        last_content_error = None
        while True:
            payload, request_key = build_payload(variation)
            self._check_running()
            with self._memo_lock:
                cached = self._response_cache.get(request_key)
            if cached is not None:
                # Byte-identical payload already answered in this run: serve locally
                # instead of paying for a provably duplicate dispatch.
                self.audit.event("llm_dedup_hit", logical_id=logical_id, payload_key=request_key[:16],
                                 variation=variation)
                return cached
            self._check_budget(output_limit)
            probe, epoch = self._admit()
            request = urllib.request.Request(self.url, data=json.dumps(payload).encode(),
                                             headers={"Authorization": "Bearer " + self.key, "Content-Type": "application/json"})
            try:
                self._check_running()
                call_id = self.ledger.reserve(self.policy["context_tokens_upper_bound"], output_limit)
            except BudgetStop as error:
                self._halt(error.reason, str(error))
            try:
                self.audit.event("llm_reserved", call_id=call_id, model=payload["model"],
                                 logical_id=logical_id, attempt=transport_retries + variation + 1,
                                 retry_of=previous_call, variation=variation)
                write_json(self.audit.root / "calls" / f"{call_id}.request.json", payload)
            except OSError:
                self.ledger.unknown(call_id, self.unknown_estimate_rmb)
                self._halt("audit_error", "Cannot persist request audit; dispatch refused")
            try:
                with urllib.request.urlopen(request, timeout=self.request_timeout_seconds) as response:
                    result = json.load(response)
            except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException,
                    json.JSONDecodeError, UnicodeDecodeError) as error:
                self.ledger.unknown(call_id, self.unknown_estimate_rmb)
                status = error.code if isinstance(error, urllib.error.HTTPError) else None
                certificate_error = (isinstance(error, ssl.SSLCertVerificationError)
                                     or isinstance(getattr(error, "reason", None), ssl.SSLCertVerificationError))
                retryable = not certificate_error and (status is None or status in (408, 425, 429) or 500 <= status < 600)
                if isinstance(error, urllib.error.HTTPError):
                    error.close()
                self.audit.event("llm_uncertain", call_id=call_id, error_type=type(error).__name__,
                                 http_status=status, retryable=retryable, logical_id=logical_id,
                                 attempt=transport_retries + variation + 1)
                if not retryable:
                    self._halt("provider_error", "Non-retryable provider or certificate error; reservation retained")
                if self.ledger.max_unknown_calls == 0:
                    self._halt("uncertain_usage", "Strict mode: request failed; reservation retained")
                self._unhealthy(probe)
                self._check_budget(output_limit)
                if transport_retries >= self.network_retry_attempts:
                    raise TransientLLMError("Request failed; reservation retained after bounded recovery") from None
                previous_call = call_id
                transport_retries += 1
                self.audit.event("llm_retry_scheduled", logical_id=logical_id, retry_of=call_id,
                                 next_attempt=transport_retries + variation + 1,
                                 backoff_seconds=self.network_retry_backoff_seconds * (2 ** (transport_retries - 1)))
                self._backoff(transport_retries - 1)
                continue
            try:
                write_json(self.audit.root / "calls" / f"{call_id}.response.json", result)
            except OSError:
                self.ledger.unknown(call_id, self.unknown_estimate_rmb)
                self._halt("audit_error", "Cannot persist provider response; reservation retained")
            usage = result.get("usage") if isinstance(result, dict) else None
            if (not isinstance(usage, dict) or type(usage.get("prompt_tokens")) is not int
                    or type(usage.get("completion_tokens")) is not int
                    or type(usage.get("total_tokens")) is not int
                    or min(usage["prompt_tokens"], usage["completion_tokens"]) < 0
                    or usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"]):
                self.ledger.unknown(call_id, self.unknown_estimate_rmb)
                self._halt("invalid_usage", "Missing/inconsistent usage; reservation retained")
            try:
                self.ledger.settle(call_id, usage["prompt_tokens"], usage["completion_tokens"], usage)
            except BudgetStop as error:
                self._halt(error.reason, str(error))
            returned_model = result.get("model", "")
            if not isinstance(returned_model, str) or not any(
                    name.lower() in returned_model.lower()
                    for name in self.policy.get("allowed_response_models", [self.policy["official_family"]])):
                self._halt("model_policy_error", "Provider response model outside documented alias mapping")
            self.audit.event("llm_settled", call_id=call_id, usage=usage, response_model=returned_model)
            self._healthy(probe, epoch)
            choice = result["choices"][0]
            if choice.get("finish_reason") == "length":
                raise RuntimeError("Model output truncated; charged and recorded")
            content = choice["message"].get("content") or ""
            parsed = None
            failure = None
            if not content:
                failure = "empty_content"
            elif schema:
                try:
                    text = content
                    if text.lstrip().startswith("```"):
                        text = text.strip().split("\n", 1)[1].rsplit("```", 1)[0]
                    parsed = json.loads(text)
                    import jsonschema
                    jsonschema.validate(parsed, schema)
                except Exception as error:
                    last_content_error = error
                    failure = f"invalid_content: {type(error).__name__}"
            if failure is None:
                value = parsed if function else (json.dumps(parsed) if schema else content)
                with self._memo_lock:
                    self._response_cache[request_key] = value
                    if len(self._response_cache) > 256:
                        self._response_cache.pop(next(iter(self._response_cache)))
                return value
            self.audit.event("llm_content_rejected", call_id=call_id, reason=failure, variation=variation)
            if variation >= self.content_retry_attempts:
                if failure == "empty_content":
                    raise RuntimeError("Empty model output; charged and recorded")
                raise last_content_error
            variation += 1
            with self._memo_lock:
                self._fail_counts[base_key] = variation
            previous_call = call_id
            self.audit.event("llm_content_retry_scheduled", logical_id=logical_id, retry_of=call_id,
                             variation=variation)
            continue

    def generate(self, prompt, cfg=None, **kwargs):
        return self.call(normalize_prompt(prompt), temperature=kwargs.get("temperature"),
                         max_tokens=kwargs.get("max_tokens"), json_schema=kwargs.get("json_schema"),
                         stop_tokens=kwargs.get("stop_tokens"), provider_options=kwargs.get("provider_options"))

    def query(self, system_message=None, user_message=None, func_spec=None, cfg=None, **kwargs):
        messages = []
        if system_message:
            messages.append({"role": "system", "content": stringify(system_message)})
        if user_message:
            messages.append({"role": "user", "content": stringify(user_message)})
        return self.call(messages, func_spec, temperature=kwargs.get("temperature"), max_tokens=kwargs.get("max_tokens"),
                         provider_options=kwargs.get("provider_options"))


def stringify(value):
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def normalize_prompt(prompt):
    if isinstance(prompt, list) and all(isinstance(v, dict) and "role" in v for v in prompt):
        return prompt
    if isinstance(prompt, dict) and "messages" in prompt:
        return prompt["messages"]
    if isinstance(prompt, dict) and any(k in prompt for k in ("system", "user", "assistant")):
        return [{"role": role, "content": stringify(prompt[role])} for role in ("system", "user", "assistant") if prompt.get(role)]
    return [{"role": "user", "content": stringify(prompt)}]
