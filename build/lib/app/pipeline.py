import logging
import json
import os
import re

import anthropic
import mlflow
from openai import OpenAI

from app.models import GenerateRequest, GenerateResponse, ResourcePlan, ReviewResult
from app.prompt_store import get_prompt, resolved_prompts

logger = logging.getLogger(__name__)
# Read at call time (not import time): notebooks often set env after `import app.pipeline`.
def _backend() -> str:
    return os.environ.get("LLM_BACKEND", "openai")


def _model() -> str:
    return os.environ.get("MODEL_NAME", "")


_CONFIG_HELP = (
    "arbiter is not configured: {missing} not set. In the workshop workbench these come from the "
    "project's env automatically; in a notebook run `from common import workshop_env; workshop_env.load_env()` "
    "first. Outside the cluster set OPENAI_API_BASE, OPENAI_API_KEY and MODEL_NAME yourself."
)


def _temperature() -> float:
    return float(os.environ.get("ARBITER_TEMPERATURE", "0.2"))

_openai_client: OpenAI | None = None
_anthropic_client: anthropic.Anthropic | None = None


_openai_client_key: tuple | None = None


def get_openai_client() -> OpenAI:
    global _openai_client, _openai_client_key
    base = os.environ.get("OPENAI_API_BASE", "")
    key = os.environ.get("OPENAI_API_KEY", "")
    missing = [n for n, v in (("OPENAI_API_BASE", base), ("MODEL_NAME", _model())) if not v]
    if missing:
        raise RuntimeError(_CONFIG_HELP.format(missing=", ".join(missing)))
    if _openai_client is None or _openai_client_key != (base, key):
        _openai_client_key = (base, key)
        _openai_client = OpenAI(
            base_url=base,
            api_key=key or "EMPTY",
            # Router reloads / gateway restarts drop pooled connections; retry instead of failing a lab
            max_retries=int(os.environ.get("ARBITER_MAX_RETRIES", "5")),
            timeout=float(os.environ.get("ARBITER_TIMEOUT_S", "300")),
        )
    return _openai_client


def get_anthropic_client() -> anthropic.Anthropic:
    global _anthropic_client
    if _anthropic_client is None:
        _anthropic_client = anthropic.Anthropic()
    return _anthropic_client


def _chat(system: str, user: str, json_mode: bool = False) -> str:
    if _backend() == "anthropic":
        client = get_anthropic_client()
        model = _model() or "claude-opus-4-6"
        response = client.messages.create(
            model=model,
            max_tokens=16000,
            system=system,
            messages=[{"role": "user", "content": user}],
            temperature=_temperature(),
        )
        for block in response.content:
            if block.type == "text":
                return block.text
        return ""
    else:
        client = get_openai_client()
        kwargs = dict(
            model=_model(),
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=_temperature(),
            # Cap output: an uncapped JSON-mode review occasionally runs away (>90s) and gets cut off upstream
            max_tokens=int(os.environ.get("ARBITER_MAX_TOKENS", "8192")),
        )
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        response = client.chat.completions.create(**kwargs)
        return response.choices[0].message.content or ""


def _chat_json(system: str, user: str) -> dict:
    """JSON-mode call with one repair retry.

    A long answer can be cut off at max_tokens (or the model adds stray text), which used to
    surface as a bare JSONDecodeError. Retry once asking for compact, complete JSON; then raise a
    clear error that says what happened.
    """
    raw = _chat(system, user, json_mode=True)
    try:
        return _extract_json(raw)
    except json.JSONDecodeError as first:
        logger.warning("Model returned invalid/truncated JSON (%d chars): %s; retrying once", len(raw), first)
        retry_user = (
            user
            + "\n\nIMPORTANT: your previous answer was not valid JSON (it was probably cut off). "
            "Answer again with ONE complete, compact JSON object only: no prose, no markdown, "
            "keep every list short."
        )
        raw2 = _chat(system, retry_user, json_mode=True)
        try:
            return _extract_json(raw2)
        except json.JSONDecodeError as second:
            raise ValueError(
                f"Model did not return valid JSON after a retry ({len(raw2)} chars, error: {second}). "
                "If the answer is long, raise ARBITER_MAX_TOKENS (default 8192)."
            ) from second


def _extract_json(text: str) -> dict:
    cleaned = re.sub(r"^```(?:json)?\s*", "", text.strip())
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned)


@mlflow.trace(name="analyze", span_type="LLM")
def analyze(
    description: str, repo_url: str | None, namespace: str
) -> ResourcePlan:
    repo_line = f"GitHub repository: {repo_url}\n" if repo_url else ""
    user_msg = get_prompt("analyze", "user").format(
        description=description, repo_line=repo_line, namespace=namespace
    )
    data = _chat_json(get_prompt("analyze", "system").format(), user_msg)
    return ResourcePlan(**data)


@mlflow.trace(name="generate", span_type="LLM")
def generate(
    resource_plan: ResourcePlan, description: str, namespace: str, replicas: int
) -> str:
    user_msg = get_prompt("generate", "user").format(
        app_name=resource_plan.app_name,
        app_type=resource_plan.app_type,
        description=description,
        namespace=namespace,
        replicas=replicas,
        resources=", ".join(resource_plan.resources),
        reasoning=resource_plan.reasoning,
    )
    return _chat(get_prompt("generate", "system").format(), user_msg)


@mlflow.trace(name="review", span_type="LLM")
def review(manifests: str, resource_plan: ResourcePlan) -> ReviewResult:
    user_msg = get_prompt("review", "user").format(
        expected_resources=", ".join(resource_plan.resources),
        manifests=manifests,
    )
    data = _chat_json(get_prompt("review", "system").format(), user_msg)
    return ReviewResult(**data)


def _tag_trace() -> None:
    """Record which prompt versions and model produced this trace."""
    try:
        resolved = resolved_prompts()
        tags = {
            "arbiter.prompt_alias": os.environ.get("ARBITER_PROMPT_ALIAS", "production"),
            "arbiter.model": _model() or _backend(),
        }
        for name, info in resolved.items():
            tags[f"arbiter.prompt.{name}"] = (
                str(info["version"]) if info["source"] == "registry" else "code"
            )
        mlflow.update_current_trace(tags=tags)
    except Exception:  # tracing must never break the request
        pass


@mlflow.trace(name="k8s_manifest_pipeline", span_type="CHAIN")
def run_pipeline(request: GenerateRequest) -> GenerateResponse:
    _tag_trace()
    resource_plan = analyze(request.description, request.repo_url, request.namespace)
    raw_manifests = generate(
        resource_plan, request.description, request.namespace, request.replicas
    )
    review_result = review(raw_manifests, resource_plan)

    trace_id = mlflow.get_active_trace_id()

    return GenerateResponse(
        app_name=resource_plan.app_name,
        resource_plan=resource_plan,
        raw_manifests=raw_manifests,
        review=review_result,
        final_manifests=review_result.final_manifests,
        trace_id=trace_id,
    )
