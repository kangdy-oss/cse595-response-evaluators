"""AmSC Model Access Gateway; environment-only PATs and no provider fallback."""
from __future__ import annotations

import re

from evolve_harness.llm.chat import ChatCompletionLLM, environment_key, output_budget
from evolve_harness.storage.records import register_secret_environment

API_BASE = "https://mag.genesis.americansciencecloud.org/v1"


def credential_environment(settings):
    if not isinstance(settings, dict) or set(settings) - {"api_key_env"}:
        raise ValueError("mag accepts only an api_key_env environment-variable name")
    name = settings.get("api_key_env", "AMSC_TOKEN")
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ValueError("MAG api_key_env must be an environment-variable name")
    # Register the name, not its value. Preview still never resolves credentials.
    register_secret_environment(name)
    return name


class MAGLLM(ChatCompletionLLM):
    def __init__(self, model_cfg, *, usage_directory=None, session_id,
                 api_key_env="AMSC_TOKEN", omitted_parameters=()):
        self.api_key_env = credential_environment({"api_key_env": api_key_env})
        self.omitted_parameters = omitted_parameters
        super().__init__(model_cfg, api_base=API_BASE, provider_name="MAG",
                         get_api_key=lambda: environment_key(self.api_key_env),
                         usage_directory=usage_directory, session_id=session_id)

    async def prepare_request(self, params):
        for key in self.omitted_parameters:
            params.pop(key, None)
        requested = params.get("max_tokens", params.get("max_completion_tokens", self.max_tokens))
        effective = output_budget(requested, self.max_tokens)
        # Keep upstream's native token parameter choice; MAG is OpenAI-compatible,
        # but model-specific support is not guaranteed by successful model discovery.
        token_parameter = "max_completion_tokens" if "max_completion_tokens" in params else "max_tokens"
        params.pop("max_tokens", None)
        params.pop("max_completion_tokens", None)
        if effective is not None:
            params[token_parameter] = effective
        # No OpenRouter routing/session fields or unsupported retention assertions.
        return {key: value for key, value in params.items() if value is not None}, None, {
            "output_token_limit": effective,
        }
