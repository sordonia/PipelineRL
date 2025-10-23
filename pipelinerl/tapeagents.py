from __future__ import annotations

import copy
import datetime
import logging
import os
from typing import Any, Generator
from uuid import uuid4

import requests
from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, PreTrainedTokenizerBase

logger = logging.getLogger(__name__)


def _ensure_python_dict(value: Any) -> Any:
    """Convert OmegaConf containers to plain Python objects."""
    if isinstance(value, DictConfig):
        return OmegaConf.to_container(value, resolve=True)
    return value


class Prompt(BaseModel):
    """Simplified prompt container compatible with the original TapeAgents data model."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    tools: list[dict] | None = None
    messages: list[dict] = Field(default_factory=list)
    token_ids: list[int] = Field(default_factory=list)
    response_format: dict | type[BaseModel] | None = None

    @staticmethod
    def from_user_message(content: str) -> "Prompt":
        return Prompt(messages=[{"role": "user", "content": content}])

    def __bool__(self) -> bool:
        return bool(self.messages)


class LLMOutput(BaseModel):
    """Minimal LLM output message."""

    role: str = "assistant"
    content: str | None = None
    tool_calls: list[Any] | None = None


class TokenLogprob(BaseModel):
    """Token level log-probability emitted by the model."""

    token_id: int
    logprob: float
    generated: int | None = None


class LLMCall(BaseModel):
    """Metadata describing a single LLM invocation."""

    timestamp: str = Field(default_factory=lambda: datetime.datetime.now().isoformat())
    prompt: Prompt
    output: LLMOutput
    prompt_length_tokens: int = -1
    output_length_tokens: int = -1
    cached: bool = False
    llm_info: dict[str, Any] = Field(default_factory=dict)
    cost: float = 0.0
    logprobs: list[TokenLogprob] = Field(default_factory=list)


class LLMEvent(BaseModel):
    """Event produced while streaming model responses."""

    chunk: str | None = None
    output: LLMOutput | None = None
    llm_call: LLMCall | None = None


class LLMStream:
    """Iterator wrapper around generator of ``LLMEvent``."""

    def __init__(self, generator: Generator[LLMEvent, None, None] | None, prompt: Prompt):
        self._generator = generator
        self.prompt = prompt
        self._cached_call: LLMCall | None = None

    def __bool__(self) -> bool:
        return self._generator is not None

    def __iter__(self) -> "LLMStream":
        if self._generator is None:
            raise ValueError("Cannot iterate over an empty LLM stream")
        return self

    def __next__(self) -> LLMEvent:
        if self._generator is None:
            raise StopIteration
        event = next(self._generator)
        if event.llm_call is not None:
            self._cached_call = event.llm_call
        return event

    def get_output(self) -> LLMOutput:
        for event in self:
            if event.output is not None:
                return event.output
        raise ValueError("LLM stream did not yield a final output event")

    def get_text(self) -> str:
        output = self.get_output()
        if output.role != "assistant" or output.content is None:
            raise ValueError("LLM stream did not yield an assistant message")
        return output.content

    def get_llm_call(self) -> LLMCall:
        if self._cached_call is not None:
            return self._cached_call
        for event in self:
            if event.llm_call is not None:
                self._cached_call = event.llm_call
                return self._cached_call
        raise ValueError("LLM stream did not yield call metadata")


class TrainableLLM(BaseModel):
    """Local re-implementation of ``tapeagents.llms.trainable.TrainableLLM`` used by PipelineRL."""

    base_url: str
    model_name: str
    tokenizer_name: str | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)
    context_size: int = 32000
    use_cache: bool = False
    stream: bool = False
    collect_logprobs: bool = False
    observe_llm_calls: bool = True
    max_parallel_requests: int = 32
    api_token: str = Field(default="", exclude=True)

    tokenizer: PreTrainedTokenizerBase | None = Field(default=None, repr=False)
    _token_count: int = Field(default=0, exclude=True)

    def model_post_init(self, __context: Any) -> None:
        if isinstance(self.parameters, DictConfig):
            self.parameters = OmegaConf.to_container(self.parameters, resolve=True)  # type: ignore[assignment]
        self.api_token = os.getenv("TAPEAGENTS_LLM_TOKEN", "") or os.getenv("OPENAI_API_KEY", "") or self.api_token

    #
    # Tokenization helpers
    #
    def load_tokenizer(self) -> None:
        if self.tokenizer is not None:
            return
        name = self.tokenizer_name or self.model_name
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(name)
        except Exception as exc:  # pragma: no cover - best effort coverage
            raise RuntimeError(f"Failed to load tokenizer for {name}") from exc

    def count_tokens(self, messages: list[dict] | str) -> int:
        if isinstance(messages, str):
            text = messages
            if self.tokenizer is None:
                self.load_tokenizer()
            assert self.tokenizer is not None
            return len(self.tokenizer.encode(text, add_special_tokens=True))
        self.load_tokenizer()
        assert self.tokenizer is not None
        encoded = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
        return len(encoded)

    #
    # Logging helpers
    #
    def log_output(
        self,
        prompt: Prompt,
        message: LLMOutput,
        *,
        cached: bool = False,
        count_tokens: bool = True,
        prompt_length_tokens: int = -1,
        output_length_tokens: int = -1,
    ) -> LLMCall:
        if count_tokens:
            prompt_length_tokens = self.count_tokens(prompt.messages)
            if message.content:
                output_length_tokens = (
                    self.count_tokens(prompt.messages + [{"role": "assistant", "content": message.content}])
                    - prompt_length_tokens
                )
            else:
                output_length_tokens = 0
        llm_info = {
            "model_name": self.model_name,
            "parameters": {k: _ensure_python_dict(v) for k, v in self.parameters.items()},
            "context_size": self.context_size,
        }
        llm_call = LLMCall(
            prompt=prompt,
            output=message,
            cached=cached,
            prompt_length_tokens=prompt_length_tokens,
            output_length_tokens=output_length_tokens,
            llm_info=llm_info,
        )
        return llm_call

    #
    # Utilities mirroring upstream API
    #
    def get_base_url(self) -> str:
        return self.base_url.rstrip("/")

    def _auth_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_token:
            headers["Authorization"] = f"Bearer {self.api_token}"
        return headers

    def get_batch_logprobs_token_ids(
        self,
        prompt_token_ids: list[list[int]],
        completion_token_ids: list[list[int]],
    ) -> list[dict[str, Any]]:
        url = f"{self.get_base_url()}/v1/completions"
        payload = {
            "model": self.model_name,
            "prompt": [pids + cids for pids, cids in zip(prompt_token_ids, completion_token_ids)],
            "temperature": 0.0,
            "max_tokens": 0,
            "logprobs": 0,
            "echo": True,
            "include_stop_str_in_output": True,
            "skip_special_tokens": False,
            "n": 1,
            "stream": False,
        }
        response = requests.post(url, json=payload, headers=self._auth_headers(), verify=False)
        response.raise_for_status()
        body = response.json()
        results: list[dict[str, Any]] = []
        for idx, (_, completion_ids) in enumerate(zip(prompt_token_ids, completion_token_ids)):
            logprobs: list[dict[str, Any]] = []
            prompt_logprobs = body["choices"][idx]["prompt_logprobs"][-len(completion_ids) :]
            for lp in prompt_logprobs:
                if lp:
                    for token_id, entry in lp.items():
                        entry = dict(entry)
                        entry.update({"generated": 0, "token_id": int(token_id)})
                        logprobs.append(entry)
            results.append({"content": logprobs})
        return results

    #
    # Copy helpers
    #
    def model_copy(self) -> "TrainableLLM":
        return copy.deepcopy(self)


class NotPortedError(NotImplementedError):
    """Raised when functionality from the upstream TapeAgents library is not yet ported."""


def _not_ported(feature: str) -> None:
    raise NotPortedError(f"{feature} is not available in the local tapeagents shim.")


class LiteLLM(TrainableLLM):
    def model_post_init(self, __context: Any) -> None:
        super().model_post_init(__context)
        _not_ported("LiteLLM")


class Tape(BaseModel):
    metadata: dict[str, Any] = Field(default_factory=dict)
    context: Any | None = None
    steps: list[Any] = Field(default_factory=list)


class Observation(BaseModel):
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentStep(Observation):
    pass


class StopStep(AgentStep):
    pass


class FinalStep(StopStep):
    reason: str = ""


class LLMOutputParsingFailureAction(AgentStep):
    error: str | None = None
    llm_output: str | None = None


class DialogTape(Tape):
    pass


class UserStep(Observation):
    content: str | None = None
    kind: str = "user"


DEFAULT = "default"


class Node(BaseModel):
    name: str = ""

    def make_prompt(self, agent: Any, tape: Tape) -> Prompt:
        _not_ported("Node.make_prompt")

    def generate_steps(self, agent: Any, tape: Tape, llm_stream: LLMStream):
        _not_ported("Node.generate_steps")


class Agent(BaseModel):
    name: str = ""
    llms: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def create(cls, *args, **kwargs) -> "Agent":
        _not_ported("Agent.create")

    def reuse(self, *args, **kwargs):
        _not_ported("Agent.reuse")

    def make_training_text(self, *args, **kwargs):
        _not_ported("Agent.make_training_text")

    async def arun(self, *args, **kwargs):
        _not_ported("Agent.arun")


class Environment(BaseModel):
    def __call__(self, *args, **kwargs):
        _not_ported("Environment")


class EnvironmentServer(BaseModel):
    def launch(self, *args, **kwargs):
        _not_ported("EnvironmentServer.launch")


class AsyncRemoteEnvironment(BaseModel):
    async def acontext(self, *args, **kwargs):
        _not_ported("AsyncRemoteEnvironment.acontext")

    async def start_task(self, *args, **kwargs):
        _not_ported("AsyncRemoteEnvironment.start_task")

    async def a_actions(self, *args, **kwargs):
        _not_ported("AsyncRemoteEnvironment.a_actions")

    async def a_tools_description(self, *args, **kwargs):
        _not_ported("AsyncRemoteEnvironment.a_tools_description")


class PageObservation(Observation):
    error: Any | None = None


class CameraReadyRenderer:
    def __init__(self, *args, **kwargs):
        _not_ported("CameraReadyRenderer")


class TapeBrowser:
    def __init__(self, *args, **kwargs):
        _not_ported("TapeBrowser")

    def launch(self, *args, **kwargs):
        _not_ported("TapeBrowser.launch")


class MCPEnvironment(BaseModel):
    def __init__(self, *args, **kwargs):
        _not_ported("MCPEnvironment")


class StandardNode(Node):
    pass


class ReasoningThought(AgentStep):
    content: str | None = None


def get_agent_and_env_from_config(*args, **kwargs):
    _not_ported("get_agent_and_env_from_config")


def main_loop(*args, **kwargs):
    _not_ported("main_loop")


async def async_execute_agent(*args, **kwargs):
    _not_ported("async_execute_agent")


def save_json_tape(*args, **kwargs):
    _not_ported("save_json_tape")


def dummy_eval_callback(*args, **kwargs):
    _not_ported("dummy_eval_callback")


__all__ = [
    "LLMCall",
    "LLMEvent",
    "LLMOutput",
    "LLMStream",
    "Agent",
    "AgentStep",
    "AsyncRemoteEnvironment",
    "CameraReadyRenderer",
    "DEFAULT",
    "DialogTape",
    "Environment",
    "EnvironmentServer",
    "FinalStep",
    "LLMOutputParsingFailureAction",
    "LiteLLM",
    "MCPEnvironment",
    "Prompt",
    "ReasoningThought",
    "StandardNode",
    "StopStep",
    "Tape",
    "TapeBrowser",
    "TokenLogprob",
    "TrainableLLM",
    "UserStep",
    "async_execute_agent",
    "dummy_eval_callback",
    "get_agent_and_env_from_config",
    "main_loop",
    "save_json_tape",
]
