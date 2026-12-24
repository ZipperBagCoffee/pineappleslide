"""Stage 2: question spec, sub-questions and the language model connection."""

from .decompose import closure_gaps, decompose
from .llm import AgyCliClient, ClaudeCliClient, CodexCliClient, LlmClient, LlmError, RecordingClient, ReplayClient, client_for, tool_client
from .spec import build_prompt, build_question_spec, check_against_data

__all__ = [
    "AgyCliClient",
    "ClaudeCliClient",
    "CodexCliClient",
    "LlmClient",
    "LlmError",
    "RecordingClient",
    "ReplayClient",
    "build_prompt",
    "build_question_spec",
    "check_against_data",
    "client_for",
    "closure_gaps",
    "decompose",
    "tool_client",
]
