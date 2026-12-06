"""Shared error codes and exceptions. Names are fixed by AGENTS.md section 17.6."""

from __future__ import annotations

from enum import StrEnum


class ErrorCode(StrEnum):
    PARSE_ERROR = "PARSE_ERROR"
    UNKNOWN_TOOL = "UNKNOWN_TOOL"
    BAD_ARGS = "BAD_ARGS"
    PERMISSION_DENIED = "PERMISSION_DENIED"
    PATH_OUTSIDE_WORKSPACE = "PATH_OUTSIDE_WORKSPACE"
    NOT_FOUND = "NOT_FOUND"
    EDIT_AMBIGUOUS = "EDIT_AMBIGUOUS"
    TIMEOUT = "TIMEOUT"
    TOOL_FAILED = "TOOL_FAILED"
    CONTEXT_OVERFLOW = "CONTEXT_OVERFLOW"
    STUCK = "STUCK"
    BUDGET_EXCEEDED = "BUDGET_EXCEEDED"
    VERIFY_FAILED = "VERIFY_FAILED"


class ModelError(Exception):
    """Raised when a model endpoint cannot give a usable answer."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable
