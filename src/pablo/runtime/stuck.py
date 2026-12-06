"""Detect an agent going in circles: repeated calls, repeated errors, repeated parse failures."""

from __future__ import annotations

import json
from collections import deque
from typing import Any

SAME_CALL_LIMIT = 3
SAME_ERROR_LIMIT = 4
CIRCLE_WINDOW = 8  # this many reads in a row...
CIRCLE_DISTINCT = 4  # ...touching at most this many different things, with no change between
READ_TOOLS = frozenset({"read_file", "list_dir"})


class StuckDetector:
    def __init__(self) -> None:
        self._calls: deque[str] = deque(maxlen=SAME_CALL_LIMIT)
        self._errors: deque[str] = deque(maxlen=SAME_ERROR_LIMIT)
        self._reads: deque[str] = deque(maxlen=CIRCLE_WINDOW)

    def record(self, tool: str, args: dict[str, Any], error_code: str | None) -> None:
        key = tool + json.dumps(args, sort_keys=True, default=str)
        self._calls.append(key)
        self._errors.append(f"{tool}:{error_code}" if error_code else "")
        if tool in READ_TOOLS:
            self._reads.append(key)
        else:  # any other action (an edit, a command, a note) breaks the circle
            self._reads.clear()

    def circling(self) -> bool:
        """Reading the same few files again and again without doing anything with them."""
        full = len(self._reads) == CIRCLE_WINDOW
        return full and len(set(self._reads)) <= CIRCLE_DISTINCT

    def reset_circle(self) -> None:
        self._reads.clear()

    def reason(self) -> str | None:
        if len(self._calls) == SAME_CALL_LIMIT and len(set(self._calls)) == 1:
            return f"the same call was repeated {SAME_CALL_LIMIT} times"
        if (
            len(self._errors) == SAME_ERROR_LIMIT
            and self._errors[0]
            and len(set(self._errors)) == 1
        ):
            return f"the same error happened {SAME_ERROR_LIMIT} times in a row ({self._errors[0]})"
        return None
