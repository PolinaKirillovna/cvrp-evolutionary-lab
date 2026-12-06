#!/usr/bin/env python3
"""Проверка сообщения коммита: без упоминаний ИИ-соавторства."""

from __future__ import annotations

import sys
from pathlib import Path

FORBIDDEN_FRAGMENTS: tuple[str, ...] = (
    "co-authored-by: claude",
    "generated with claude",
    "claude code",
    "anthropic",
)


def main() -> int:
    """Вернуть ненулевой код, если сообщение содержит запрещённые фрагменты."""
    message = Path(sys.argv[1]).read_text(encoding="utf-8").lower()
    found = [fragment for fragment in FORBIDDEN_FRAGMENTS if fragment in message]
    if found:
        print(f"Недопустимые фрагменты в сообщении коммита: {found}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
