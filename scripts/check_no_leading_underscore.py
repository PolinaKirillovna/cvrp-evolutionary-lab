#!/usr/bin/env python3
"""AST-проверка: имена в собственном коде не начинаются с подчёркивания.

Разрешены только dunder-имена Python (``__init__`` и т. п.) и вынужденное
переопределение метода ``_optimize`` из базового класса ``Optimizer`` пакета
курса: его имя задано заготовкой и изменить его нельзя. Пакет курса в
``vendor/`` не проверяется, потому что используется без изменений.
"""

from __future__ import annotations

import ast
import sys
from collections.abc import Iterator
from pathlib import Path

ALLOWED_NAMES: frozenset[str] = frozenset({"_optimize"})
MINIMUM_DUNDER_LENGTH = 5  # короче «__x__» dunder-имя быть не может


def is_dunder(name: str) -> bool:
    """Имя является dunder-именем Python."""
    return name.startswith("__") and name.endswith("__") and len(name) >= MINIMUM_DUNDER_LENGTH


def violates(name: str) -> bool:
    """Имя начинается с подчёркивания и не входит в исключения."""
    return name.startswith("_") and not is_dunder(name) and name not in ALLOWED_NAMES


def names_defined_by(node: ast.AST) -> Iterator[tuple[str, int]]:
    """Перечислить определяемые узлом имена с номерами строк."""
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        yield node.name, node.lineno
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
        arguments = node.args
        for argument in (
            *arguments.posonlyargs,
            *arguments.args,
            *arguments.kwonlyargs,
            *filter(None, (arguments.vararg, arguments.kwarg)),
        ):
            yield argument.arg, argument.lineno
    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
        yield node.id, node.lineno
    if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
        yield node.attr, node.lineno
    if isinstance(node, ast.alias) and node.asname is not None:
        yield node.asname, getattr(node, "lineno", 0)


def check_file(path: Path) -> list[str]:
    """Вернуть сообщения о нарушениях в одном файле."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    messages: list[str] = []
    for node in ast.walk(tree):
        for name, lineno in names_defined_by(node):
            if violates(name):
                messages.append(f"{path}:{lineno}: имя «{name}» начинается с подчёркивания")
    return messages


def main(argv: list[str]) -> int:
    """Проверить файлы из аргументов или каталоги src, tests и scripts."""
    if len(argv) > 1:
        files = [Path(argument) for argument in argv[1:] if argument.endswith(".py")]
    else:
        root = Path(__file__).resolve().parent.parent
        files = [
            *sorted((root / "src").rglob("*.py")),
            *sorted((root / "tests").rglob("*.py")),
            *sorted((root / "scripts").rglob("*.py")),
        ]
    messages: list[str] = []
    for file in files:
        if "vendor" in file.parts:
            continue
        messages.extend(check_file(file))
    for message in messages:
        print(message)
    return 1 if messages else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
