"""Проверка неизменности пакета курса по контрольным суммам.

Контрольные суммы вычислены при переносе файлов из исходного архива
лабораторной; сам архив для проверки не нужен.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
VENDOR_ROOT = REPO_ROOT / "vendor" / "cvrp-course"
CHECKSUMS_PATH = Path(__file__).resolve().parent / "data" / "course_checksums.json"


def test_course_files_match_archive_checksums() -> None:
    """Каждый файл курса в vendor совпадает с файлом из исходного архива."""
    checksums: dict[str, str] = json.loads(CHECKSUMS_PATH.read_text())
    assert len(checksums) == 112
    mismatched: list[str] = []
    for relative, expected in checksums.items():
        path = VENDOR_ROOT / relative
        assert path.is_file(), f"Файл курса отсутствует: {relative}"
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            mismatched.append(relative)
    assert not mismatched, f"Файлы курса изменены: {mismatched}"


def test_dataset_contains_all_hundred_instances() -> None:
    """В vendor лежат все 100 XML-экземпляров набора X."""
    xml_files = sorted((VENDOR_ROOT / "CVRP" / "dataset").glob("*.xml"))
    assert len(xml_files) == 100
