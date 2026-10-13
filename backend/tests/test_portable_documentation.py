"""Shared backend documentation must stay independent of one workstation."""

from __future__ import annotations

import re
from pathlib import Path


MACHINE_PATH_PATTERNS = (
    re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/]"),
    re.compile(r"/(?:home|Users)/[^/\s]+/"),
    re.compile(r"\bAdministrator\b", re.IGNORECASE),
)


def test_shared_backend_files_have_no_machine_bound_path_literals():
    """Shared text uses relative paths, placeholders, or environment vars."""
    repository_root = Path(__file__).resolve().parents[2]
    text_suffixes = {
        ".json",
        ".md",
        ".ps1",
        ".py",
        ".sh",
        ".toml",
        ".txt",
        ".yaml",
        ".yml",
    }
    documents = sorted(
        path
        for path in (repository_root / "backend").rglob("*")
        if path.is_file()
        and path.suffix.lower() in text_suffixes
        and "__pycache__" not in path.parts
    )
    documents.append(repository_root / "README.md")
    tracked_governance = repository_root / "CLAUDE.md"
    if tracked_governance.exists():
        documents.append(tracked_governance)
    local_agents = repository_root / "AGENTS.md"
    if local_agents.exists():
        documents.append(local_agents)

    violations = []
    for document in documents:
        content = document.read_text(encoding="utf-8")
        for pattern in MACHINE_PATH_PATTERNS:
            for match in pattern.finditer(content):
                line = content.count("\n", 0, match.start()) + 1
                violations.append(
                    f"{document.relative_to(repository_root)}:{line}: "
                    f"{match.group(0)}"
                )

    assert violations == []
