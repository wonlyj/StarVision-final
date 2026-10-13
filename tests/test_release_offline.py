from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_release_launcher_uses_prebuilt_frontend_without_network_or_git() -> None:
    script = (PROJECT_ROOT / "scripts" / "launch-starvision-real.ps1").read_text(
        encoding="utf-8-sig"
    )
    lowered = script.casefold()
    assert "npm ci" not in lowered
    assert "npm.cmd" not in lowered
    assert "git -c" not in lowered
    assert "rev-parse" not in lowered
    assert "frontend\\dist\\index.html" in lowered
    assert "push-location -literalpath $projectroot" in lowered
    assert "$resolvedpython -b -c" in lowered
    assert 'start-process $appurl' in lowered
