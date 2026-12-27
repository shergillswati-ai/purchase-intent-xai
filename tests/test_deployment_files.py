"""Guards for the deployment files: they must stay consistent with each other and the code."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _pins(path: Path) -> dict[str, str]:
    pins = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^([A-Za-z0-9_.\-]+)==([^\s#]+)", line.strip())
        if match:
            pins[match.group(1).lower()] = match.group(2)
    return pins


def test_serve_requirements_are_pinned_and_match_the_main_ones() -> None:
    main, serve = _pins(ROOT / "requirements.txt"), _pins(ROOT / "requirements-serve.txt")
    assert serve, "requirements-serve.txt has no pinned packages"
    for name, version in serve.items():
        assert name in main, f"{name} is in requirements-serve.txt but not requirements.txt"
        assert main[name] == version, f"{name}: {main[name]} (main) vs {version} (serve)"


def test_serve_image_does_not_carry_training_only_libraries() -> None:
    serve = _pins(ROOT / "requirements-serve.txt")
    for heavy in ("xgboost", "lightgbm", "catboost", "ipykernel", "pytest", "ruff"):
        assert heavy not in serve


def test_dockerfile_is_safe_and_copies_what_the_apps_read() -> None:
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert re.search(r"^USER\s+(?!root)\S+", text, re.M), "container must not run as root"
    assert "COPY . ." not in text, "copy only what is needed"
    for folder in ("src", "dashboard", "models", "dataset", "docs"):
        assert re.search(rf"^COPY {folder} ", text, re.M), f"{folder}/ is not copied"
        assert (ROOT / folder).is_dir()


def test_compose_runs_the_api_and_the_dashboard() -> None:
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    assert set(services) == {"api", "dashboard"}
    assert "8000:8000" in services["api"]["ports"]
    assert "8501:8501" in services["dashboard"]["ports"]
    assert "dashboard/app.py" in services["dashboard"]["command"]
    assert services["dashboard"]["depends_on"]["api"]["condition"] == "service_healthy"


def test_dockerignore_keeps_secrets_and_junk_out_of_the_image() -> None:
    lines = (ROOT / ".dockerignore").read_text(encoding="utf-8").split()
    for must in (".git", ".venv", "*.zip", "mlruns"):
        assert must in lines


def test_ci_workflow_lints_tests_and_checks_all_models() -> None:
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    triggers = workflow.get("on", workflow.get(True))  # YAML reads a bare `on` as True
    assert "push" in triggers and "pull_request" in triggers
    assert workflow["permissions"] == {"contents": "read"}
    steps = " ".join(str(step.get("run", "")) for step in workflow["jobs"]["test"]["steps"])
    for command in ("ruff check", "pytest", "src.models.train", "len(models) == 6"):
        assert command in steps
    assert workflow["jobs"]["docker"]["needs"] == "test"
