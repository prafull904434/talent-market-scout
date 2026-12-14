"""CLI and sample-generator entry points, offline (fake model + fake Adzuna)."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest
from conftest import fake_deps

from talent_scout import cli

ROOT = Path(__file__).resolve().parent.parent
KEYS = {"ADZUNA_APP_ID": "test-id", "ADZUNA_APP_KEY": "test-key", "ANTHROPIC_API_KEY": "test-key"}


@pytest.fixture
def offline(monkeypatch, tmp_path):
    for name, value in KEYS.items():
        monkeypatch.setenv(name, value)
    data = tmp_path / "data"
    monkeypatch.setattr("talent_scout.cli.build_deps", lambda settings=None: fake_deps(data))
    return tmp_path


def test_cli_with_scripted_answers_writes_brief_and_transcript(offline):
    out = offline / "out"
    code = cli.run(["Engineer, Texas", "--answers", '[["Software engineer", "Austin"]]', "--out", str(out), "--quiet"])
    assert code == 0
    brief = json.loads((out / "brief.json").read_text(encoding="utf-8"))
    assert brief["request"]["role"] == "Software Engineer"
    transcript = (out / "transcript.md").read_text(encoding="utf-8")
    assert "**Which engineering discipline?**" in transcript and "→ Software engineer" in transcript
    assert "## Progress log" in transcript
    assert (out / "brief.md").read_text(encoding="utf-8").startswith("# Talent market brief: Software Engineer")


def test_cli_pause_then_resume_in_a_new_process(offline, capsys, monkeypatch):
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    assert cli.run(["Engineer, Texas", "--quiet"]) == 3  # paused, nobody to answer
    thread = re.search(r"--resume (\w+)", capsys.readouterr().out).group(1)
    out = offline / "resumed"
    code = cli.run(["--resume", thread, "--answers", '[["Software engineer", "Austin"]]', "--out", str(out), "--quiet"])
    assert code == 0
    assert json.loads((out / "brief.json").read_text(encoding="utf-8"))["request"]["location"].startswith("Austin")


def test_cli_reports_missing_keys(monkeypatch, capsys):
    for name in [*KEYS, "OPENAI_API_KEY"]:
        monkeypatch.delenv(name, raising=False)
    assert cli.run(["Data Analyst, Bangalore"]) == 2
    assert "ADZUNA_APP_ID" in capsys.readouterr().err


def test_sample_generator_answers_by_field(offline, monkeypatch):
    spec = importlib.util.spec_from_file_location("generate_samples", ROOT / "scripts" / "generate_samples.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "generate_samples", module)  # dataclasses resolve types via sys.modules
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "build_deps", lambda settings=None: fake_deps(offline / "data"))
    out = offline / "samples"
    assert module.main(["--out", str(out)]) == 0
    clear = json.loads((out / "data-analyst-bangalore" / "brief.json").read_text(encoding="utf-8"))
    assert clear["run_notes"]["questions_asked"] == []
    ambiguous = json.loads((out / "engineer-texas" / "brief.json").read_text(encoding="utf-8"))
    assert [qa["answer"] for qa in ambiguous["run_notes"]["questions_asked"]] == ["Software engineer", "Austin"]
    assert "None - the request was specific" in (out / "data-analyst-bangalore" / "transcript.md").read_text(encoding="utf-8")
    assert "| [engineer-texas](engineer-texas/brief.md)" in (out / "README.md").read_text(encoding="utf-8")
