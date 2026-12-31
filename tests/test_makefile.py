"""Makefile: 문서에 적힌 대상이 있는지, 빠진 패키지를 알려 주고 멈추는지."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
MAKEFILE = (ROOT / "Makefile").read_text()
TARGETS = set(re.findall(r"^([a-z][a-z0-9-]*):", MAKEFILE, re.M))
# `make a b`, `make a·b VAR=…`, 줄 첫머리(또는 주석)의 make a
MENTION = re.compile(r"(?:^|[`#(]|-- )\s*make ((?:[a-z][a-z0-9-]*[ ·]?)+)", re.M)
SOURCES = ["*.md", "docs/*.md", "reports/*.md", "scripts/*", "configs/**/*.yaml", "src/**/*.py"]


def run_make(*args, **extra):
    # make test 로 돌리면 바깥 make 의 변수(PY=…)가 MAKEFLAGS 로 넘어온다
    env = {k: v for k, v in os.environ.items() if not k.startswith("MAKE")} | extra
    return subprocess.run(["make", *args], cwd=ROOT, env=env, capture_output=True, text=True)


def test_mentioned_targets_exist():
    mentioned = {
        (target, str(path.relative_to(ROOT)))
        for pattern in SOURCES
        for path in [ROOT / "Makefile", *ROOT.glob(pattern)]
        for words in MENTION.findall(path.read_text())
        for target in re.split(r"[ ·]", words)
        if target
    }
    assert len({t for t, _ in mentioned}) > 10
    assert [m for m in sorted(mentioned) if m[0] not in TARGETS] == []


def test_help_lists_every_target():
    out = run_make("help").stdout
    listed = [line.split()[0] for line in out.splitlines()]
    assert sorted(listed) == sorted(TARGETS - {"help"})


@pytest.mark.parametrize(
    ("target", "packages"),
    [("budget", ["transformers", "jinja2"]), ("smoke", ["torch", "trl", "peft"])],
)
def test_missing_packages_are_named(tmp_path, target, packages):
    """setup-dev 환경에는 없는 패키지다. -S 는 site-packages 를 빼고 띄운다."""
    ran = "print('RAN')\n"
    (tmp_path / "ko_judge").mkdir()
    (tmp_path / "ko_judge/budget.py").write_text(ran)
    (tmp_path / "pytest.py").write_text(ran)
    args = [target, f"PY={sys.executable} -S"]
    for package in packages:  # 하나라도 없으면 멈춘다
        res = run_make(*args, PYTHONPATH=str(tmp_path))
        assert res.returncode != 0 and "RAN" not in res.stdout
        assert f"-c requirements/train.txt {' '.join(packages)}" in res.stderr
        (tmp_path / f"{package}.py").touch()
    res = run_make(*args, PYTHONPATH=str(tmp_path))
    assert res.returncode == 0 and "RAN" in res.stdout, res.stderr
