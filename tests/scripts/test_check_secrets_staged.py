"""Behavioural tests for scripts/check_secrets_staged.py.

The gate is only worth having if it actually FIRES. A version of the OpenAI
rule that assumed pure alphanumerics after "sk-" silently green-lit a planted
sk-proj- key, which is why these cases assert the returned exit code rather
than grepping the script's source.

The gate is driven IN-PROCESS (import + call main()) rather than by spawning an
interpreter: the test-only home I/O guard in tests/conftest.py correctly flags
a subprocess interpreter that lives under the Hermes tree, and the right answer
is to not spawn one, never to bypass the guard with allow_real_home_io. The CLI
wiring itself is proven separately, in the real repo, by staging a planted key
and watching lefthook refuse the commit.
"""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GATE_PATH = ROOT / "scripts" / "check_secrets_staged.py"

FAKE_OPENAI = "sk-proj-" + "A" * 40
FAKE_ANTHROPIC = "sk-ant-api03-" + "b" * 30
FAKE_GH = "ghp_" + "c" * 36
FAKE_AWS = "AKIA" + "ABCDEFGHIJKLMNOP"
# Built from parts so this source file carries no literal PEM marker.
FAKE_PEM = "-----BEGIN " + "OPENSSH PRIVATE KEY-----"


def _load_gate():
    spec = importlib.util.spec_from_file_location("check_secrets_staged", GATE_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GATE = _load_gate()


@pytest.fixture()
def staged_repo(tmp_path, monkeypatch):
    """A throwaway git repo with one file staged; cwd left inside it."""

    def _make(name: str, content: str) -> Path:
        repo = tmp_path / "r"
        repo.mkdir()
        import subprocess

        for args in (
            ["git", "init", "-q", "."],
            ["git", "config", "user.email", "t@t"],
            ["git", "config", "user.name", "t"],
        ):
            subprocess.run(args, cwd=repo, check=True, capture_output=True)
        (repo / name).write_text(content)
        subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True)
        monkeypatch.chdir(repo)
        return repo

    return _make


@pytest.mark.parametrize(
    "name, content",
    [
        (".env.example", f"OPENAI_API_KEY={FAKE_OPENAI}\n"),
        (".env.example", f"ANTHROPIC_API_KEY={FAKE_ANTHROPIC}\n"),
        (".env.example", "SERVICE_TOKEN=abcdef1234567890abcd\n"),
        ("conf.py", f'KEY = "{FAKE_OPENAI}"\n'),
        ("conf.py", f'TOKEN = "{FAKE_GH}"\n'),
        ("run.sh", f"export A={FAKE_AWS}\n"),
        ("id_thing", f"{FAKE_PEM}\nfake\n"),
    ],
)
def test_blocks_real_looking_credentials(staged_repo, name, content):
    staged_repo(name, content)
    assert GATE.main() == 1


@pytest.mark.parametrize(
    "name, content",
    [
        (".env.example", "OPENAI_API_KEY=<your-key>\nAPI_SERVER_KEY=${API_SERVER_KEY}\n"),
        (".env.example", "GH_TOKEN=sk-...\n"),
        (".env.example", "OPENAI_API_KEY=\n"),
        # tracked today and benign: a docker image, not a credential
        (".env.example", "TERMINAL_MODAL_IMAGE=nikolaik/python-nodejs:python3.11-nodejs20\n"),
        (".env.example", "MAX_TOKENS=4096\n"),
        (".env.example", "SERVICE_TOKEN=https://example.com/token\n"),
        ("NOTES.md", "Keys look like sk-<redacted> in the dashboard.\n"),
        ("ok.py", "def add(a, b):\n    return a + b\n"),
    ],
)
def test_allows_placeholders_and_benign_values(staged_repo, name, content):
    staged_repo(name, content)
    assert GATE.main() == 0


def test_does_not_print_the_value(staged_repo, capsys):
    staged_repo(".env.example", f"OPENAI_API_KEY={FAKE_OPENAI}\n")
    assert GATE.main() == 1
    captured = capsys.readouterr()
    assert FAKE_OPENAI not in (captured.out + captured.err)
