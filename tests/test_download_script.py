"""Tests for the downloader's checksum verification and jaco URL fix.

Requires a POSIX bash (Linux CI, macOS, or Git Bash on Windows); the tests skip
when none is available. They do not touch the network: the verification
functions are sourced from the real script and exercised on tiny local files.
"""

import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "download_dataset.sh"


def _find_bash():
    candidates = []
    if os.environ.get("BASH"):
        candidates.append(os.environ["BASH"])
    if os.name == "nt":
        candidates += [
            r"C:\Program Files\Git\bin\bash.exe",
            r"C:\Program Files\Git\usr\bin\bash.exe",
        ]
    else:
        candidates.append(shutil.which("bash"))
    for candidate in candidates:
        if not candidate or not Path(candidate).exists():
            continue
        try:
            result = subprocess.run(
                [candidate, "--version"],
                capture_output=True,
                text=True,
                timeout=20,
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        if result.returncode == 0 and "bash" in result.stdout.lower():
            return candidate
    return None


BASH = _find_bash()
pytestmark = pytest.mark.skipif(BASH is None, reason="POSIX bash not available")


def _run(body, env_extra):
    env = os.environ.copy()
    env.update({key: str(value) for key, value in env_extra.items()})
    # Git Bash on Windows occasionally fails to spawn coreutils (transient
    # "Win32 error 299"); retry so the tests are not flaky for that reason.
    for _ in range(4):
        result = subprocess.run(
            [BASH, "-c", 'source "$SCRIPT"; ' + body],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        transient = "tool found; skipping integrity check" in result.stderr
        if not transient:
            return result
    return result


@pytest.fixture
def toy(tmp_path):
    target = tmp_path / "toy.bin"
    target.write_bytes(b"toy payload")
    checks = tmp_path / "checks"
    checks.mkdir()
    return {
        "target": target,
        "checks": checks,
        "md5": hashlib.md5(target.read_bytes()).hexdigest(),
        "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
    }


def _env(toy, **extra):
    env = {
        "SCRIPT": SCRIPT.as_posix(),
        "TARGET": toy["target"].as_posix(),
        "CHECKSUM_DIR": toy["checks"].as_posix(),
    }
    env.update(extra)
    return env


def test_script_has_valid_bash_syntax():
    result = subprocess.run([BASH, "-n", SCRIPT.as_posix()], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_matching_md5_pin_passes(toy):
    (toy["checks"] / "checksums.md5").write_text(
        f"{toy['md5']}  toy.bin\n", encoding="utf-8"
    )
    result = _run('verify_file "$TARGET" toy.bin', _env(toy))
    assert result.returncode == 0
    assert "md5 OK for toy.bin" in result.stdout


def test_mismatching_pin_fails(toy):
    (toy["checks"] / "checksums.md5").write_text(
        "0" * 32 + "  toy.bin\n", encoding="utf-8"
    )
    result = _run('verify_file "$TARGET" toy.bin', _env(toy))
    assert result.returncode != 0
    assert "FAILED: md5 mismatch" in result.stderr


def test_sha256_pin_is_preferred_over_md5(toy):
    (toy["checks"] / "checksums.sha256").write_text(
        f"{toy['sha256']}  toy.bin\n", encoding="utf-8"
    )
    (toy["checks"] / "checksums.md5").write_text(
        "0" * 32 + "  toy.bin\n", encoding="utf-8"
    )
    result = _run('verify_file "$TARGET" toy.bin', _env(toy))
    assert result.returncode == 0
    assert "sha256 OK for toy.bin" in result.stdout


def test_explicit_sha256_argument_overrides_pins(toy):
    (toy["checks"] / "checksums.md5").write_text(
        "0" * 32 + "  toy.bin\n", encoding="utf-8"
    )
    result = _run(
        'verify_file "$TARGET" toy.bin "$EXPECTED"',
        _env(toy, EXPECTED=toy["sha256"]),
    )
    assert result.returncode == 0
    assert "sha256 OK for toy.bin" in result.stdout


def test_no_pin_reports_computed_hash_and_does_not_claim_verification(toy):
    result = _run('verify_file "$TARGET" toy.bin', _env(toy))
    assert result.returncode == 0
    assert "no pinned digest for toy.bin" in result.stderr
    assert toy["sha256"] in result.stderr
    assert "OK for" not in result.stdout


def test_repo_checksums_pin_the_jaco_downloads():
    sha = (ROOT / "scripts" / "checksums.sha256").read_text(encoding="utf-8")
    md5 = (ROOT / "scripts" / "checksums.md5").read_text(encoding="utf-8")
    assert "dataset_info.json" in sha and "features.json" in sha
    assert "jaco_play-train.tfrecord-00000-of-00128" in md5
    assert "dataset_info.json" in md5 and "features.json" in md5
    # No hex digest may be a placeholder.
    for line in (sha + "\n" + md5).splitlines():
        if line.strip() and not line.startswith("#"):
            digest, name = line.split()[:2]
            assert len(digest) in (32, 64), line
            assert all(c in "0123456789abcdef" for c in digest), line


def test_jaco_url_uses_the_real_shard_name():
    text = SCRIPT.read_text(encoding="utf-8")
    assert "jaco_play-train.tfrecord-00000-of-00128" in text
    assert "-of-00001\"" not in text
    assert "extract_frames.py does NOT" in text


def test_unknown_source_is_rejected_without_network(tmp_path):
    result = subprocess.run(
        [
            BASH,
            SCRIPT.as_posix(),
            "not-a-source",
            (tmp_path / "dest").as_posix(),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 1
    assert "Unknown source" in result.stderr
