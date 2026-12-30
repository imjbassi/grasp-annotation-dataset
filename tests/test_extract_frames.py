"""Tests for frame extraction, clip ids, and the RLDS/TFRecord warning."""

import sys
from pathlib import Path

import pytest

import extract_frames as ef


def _touch_images(folder: Path, names):
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).write_bytes(b"not-a-real-image")


def test_natural_key_orders_im_2_before_im_10():
    paths = [Path("im_10.jpg"), Path("im_2.jpg"), Path("im_1.jpg")]
    assert sorted(paths, key=ef._natural_key) == [
        Path("im_1.jpg"), Path("im_2.jpg"), Path("im_10.jpg")
    ]


def test_clip_id_uses_path_relative_to_source():
    src = Path("raw")
    # main() passes the video path with the suffix stripped.
    assert ef._clip_id((src / "a" / "clip.mp4").with_suffix(""), src) == "a__clip"
    assert ef._clip_id((src / "clip.mp4").with_suffix(""), src) == "clip"


def test_extract_image_sequence_samples_and_caps(tmp_path):
    seq = tmp_path / "raw" / "traj"
    _touch_images(seq, [f"im_{i}.jpg" for i in (1, 2, 10, 11, 12)])
    out = tmp_path / "frames"
    out.mkdir()
    n = ef._extract_image_sequence(seq, out, every=2, cap=2, stem="clip")
    assert n == 2
    assert sorted(p.name for p in out.iterdir()) == [
        "clip__f000000.jpg", "clip__f000002.jpg"
    ]


def test_main_extracts_frames_and_warns_about_tfrecord(tmp_path, monkeypatch, capsys):
    src = tmp_path / "raw"
    _touch_images(src / "traj", ["im_1.png", "im_2.png", "im_3.png"])
    (src / "traj" / "bad.tfrecord").write_bytes(b"tfrecord")
    out = tmp_path / "frames"
    monkeypatch.setattr(ef, "FRAMES_DIR", out)
    monkeypatch.setattr(ef, "ensure_dirs", lambda: out.mkdir(parents=True, exist_ok=True))
    monkeypatch.setattr(
        sys, "argv", ["extract_frames.py", "--src", str(src), "--every", "1"]
    )

    assert ef.main() == 0
    assert sorted(p.name for p in out.iterdir()) == [
        "traj__f000000.png", "traj__f000001.png", "traj__f000002.png"
    ]
    captured = capsys.readouterr()
    assert "does not read RLDS" in captured.err
    assert "TFRecord/RLDS file(s)" in captured.err


def test_main_rejects_zero_every(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys, "argv", ["extract_frames.py", "--src", str(tmp_path), "--every", "0"]
    )
    with pytest.raises(SystemExit):
        ef.main()
