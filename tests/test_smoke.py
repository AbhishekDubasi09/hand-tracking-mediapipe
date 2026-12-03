"""Smoke test: run the hand tracker once on a sample photo, without a window."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def test_sample_photo_finds_a_hand(tmp_path):
    out = tmp_path / "out.png"
    sample = os.path.join(ROOT, "works samples", "hand with nodes.jpg")
    result = subprocess.run(
        [sys.executable, "main.py", "--image", sample, "--output", str(out), "--no-show", "--print-landmarks"],
        cwd=ROOT, capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert "1 hand(s) found." in result.stdout
    assert out.exists()
