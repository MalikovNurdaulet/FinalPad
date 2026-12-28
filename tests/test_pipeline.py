import subprocess
import sys

import pytest
from PIL import Image

from src.pipeline import (
    ARTIFACTS, FIGURES, RAW_FILE,
    STEPS, run_pipeline, verify_artifacts,
)


@pytest.fixture
def project(tmp_path):
    for module in STEPS:
        path = tmp_path / (module.replace(".", "/") + ".py")

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("pass", encoding="utf-8")

    for name in ARTIFACTS:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)

        if name in FIGURES:
            Image.new("RGB", (1050, 600)).save(path)
        else:
            path.write_text("test artifact", encoding="utf-8")

    return tmp_path


def test_verify_artifacts(project):
    verify_artifacts(project)

    figure = project / FIGURES[0]
    Image.new("RGB", (400, 400)).save(figure)

    with pytest.raises(ValueError, match="Invalid figure size"):
        verify_artifacts(project)

    Image.new("RGB", (1050, 600)).save(figure)
    (project / RAW_FILE).unlink()

    with pytest.raises(FileNotFoundError, match="Missing or empty artifacts"):
        verify_artifacts(project)


def test_pipeline_offline(project, monkeypatch):
    calls = []

    def fake_run(command, *, cwd, check):
        assert cwd == project
        assert check is True
        calls.append(command)

    monkeypatch.setattr("src.pipeline.subprocess.run", fake_run)

    run_pipeline(
        offline=True, run_tests=True, root=project,
    )

    expected = [
        [sys.executable, "-m", module]
        for module in STEPS[1:]
    ]

    expected.append([sys.executable, "-m", "pytest", "-q"])

    assert calls == expected

    (project / RAW_FILE).unlink()

    with pytest.raises(FileNotFoundError, match="Offline mode"):
        run_pipeline(offline=True, root=project)

    assert calls == expected


def test_pipeline_fail_fast(project, monkeypatch):
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command[-1])

        if command[-1] == "src.audit":
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr("src.pipeline.subprocess.run", fake_run)

    with pytest.raises(subprocess.CalledProcessError):
        run_pipeline(run_tests=True, root=project)

    assert calls == list(STEPS[:3])