from __future__ import annotations

from typer.testing import CliRunner

from pablo import __version__
from pablo.cli import app

runner = CliRunner()


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_doctor_reports_unreachable_server() -> None:
    result = runner.invoke(app, ["doctor", "--endpoint", "http://127.0.0.1:9/v1"])
    assert result.exit_code == 1
    assert "not reachable" in result.output
