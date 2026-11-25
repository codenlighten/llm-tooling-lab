import pytest

from examples import demo


def test_demo_runs_offline_and_shows_each_part(capsys: pytest.CaptureFixture[str]) -> None:
    demo.main()
    out = capsys.readouterr().out
    for marker in (
        "stop_reason: final",
        "requires approval",
        "pass 2",
        "cost 0.000000 USD",
        "regressions",
    ):
        assert marker in out
