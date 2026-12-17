import pytest

from scripts import report_figures


def test_missing_benchmark_folder_exits_with_the_command_that_makes_it(tmp_path, capsys):
    with pytest.raises(SystemExit):
        report_figures.main(["--benchmark-dir", str(tmp_path / "nope"), "--human-dir", str(tmp_path)])
    assert "scripts/benchmark.sh" in capsys.readouterr().err


def test_help_lists_both_folders(capsys):
    with pytest.raises(SystemExit):
        report_figures.main(["--help"])
    help_text = capsys.readouterr().out
    assert "--benchmark-dir" in help_text and "--human-dir" in help_text
