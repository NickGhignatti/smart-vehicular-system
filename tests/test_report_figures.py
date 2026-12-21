import pytest

from scripts import report_figures


def test_missing_benchmark_folder_exits_with_the_command_that_makes_it(tmp_path, capsys):
    with pytest.raises(SystemExit):
        report_figures.main(["--benchmark-dir", str(tmp_path / "nope"), "--human-dir", str(tmp_path)])
    assert "scripts/benchmark.sh" in capsys.readouterr().err


def test_scenario_rows_take_medians_and_count_contacts():
    def run(scenario, jerk, ttc, contacts, safety_brakes):
        return {"scenario": scenario, "jerk_rms_mps3": jerk, "min_ttc_s": ttc,
                "contacts": contacts, "safety_brakes": safety_brakes}
    runs = [run("fast_cut_in", "1.0", "0.0", "2", "5"), run("slow_jam", "1.0", "3.0", "0", "0"),
            run("fast_cut_in", "2.0", "3.0", "0", "1"), run("slow_jam", "3.0", "4.0", "0", "0")]
    assert report_figures.scenario_rows(runs) == [
        ["slow jam", "2", "2.00", "3.50", "0", "0", "0"],
        ["fast cut-in", "2", "1.50", "1.50", "1", "2", "6"],
    ]


def test_quartile_cell_shows_median_and_middle_half_ignoring_nan():
    assert report_figures.quartile_cell([1, 2, float("nan"), 3, 4, 5], "{:.2f}") == "3.00 (2.00 – 4.00)"


def test_human_rows_leave_out_energy_of_slow_windows():
    def window(distance_m):
        return {column: "1.0" for _, column, _ in report_figures.HUMAN_COLUMNS} | {"distance_m": distance_m}
    rows = report_figures.human_rows([window("50"), window("200")], [window("100")])
    assert rows[0] == ["Jerk [m/s³]", "1.00 (1.00 – 1.00)", "1.00 (1.00 – 1.00)", "1.00 (1.00 – 1.00)"]
    assert rows[-1][2] == "—"


def test_help_lists_both_folders(capsys):
    with pytest.raises(SystemExit):
        report_figures.main(["--help"])
    help_text = capsys.readouterr().out
    assert "--benchmark-dir" in help_text and "--human-dir" in help_text
