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


def test_rmse_cells_join_bias_and_spread_above_the_first_range(tmp_path):
    (tmp_path / "by_range.csv").write_text(
        "mode,range,frames,bias_m,std_m\n"
        "fused,0-1.5,1,9,9\nfused,1.5-3,1,0.03,0.04\nfused,3-5,1,0,0.1\nfused,5-50,1,-0.12,0.05\n")
    assert report_figures.rmse_cells(tmp_path / "by_range.csv", "fused") == ["0.050", "0.100", "0.130"]


def test_long_run_rows_take_the_worst_ttc_and_add_contacts():
    def run(scenario, ttc, contacts):
        return {"scenario": scenario, "min_ttc_s": ttc, "contacts": contacts}
    runs = [run("fast_cut_in", "1.3", "0"), run("slow_jam", "3.5", "0"), run("fast_cut_in", "2.0", "1")]
    assert report_figures.long_run_rows(runs) == [["slow jam", "3.50", "0"], ["fast cut-in", "1.30", "1"]]


def test_help_lists_the_input_folders(capsys):
    with pytest.raises(SystemExit):
        report_figures.main(["--help"])
    help_text = capsys.readouterr().out
    assert all(option in help_text for option in ("--benchmark-dir", "--human-dir", "--long-dir"))
