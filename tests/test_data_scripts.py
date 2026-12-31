"""The scripts that write the committed dataset (scripts/data), run on the committed files or a copy."""
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

import config
from live import results

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "data"))
import add_state_results  # noqa: E402
import dataset_creation  # noqa: E402
import rebuild_final_output  # noqa: E402


def test_a_rebuild_keeps_the_committed_dataset():
    committed = pd.read_parquet(ROOT / config.FINAL_OUTPUT_PATH)
    rebuilt = rebuild_final_output.rebuild(committed, "measurements")
    pd.testing.assert_frame_equal(rebuilt, committed)

    # Around the end of the ocean data; values can differ in their last bits between machines
    recent = committed[pd.to_datetime(committed["date"], format="%m/%d/%Y") >= "2023-06-01"].reset_index(drop=True)
    rebuilt = rebuild_final_output.rebuild(recent, "oad")
    pd.testing.assert_frame_equal(rebuilt.isna(), recent.isna())


def test_a_file_without_the_toxin_column_stops_the_build(tmp_path):
    path = tmp_path / "newport-da.csv"
    path.write_text("CollectDate,DA\n1/2/2020,30\n")
    with pytest.raises(ValueError, match="newport-da.csv"):
        dataset_creation.process_da({"newport": str(path)})


def test_state_results_are_appended_once(tmp_path, monkeypatch, capsys):
    # backend.api makes this path absolute, and the script would then write the real dataset
    monkeypatch.setattr(config, "FINAL_OUTPUT_PATH", "data/processed/final_output.parquet")
    for folder in ("data/raw/da-input", "data/raw/state-results"):
        shutil.copytree(ROOT / folder, tmp_path / folder)
    table = tmp_path / config.FINAL_OUTPUT_PATH
    table.parent.mkdir()
    shutil.copy(ROOT / config.FINAL_OUTPUT_PATH, table)
    before = {p.name: p.read_bytes() for p in (tmp_path / "data/raw/da-input").glob("*.csv")}

    end = pd.Timestamp(config.DATASET_END)
    recorded = pd.read_csv(next((ROOT / "data/raw/state-results").glob("*.csv")), dtype={"raw": str})
    day = lambda n: f"{end + pd.Timedelta(days=n):%Y-%m-%d}"  # noqa: E731
    pd.concat([
        recorded[recorded["source"] == "WDFW"].tail(1),
        pd.DataFrame([("WDFW", "long-beach", "Razor Clams", "1999-10-05", "77"),  # in the original files
                      ("WDFW", "copalis", "Razor Clams", day(-40), "88"),  # published late
                      ("WDFW", "copalis", "Razor Clams", day(2), "99")],
                     columns=add_state_results.KEY),
    ])[add_state_results.KEY].to_csv(tmp_path / "samples.csv", index=False)

    for module in (add_state_results, results):
        monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(results, "LIVE_START", results.LIVE_START)  # main() moves it
    monkeypatch.setattr(sys, "argv", ["add_state_results.py", "--samples", str(tmp_path / "samples.csv"),
                                      "--until", day(14)])
    assert add_state_results.main() == 0
    after = {p.name: p.read_bytes() for p in (tmp_path / "data/raw/da-input").glob("*.csv")}
    assert [name for name in after if after[name] != before[name]] == ["copalis-da.csv"]
    assert after["copalis-da.csv"].startswith(before["copalis-da.csv"])
    added = after["copalis-da.csv"][len(before["copalis-da.csv"]):].decode().split()
    assert [line.split(",")[1] for line in added] == ["88", "99"]
    weekly = pd.read_parquet(table)
    assert weekly.loc[(weekly["site"] == "Copalis") & (weekly["date"] == f"{end:%m/%d/%Y}"), "da"].tolist() == [99]

    capsys.readouterr()
    assert add_state_results.main() == 0
    assert "no new results" in capsys.readouterr().out
    assert (tmp_path / "data/raw/da-input/copalis-da.csv").read_bytes() == after["copalis-da.csv"]
