r"""Archived runs are located by a per-machine setting, not by a path in the repository."""

import os
from pathlib import Path

import pytest

from vfe3.paper import runs


def test_archive_roots_come_from_the_environment() -> None:
    assert runs.run_search_roots({}) == ("vfe3_runs",)
    env = {runs.RUN_ARCHIVE_ENV: os.pathsep.join(["first", " second ", ""])}
    assert runs.run_search_roots(env) == ("vfe3_runs", "first", "second")


def test_a_path_below_an_archive_root_resolves_past_the_name_search_depth(tmp_path: Path) -> None:
    rel = Path("a") / "b" / "c" / "d" / "run_x"
    target = tmp_path / "archive" / rel
    target.mkdir(parents=True)
    (target / "config.json").write_text("{}", encoding="utf-8")

    found = runs.find_run_folder(rel.as_posix(), base=tmp_path / "repo", roots=[tmp_path / "archive"])
    assert found == target


def test_a_bare_name_with_two_copies_stays_ambiguous(tmp_path: Path) -> None:
    for folder in (tmp_path / "archive" / "run_x", tmp_path / "archive" / "dated" / "run_x"):
        folder.mkdir(parents=True)
        (folder / "config.json").write_text("{}", encoding="utf-8")

    with pytest.raises(runs.AmbiguousRunFolder):
        runs.find_run_folder("run_x", base=tmp_path / "repo", roots=[tmp_path / "archive"])
