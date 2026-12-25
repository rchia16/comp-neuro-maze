"""First-return paired contrasts. Only seed means contribute to uncertainty."""

from pathlib import Path

import pandas as pd


def contrasts(windows: pd.DataFrame, expected: int) -> pd.DataFrame:
    """Require complete paired quartets for each seed and model."""
    selected = windows[windows.cap.isin([0, 16]) & windows.condition.isin(
        ["restored", "missing"])].copy()
    selected.loc[~selected.success, "pose_m"] = float("nan")
    index = ["seed", "model", "mode"]
    paired = selected.pivot(index=index + ["window"],
                            columns=["condition", "cap"], values="pose_m")
    columns = pd.MultiIndex.from_product([["restored", "missing"], [0, 16]])
    paired = paired.reindex(columns=columns).dropna()
    effects = pd.DataFrame(index=paired.index)
    for cue in ("restored", "missing"):
        effects[cue] = paired[cue, 0] - paired[cue, 16]
    effects["selective_m"] = effects.restored - effects.missing
    groups = effects.groupby(level=index)
    result = groups.mean().reindex(selected.set_index(index).index.unique())
    result["pairs"] = groups.size().reindex(result.index, fill_value=0)
    result.loc[result.pairs != expected, effects.columns] = float("nan")
    return result.reset_index()


def matches(cells: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Retain all candidate comparisons, including infeasible matches."""
    keys = ["seed", "condition"]
    iterative = cells.model.isin(["A", "B"])
    tests = cells[iterative & (cells.cap == 16)]
    controls = cells[~iterative | ((cells.model == "A") & (cells.cap == 16))]
    pairs = tests.merge(controls, on=keys, suffixes=("", "_control"))
    pairs = pairs[pairs.model != pairs.model_control].copy()
    ok = ((pairs.successes == config["windows"])
          & (pairs.successes_control == config["windows"]))
    pairs["delta_m"] = (pairs.pose_m - pairs.pose_m_control).where(ok)
    pairs["delta_macs"] = pairs.macs - pairs.macs_control
    pairs["capacity_match"] = ok & (
        (pairs.parameters - pairs.parameters_control).abs()
        <= config["capacity_margin"] * pairs.parameters_control)
    pairs["compute_match"] = ok & (
        pairs.delta_macs.abs() <= config["cost_margin"] * pairs.macs_control)
    pairs["accuracy_match"] = ok & (
        pairs.delta_m.abs() <= config["position_margin_m"])
    return pairs[keys + ["model", "mode", "model_control", "mode_control",
                         "delta_m", "delta_macs", "capacity_match",
                         "compute_match", "accuracy_match"]]


def summarize(root: Path, windows: pd.DataFrame, config: dict) -> None:
    """Write absolute means, matched cells and paired seed summaries."""
    keys = ["seed", "condition", "model", "mode", "cap"]
    cells = windows.groupby(keys, dropna=False).agg(
        attempts=("success", "size"), successes=("success", "sum"),
        parameters=("parameters", "first"), pose_m=("pose_m", "mean"),
        boundary_m=("boundary_m", "mean"), macs=("macs", "mean"),
        iterations=("iterations", "mean"), corrections=("corrections", "mean"),
        stopping=("stopping", "mean")).reset_index()
    incomplete = cells.successes != config["windows"]
    cells.loc[incomplete, ["pose_m", "boundary_m"]] = float("nan")
    cells.to_csv(root / "cells.csv", index=False)
    matches(cells, config).to_csv(root / "matches.csv", index=False)
    effects = contrasts(windows, config["windows"])
    effects.to_csv(root / "contrasts.csv", index=False)
    effects.groupby(["model", "mode"]).selective_m.agg(
        ["count", "mean", "std", "sem"]).to_csv(root / "uncertainty.csv")
