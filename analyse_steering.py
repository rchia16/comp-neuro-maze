"""Separate v2 descriptive development estimates. No trial-level inference."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from flex_score import contrasts, minimum, shortcut


def difference(values: list) -> float | None:
    """Early minus late R-H in percentage points, preserving missing cells."""
    if len(values) != 4 or None in values:
        return None
    a, b, c, d = values
    return 100 * ((a-b) - (c-d))


def average(rows, key="outcome"):
    observed = [r[key] for r in rows if r.get(key) is not None]
    return mean(observed) if observed else None


def matched(rows: list) -> dict:
    """Require complete, binding cells and one stratum per contrast."""
    keys = ("task", "family_group", "training_arm", "speed_m_s",
            "controller_id", "model", "seed", "penalty", "input_mode",
            "study_hash", "adapter", "turn_angle_rad")
    if len({tuple(r.get(k) for k in keys) for r in rows}) != 1:
        raise ValueError("Empty or mixed comparison strata")
    maze = rows[0]["task"] == "maze"
    if maze and rows[0]["controller_id"] == "grid_proxy":
        raise ValueError("Synthetic grid excluded from primary contrasts")
    values = []
    binding = False
    for stage in ("early", "late"):
        cells = []
        for probe in (["FLEX0", "FLEX2"] if maze else [None]):
            for role in ("R", "H"):
                group = [r for r in rows if r["stage"] == stage
                         and r["resource_role"] == role and r["probe_id"] == probe]
                if len(group) != 1:
                    return dict(available=False, reason="missing or duplicate")
                cells.append(group[0])
        if maze and len({r["pair_id"] for r in cells}) != 1:
            raise ValueError("Unmatched FLEX0")
        if any(r["outcome"] is None for r in cells):
            return dict(available=False, reason="infeasible")
        binding |= any(r["max_mac"] > h["model_budget"]
                       for r, h in zip(cells[::2], cells[1::2]))
        values.append([r["outcome"] for r in cells])
    result = (contrasts(*values) if maze else
              dict(available=True, reduction_pp=difference(sum(values, [])),
                   maintained=all(l >= e for e, l in zip(*values))))
    result.update(cells=values, binding=binding)
    if not binding:
        return dict(available=False, reason="nonbinding", cells=values)
    if maze and not all(r.get("familiar") for r in rows):
        return dict(available=False, reason="unverified recall", cells=values)
    return result


def summary(rows: list, criterion: float) -> dict:
    groups = defaultdict(list)
    pairs = defaultdict(list)
    choices = defaultdict(lambda: [[], []])
    for r in rows:
        if r.get("protocol_version") != "2.0":
            raise ValueError("Expected protocol 2.0")
        family = r["family_group"]
        if r.get("matched_probe"):
            family += "-" + r["matched_probe"]
        key = (r["checkpoint"], r["task"], r["controller_id"],
               family, r["subtype"], r["turn_angle_rad"],
               r["speed_m_s"], r["resource_role"])
        groups[key].append(r)
        if r["controller_id"] == "grid_proxy" or r.get("matched_probe") in (
                "FLEX7", "FLEX8"):
            if r["probe_id"] in ("FLEX7", "FLEX8") and r["outcome"] is not None:
                choices[key[0], key[-1]][int(r["probe_id"][-1])-7].append(r)
            continue
        if r.get("matched_probe", "FLEX2") != "FLEX2":
            continue
        if r["stage"] not in ("early", "late") or key[-1] not in ("R", "H"):
            continue
        if r["task"] == "continuous" or r["probe_id"] in ("FLEX0", "FLEX2"):
            pairs[key[1:4]+key[5:7]].append(r)
    predictions, budgets = [], defaultdict(list)
    for key, cell in groups.items():
        p = average(cell)
        row = dict(zip(("checkpoint", "task", "controller", "family",
                        "subtype", "angle", "speed", "role"), key))
        cap = cell[0]["model_budget"]
        row.update(n=len(cell), valid=sum(r["outcome"] is not None for r in cell),
                   probability=p, cap=cap, mac=average(cell, "mean_mac"))
        for metric in ("latency_s", "heading_error_rad", "clearance_m"):
            row[metric] = average(cell, metric)
            row[metric+"_n"] = sum(r.get(metric) is not None for r in cell)
        predictions.append(row)
        if cap is not None:
            scope = "within" if key[-1].startswith("within") else "common"
            budgets[key[:-1]+(scope,)].append((cap, p))
    changes = []
    for key, cell in pairs.items():
        result = matched(cell)
        if key[0] == "maze":
            for stage in ("early", "late"):
                native = {r["probe_id"]: r for r in cell
                          if r["resource_role"] == "R" and r["stage"] == stage}
                if len(native) == 2:
                    base = native["FLEX0"]["mean_mac"]
                    delta = native["FLEX2"]["mean_mac"] - base
                    changes.append(dict(family=key[2], stage=stage, delta=delta,
                                        counts=[r["decisions"] for r in native.values()]))
        result["stratum"] = key
        pairs[key] = result
    branches = []
    for (p, role), arms in choices.items():
        counts = shortcut(*[[r["choice"] for r in arm] for arm in arms])
        branches.append(dict(checkpoint=p, role=role, **counts,
                             reached=[sum(r["reached"] for r in a) for a in arms]))
    return dict(predictions=predictions, contrasts=list(pairs.values()),
                reengagement=changes, exploratory_choices=branches,
                minimum=[dict(stratum=k, cap=minimum(v, criterion), tested=v)
                         for k, v in budgets.items()])


def figures(report: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = report["predictions"]
    for i, title in enumerate(["Learning trajectories", "Resource dependence",
                               "Environmental flexibility", "Re-engagement",
                               "Steering", "Transfer"], 1):
        fig, ax = plt.subplots(figsize=(9, 5))
        groups = defaultdict(list)
        for r in data:
            task, role, kind = r["task"], r["role"], r["subtype"]
            if r["probability"] is None or r["controller"] == "grid_proxy":
                continue
            label = f'{r["family"]} {kind}'
            x, y = r["checkpoint"], r["probability"]
            if task == "continuous":
                label = f'{r["angle"]:.2f} rad {r["speed"]} m/s'
                if i == 1 and role == "R":
                    groups[label].append((x, y))
                if i == 2 and role in ("R", "H"):
                    groups[label+" "+role].append((r["mac"], y))
                if i == 5 and role == "R":
                    groups[label].append((x, r["clearance_m"]))
            if (i == 3 and role in ("R", "H") and kind in ("unchanged", "shift")
                    and r["family"].endswith("FLEX2")):
                groups[label+" "+role].append((x, y))
            if i == 6 and role == "R" and (
                    kind == "full_route" or task == "stationary"):
                groups[label].append((x, y))
        if i == 4:
            for r in report["reengagement"]:
                groups[r["family"]].append((r["stage"], r["delta"]))
        for name, points in groups.items():
            ax.plot(*zip(*points), "o" if i == 2 else "o-", label=name)
        ax.set(xlabel={2: "Mean executed MAC / decision", 4: "Stage"}.get(
                   i, "Scheduled exposure (%)"),
               ylabel={4: "Shift minus unchanged MAC / decision",
                       5: "Minimum clearance (m)"}.get(i, "Success fraction"),
               title=f"{i}. {title} | abstract development pilot")
        if groups:
            ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8)
        fig.tight_layout()
        fig.savefig(out / f"figure{i}.png", dpi=140)
        plt.close(fig)


def analyse(root: Path) -> None:
    manifest = json.loads((root / "manifest.json").read_text())
    c = manifest["config"]
    rows = []
    for p in c["checkpoints"]:
        folder = root / f"cp{p:03}"
        if not (folder / "complete.json").exists():
            raise ValueError(f"Incomplete checkpoint {p}")
        rows.extend(json.loads((folder / "trials.json").read_text()))
    if any(r["study_hash"] != manifest["study_hash"] for r in rows):
        raise ValueError("Mixed studies")
    report = summary(rows, c["criterion"])
    report.update(study_hash=manifest["study_hash"], criterion=c["criterion"])
    out = root / "analysis"
    out.mkdir()
    figures(report, out)
    (out / "summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    analyse(parser.parse_args().root)
