"""Frozen paired probes. Only sensor and motion tensors enter inference."""

import numpy as np
import torch

from diagnostic_correction import (
    CONDITIONS, TIMES, couple, innovation, reference,
)
from diagnostic_models import ROTATION_MACS, InterfaceControl
from evaluate_representation import measure
from pretrain_spatial import angle_error, odometry
from representation_data import SCALE_M, Replay, mapping


def analytical_gate(panels: dict, jacobian: torch.Tensor,
                    config: dict) -> tuple[dict, dict]:
    """Require full rank, observed improvement and lower uncertainty."""
    rows, traces = [], {}
    for condition in CONDITIONS:
        for t in TIMES:
            panel = panels[condition, t]
            result = reference(panel.x, jacobian, config)
            error = (result["xy"] - panel.y[:, :2]).norm(dim=1)
            rows.append(dict(condition=condition, time=t - 5,
                             pose_m=error.mean().item(),
                             variance_m2=result["variance"].mean().item(),
                             macs=result["macs"]))
            traces[f"{condition}_{t}_xy"] = result["xy"].numpy()
    first = {r["condition"]: r for r in rows if r["time"] == 1}
    valid = torch.linalg.matrix_rank(jacobian).item() == 2 and all(
        first["restored"][key] < first["missing"][key]
        for key in ("pose_m", "variance_m2"))
    return dict(passed=valid, jacobian=jacobian.tolist(), rows=rows), traces


def analytic_motion(data: Replay) -> dict:
    pose = odometry(data.x)
    error = (pose[:, :2] - data.y[:, :2]).norm(dim=1)
    yaw = angle_error(pose[:, 2] - data.y[:, 2]).abs()
    return dict(pose_m=error.mean().item(), heading_rad=yaw.mean().item(),
                drift_per_m=error.sum().item() / data.distance_m.sum(),
                macs=ROTATION_MACS)


@torch.no_grad()
def correction(model, panels, jacobian, config, caps):
    """Paired acute intervention, with zero to three post-return views."""
    rows, traces = [], {}
    for cap in caps:
        for condition in CONDITIONS:
            curves = {"original": [], "coupled": []}
            for t in TIMES:
                data = panels[condition, t]
                before = model.infer(data.x, cap)
                after = couple(before, data.x, jacobian,
                               config["coupling_rate"])
                for mode, state in (("original", before), ("coupled", after)):
                    xy = state["output"][:, :2]
                    error = (xy - data.y[:, :2]).norm(dim=1)
                    residual = innovation(data.x, xy, jacobian).norm(dim=1)
                    residual[data.x[:, -1, 4] == 0] = torch.nan
                    uncertainty = state["output"][:, 9:11].clamp(-7, 3).exp()
                    key = f"{condition}_{cap}_{mode}_{t}"
                    for field, value in dict(
                            **state, error=error, innovation=residual).items():
                        traces[key + "__" + field] = value.numpy()
                    calls = state.get("corrections", torch.zeros(1))
                    curves[mode].append(dict(
                        condition=condition, cap=cap, mode=mode, time=t - 5,
                        pose_m=error.mean().item(),
                        innovation=residual.mean().item(),
                        head_variance_m2=uncertainty.sum(1).mean().item(),
                        refinements=state["iterations"].float().mean().item(),
                        corrections=calls.float().mean().item(),
                        macs=state["macs"].float().mean().item()))
            for curve in curves.values():
                initial = curve[0]["pose_m"]
                recovered = None
                for row in curve:
                    delta = initial - row["pose_m"]
                    fraction = delta / initial if initial else np.nan
                    if (recovered is None and
                            fraction >= config["recovery_fraction"]):
                        recovered = row["time"]
                    row.update(reduction_m=delta, proportional=fraction)
                for row in curve:
                    row["recovery_views"] = recovered
                rows.extend(curve)
    return rows, traces


@torch.no_grad()
def interfaces(model: InterfaceControl, native: Replay, novel: Replay,
               base: dict) -> tuple[list, dict]:
    """Keep B on the main path. Change only inputs to the primary bank."""
    rows, traces = [], {}
    weight = model.translate.weight
    learned = weight.clone()
    ideal = mapping(base, "B").T @ mapping(base, "A")
    for stage, mode in (("native", "fixed"), ("ideal", "fixed"),
                        ("learned", "fixed"), ("adaptive", "intact"),
                        ("remove_prior", "remove_prior"),
                        ("bypass", "bypass")):
        model.native = native.x if stage == "native" else None
        weight.copy_(torch.Tensor(ideal.T) if stage == "ideal" else learned)
        row, raw = measure(model, novel, "new_B", intervention=mode)
        row["stage"] = stage
        selected = raw["route"] == 1
        row["selected"] = int(selected.sum())
        if selected.any():
            subset = novel.x[selected]
            translated = (native.x[selected, :, :4] if stage == "native"
                          else model.translate(subset[:, :, :4]))
            visible = subset[:, :, 4].bool()
            features = translated[visible]
            diff = features - native.x[selected, :, :4][visible]
            y = novel.y[selected, :7]
            delta = torch.from_numpy(raw["module"][selected, :7]) - y
            row.update(
                feature_rms=diff.square().mean().sqrt().item(),
                module_pose_m=delta[:, :2].norm(dim=1).mean().item(),
                module_heading_rad=angle_error(
                    delta[:, 2]).abs().mean().item(),
                module_boundary_m=delta[:, 3:7].abs().mean().item() * SCALE_M)
            for i in range(4):
                row[f"mean_{i}"] = features[:, i].mean().item()
                row[f"sd_{i}"] = features[:, i].std(unbiased=False).item()
            raw["translated"] = translated.numpy()
        rows.append(row)
        traces.update({stage + "__" + k: v for k, v in raw.items()})
    return rows, traces
