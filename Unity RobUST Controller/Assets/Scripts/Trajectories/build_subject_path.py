"""Builds a subject's own sit-to-walk paths from cut NoRobot and transparent baseline trials.

Usage: python build_subject_path.py [ExperimentLogs/<ID> folder]   (no argument: pick the folder)
Reads <ID>/Baseline/Truncated/*.csv (from cut_trials.py), separating NoRobot (OFF) and transparent
(TRANSPARENT) baseline trials. Each trial is normalized as in trunk_trajectory_analysis.py: zeroed at
its first sample, AP/ML in % leg length, vertical in % rise height. One GPR per axis and condition
exports the same mean and SD metrics as the group CSV format. Transparent paths retain the legacy
filename used by Unity; NoRobot paths include a _NoRobot suffix.
Positions are the segment centres that Unity tracks and pushes (AP/2 ahead of each back tracker, AP from
<ID>_subject_info.csv), computed from the raw tracker poses. Robot frame: forward = -x, left = -y.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from trunk_trajectory_analysis import N_TIME_POINTS, fit_and_predict_gpr

HERE = Path(__file__).parent
SEGMENTS = {"Pelvis": "CoM", "Trunk": "EE"}
TAU = np.linspace(0, 1, N_TIME_POINTS)
CONDITIONS = {"NoRobot": "OFF", "Transparent": "TRANSPARENT"}


def center(d, prefix, ap):
    """Segment centre: back tracker position + AP/2 along the tracker's forward (-y) axis, as in RobUSTDescription."""
    return (d[[f"{prefix}_m{r}3" for r in range(3)]].to_numpy(float)
            - ap / 2 * d[[f"{prefix}_m{r}1" for r in range(3)]].to_numpy(float))


def normalize(d, prefix, ap, leg_length):
    """Trial as 3 x 101: AP forward, vertical up, ML left, in % of leg length / rise height."""
    first = lambda col: d[col].dropna().iloc[0]  # trial columns are blank before Space
    L = leg_length
    floor_z = first("Trial_SeatedCoM_Pz") - first("Trial_SeatedCoMHeight")
    rise = L - (center(d, "CoM", ap["CoM"])[0, 2] - floor_z)
    p = center(d, prefix, ap[prefix])
    p -= p[0]
    norm = np.column_stack([-p[:, 0] / L, p[:, 2] / rise, -p[:, 1] / L]) * 100
    return np.array([np.interp(TAU, np.linspace(0, 1, len(p)), axis) for axis in norm.T])


def main(args):
    if args:
        folder = Path(args[0])
    else:
        from tkinter import Tk, filedialog
        Tk().withdraw()
        folder = Path(filedialog.askdirectory(
            title="Select the subject folder or its Baseline/Truncated folder"))
    selected = folder
    if selected.name.lower() == "truncated" and selected.parent.name.lower() == "baseline":
        folder = selected.parent.parent
        trials_folder = selected
    elif selected.name.lower() == "baseline":
        folder = selected.parent
        trials_folder = selected / "Truncated"
    else:
        trials_folder = selected / "Baseline" / "Truncated"
    sid = folder.name
    info = pd.read_csv(next(folder.glob("*_subject_info.csv"))).iloc[0]
    ap = {"CoM": info["CoM_AP_m"], "EE": info["EE_AP_m"]}
    files = sorted(trials_folder.glob("*.csv"))
    trials_by_condition = {name: [] for name in CONDITIONS}
    for path in files:
        d = pd.read_csv(path)
        if "ControlMode" not in d.columns:
            print(f"  skipping {path.name}: missing ControlMode column")
            continue
        mode = d["ControlMode"].dropna().astype(str).str.strip().str.upper().mode()
        if mode.empty:
            print(f"  skipping {path.name}: no ControlMode values")
            continue
        condition = next((name for name, control_mode in CONDITIONS.items()
                          if mode.iloc[0] == control_mode), None)
        if condition is None:
            print(f"  skipping {path.name}: unsupported baseline ControlMode {mode.iloc[0]}")
            continue
        trials_by_condition[condition].append(d)

    for condition, trials in trials_by_condition.items():
        print(f"{sid}: {len(trials)} {condition} baseline trials")
    if not any(trials_by_condition.values()):
        sys.exit(f"No cut NoRobot (OFF) or transparent (TRANSPARENT) trials in {trials_folder}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")
    for ax, (segment, prefix) in zip(axes, SEGMENTS.items()):
        for color, (condition, trials) in zip(("C0", "C2"), trials_by_condition.items()):
            if not trials:
                continue
            norm = np.array([normalize(d, prefix, ap, info["LegLength_m"]) for d in trials])  # trials x axes x time
            fits = [fit_and_predict_gpr(np.tile(TAU, len(norm)), norm[:, i].ravel(), TAU) for i in range(3)]
            metrics = pd.DataFrame({
                "tau": TAU,
                "delta_AP_forward_pct": fits[0][0], "delta_Vertical_up_pct": fits[1][0], "delta_ML_left_pct": fits[2][0],
                "sd_AP_pct": fits[0][1], "sd_Vertical_pct": fits[1][1], "sd_ML_pct": fits[2][1],
            })
            suffix = "_NoRobot" if condition == "NoRobot" else ""
            out = folder / f"SitToWalk_GPR_{segment}_{sid}{suffix}_normalized.csv"
            metrics.to_csv(out, index=False, float_format="%.15g")
            print(f"  saved {condition} {segment} path ({len(norm)} trials): {out}")
            if condition == "Transparent":
                # Explicit condition-named copy for comparisons; keep the legacy Unity filename above.
                explicit = folder / f"SitToWalk_GPR_{segment}_{sid}_Transparent_normalized.csv"
                metrics.to_csv(explicit, index=False, float_format="%.15g")
                print(f"  saved {condition} comparison path: {explicit}")

            for trial in norm:
                ax.plot(trial[0], trial[1], color=color, alpha=0.25, lw=1)
            ax.plot(fits[0][0], fits[1][0], color=color, lw=2.5,
                    label=f"{sid} {condition} GPR mean ({len(norm)} trials)")

        group = pd.read_csv(HERE / f"SitToWalk_GPR_{segment}_NoVR_normalized.csv")
        ax.plot(group["delta_AP_forward_pct"], group["delta_Vertical_up_pct"], "--", color="C1", lw=2,
                label="Group mean (NoVR)")
        ax.set(title=segment, xlabel="AP forward (% leg length)", ylabel="Vertical (% rise height)")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.savefig(folder / f"{sid}_subject_path.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main(sys.argv[1:])
