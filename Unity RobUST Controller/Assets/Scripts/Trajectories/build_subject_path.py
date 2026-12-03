"""Builds a subject's own sit-to-walk path from their cut transparent baseline trials.

Usage: python build_subject_path.py [ExperimentLogs/<ID> folder]   (no argument: pick the folder)
Reads <ID>/Baseline/Truncated/*.csv (from cut_trials.py) and keeps the TRANSPARENT trials. Each trial is
normalized as in trunk_trajectory_analysis.py: zeroed at its first sample, AP/ML in % leg length, vertical
in % rise height (leg length minus the seated pelvis height at the first sample, for both segments).
One GPR per axis over all trials gives <ID>/SitToWalk_GPR_<Pelvis|Trunk>_<ID>_normalized.csv, in the
group CSV format, and a sagittal plot of the trials, the subject mean and the group mean.
Positions are the virtual front points that assist-as-needed tracks. Robot frame: forward = -x, left = -y.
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


def normalize(d, prefix):
    """Trial as 3 x 101: AP forward, vertical up, ML left, in % of leg length / rise height."""
    first = lambda col: d[col].dropna().iloc[0]  # trial columns are blank before Space
    L = first("Trial_LegLength")
    floor_z = first("Trial_SeatedCoM_Pz") - first("Trial_SeatedCoMHeight")
    rise = L - (d["CoM_VirtualFront_Pz"].iloc[0] - floor_z)
    p = d[[f"{prefix}_VirtualFront_P{a}" for a in "xyz"]].to_numpy(float)
    p -= p[0]
    norm = np.column_stack([-p[:, 0] / L, p[:, 2] / rise, -p[:, 1] / L]) * 100
    return np.array([np.interp(TAU, np.linspace(0, 1, len(p)), axis) for axis in norm.T])


def main(args):
    if args:
        folder = Path(args[0])
    else:
        from tkinter import Tk, filedialog
        Tk().withdraw()
        folder = Path(filedialog.askdirectory(title="Select the subject folder (ExperimentLogs/<ID>)"))
    sid = folder.name
    files = sorted((folder / "Baseline" / "Truncated").glob("*.csv"))
    trials = [d for d in map(pd.read_csv, files) if d["ControlMode"].iloc[-1] == "TRANSPARENT"]
    if not trials:
        sys.exit(f"No cut TRANSPARENT trials in {folder / 'Baseline' / 'Truncated'}")
    print(f"{sid}: {len(trials)} transparent trials")

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")
    for ax, (segment, prefix) in zip(axes, SEGMENTS.items()):
        norm = np.array([normalize(d, prefix) for d in trials])  # trials x axes x time
        fits = [fit_and_predict_gpr(np.tile(TAU, len(norm)), norm[:, i].ravel(), TAU) for i in range(3)]
        out = folder / f"SitToWalk_GPR_{segment}_{sid}_normalized.csv"
        pd.DataFrame({
            "tau": TAU,
            "delta_AP_forward_pct": fits[0][0], "delta_Vertical_up_pct": fits[1][0], "delta_ML_left_pct": fits[2][0],
            "sd_AP_pct": fits[0][1], "sd_Vertical_pct": fits[1][1], "sd_ML_pct": fits[2][1],
        }).to_csv(out, index=False, float_format="%.15g")
        print(f"  saved {out}")

        for trial in norm:
            ax.plot(trial[0], trial[1], color="0.7", lw=1)
        ax.plot(fits[0][0], fits[1][0], "k", lw=2.5, label=f"{sid} GPR mean ({len(norm)} trials)")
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
