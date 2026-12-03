"""Click-to-cut tool for sit-to-walk trials logged by RobotController (one trial per CSV).

Usage: python cut_trials.py [Baseline folder or trial CSVs]   (no argument: pick a folder)
  Left click = start, right click = end (any panel; zoom/pan with the toolbar first if needed).
  Enter = save, n = skip, q = quit.
Tracker and force plate columns are filtered over the whole trial (4th-order 6 Hz low-pass Butterworth,
zero-phase) before plotting and saving. Cut trials go to <folder>/Truncated/ with the same columns,
and each cut is appended to Truncated/cuts.csv. Trials already in Truncated/ are skipped.
Robot frame: forward = -x, up = +z.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

FS = 100.0  # Hz, RobotController log rate
B, A = butter(4, 6.0, fs=FS)
FILTERED = ("CoM_m", "EE_m", "CoM_VirtualFront", "EE_VirtualFront", "FP1_", "FP2_")
MIN_LOAD = 20.0  # N, CoP shown only while the foot loads its plate


def load(path):
    d = pd.read_csv(path)
    cols = [c for c in d.columns if c.startswith(FILTERED) and d[c].notna().all()]
    d[cols] = filtfilt(B, A, d[cols].to_numpy(float), axis=0)
    return d


def trunk_flexion(d, i0):
    """Sagittal angle [deg] of the EE tracker axis closest to vertical when seated, forward positive."""
    R = d[[f"EE_m{r}{c}" for r in range(3) for c in range(3)]].to_numpy().reshape(-1, 3, 3)
    axis = np.argmax(np.abs(R[i0, 2]))
    v = R[:, :, axis] * np.sign(R[i0, 2, axis])
    angle = np.degrees(np.arctan2(-v[:, 0], v[:, 2]))
    return angle - angle[i0]


def cut(path):
    d = load(path)
    t = (d["Timestamp"] - d["Timestamp"].iloc[0]).to_numpy()
    started = np.flatnonzero(d["TrialIndex"].to_numpy() > 0)
    i0 = started[0] if started.size else 0  # Space pressed: seated reference

    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(11, 9), layout="constrained")
    axes[0].plot(t, (d["CoM_m23"] - d["CoM_m23"].iloc[i0]) * 100, "k")
    axes[0].set_ylabel("Pelvis up (cm)")
    axes[1].plot(t, trunk_flexion(d, i0), "k")
    axes[1].set_ylabel("Trunk flexion (deg)")
    for fp, color in (("FP1", "C0"), ("FP2", "C3")):
        fz = d[f"{fp}_Fz"].to_numpy()
        axes[2].plot(t, fz, color, label=fp)
        cop = (d[f"{fp}_CoPx"].iloc[i0] - d[f"{fp}_CoPx"]) * 100
        axes[3].plot(t, np.where(np.abs(fz) > MIN_LOAD, cop, np.nan), color, label=fp)
    axes[2].set_ylabel("Fz (N)")
    axes[3].set_ylabel("CoP forward (cm)")
    axes[3].set_xlabel("Time (s)")
    axes[2].legend(loc="upper right")
    for ax in axes:
        ax.grid(alpha=0.3)
        if started.size:  # Space, and Go after the 3 s countdown
            for x in (t[i0], t[i0] + 3):
                ax.axvline(x, color="0.6", ls=":")

    marks, lines, action = {}, {}, {"key": "n"}

    def show():
        fmt = lambda k: f"{marks[k]:.2f} s" if k in marks else "-"
        fig.suptitle(f"{path.name}\nstart (left) {fmt('start')}   end (right) {fmt('end')}   "
                     "Enter save, n skip, q quit", fontsize=10)
        fig.canvas.draw_idle()

    def on_click(e):
        key = {1: "start", 3: "end"}.get(e.button)
        if key is None or e.inaxes not in list(axes) or getattr(fig.canvas.toolbar, "mode", ""):
            return
        marks[key] = e.xdata
        for ln in lines.pop(key, []):
            ln.remove()
        lines[key] = [ax.axvline(e.xdata, color="g" if key == "start" else "r") for ax in axes]
        show()

    def on_key(e):
        if e.key in ("enter", "n", "q"):
            action["key"] = e.key
            plt.close(fig)

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    show()
    plt.show()

    if action["key"] == "enter":
        if len(marks) < 2 or marks["start"] >= marks["end"]:
            print(f"  {path.name}: needs a start before an end; not saved")
        else:
            out = path.parent / "Truncated"
            out.mkdir(exist_ok=True)
            d[(t >= marks["start"]) & (t <= marks["end"])].to_csv(out / path.name, index=False)
            log = out / "cuts.csv"
            pd.DataFrame([{"File": path.name, "Start_s": marks["start"], "End_s": marks["end"]}]).to_csv(
                log, mode="a", header=not log.exists(), index=False)
            print(f"  {path.name}: saved {marks['start']:.2f}-{marks['end']:.2f} s")
    return action["key"]


def main(args):
    if not args:
        from tkinter import Tk, filedialog
        Tk().withdraw()
        args = [filedialog.askdirectory(title="Select the subject's Baseline folder")]
    paths = [p for a in args if a
             for p in (sorted(Path(a).glob("*.csv")) if Path(a).is_dir() else [Path(a)])]
    for p in paths:
        if (p.parent / "Truncated" / p.name).exists():
            print(f"  {p.name}: already cut, skipped")
        elif cut(p) == "q":
            break


if __name__ == "__main__":
    main(sys.argv[1:])
