#!/usr/bin/env python3
"""
Comparison of the measured temperature profile on the well axis with the
heating simulations (sealed and open top).

Experiment
    A folder (default: Temperature_Profiles_CSV next to this script) with one
    CSV file per frame, named like
        Tprofile_center_frame_00001_t0000p00s_....csv   (t = 0.00 s)
        Tprofile_center_frame_00002_t0001p00s_....csv   (t = 1.00 s)
    The time is read from the "t<seconds>p<hundredths>s" part of the name.
    Columns: y_mm (height above the inner well bottom, upward) and
    temperature_K; other columns are ignored. Rows with NaN are skipped.
    Experiment time 0 s is the start of the heater ramp of the simulation.

Simulation
    The temperature in the cell column on the well axis is used, at every
    written time that has an experiment frame within --max-dt seconds.
    For a cell-by-cell comparison the experiment points are averaged over the
    height of each simulation cell.

Usage (from this folder):
    python3 compare_experiment.py
    python3 compare_experiment.py --exp Temperature_Profiles_CSV --cases case case_open \\
        --labels sealed open --out results_experiment
    python3 compare_experiment.py --no-gif          # skip the animation (faster)
    python3 compare_experiment.py --y-offset -0.2   # shift the measured heights [mm]

Output in results_experiment/ :
    profiles_snapshots.png      T(height) on the axis, experiment vs simulations,
                                at several times (--snap-times)
    profiles.gif                the same, animated over all compared times
    error_vs_time.png           mean difference (simulation - experiment) and RMS
                                difference vs time, in the water and in the gas
    point_temperatures.png      temperature vs time at a few heights
                                (bottom, mid-water, below the surface, gas)
    profiles_compared.csv       per case, time and cell: height, T_exp, T_sim, difference
    errors_vs_time.csv          the error measures of error_vs_time.png
    point_temperatures.csv      the values of point_temperatures.png
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
from matplotlib.animation import PillowWriter         # noqa: E402

from postprocess_heating import Mesh, read_field, time_dirs  # noqa: E402

HERE = Path(__file__).resolve().parent
C2K = 273.15
COLORS = ["tab:red", "tab:blue", "tab:green", "tab:purple"]
TIME_RE = re.compile(r"_t(\d+)p(\d+)s")


# --------------------------------------------------------------------------- #
# Input
# --------------------------------------------------------------------------- #
def read_info(case):
    """caseInfo.txt (portable copy) or caseInfo.json (original set-up)."""
    if (case / "caseInfo.txt").is_file():
        from case_info import read_case_info
        return read_case_info(case)
    if (case / "caseInfo.json").is_file():
        with open(case / "caseInfo.json") as f:
            return json.load(f)
    raise FileNotFoundError("no caseInfo.txt in %s" % case)


def read_experiment(folder, y_offset=0.0):
    """-> sorted times [s], list of (y [mm], T [K]) arrays without NaN."""
    files = sorted(folder.glob("Tprofile_center_frame_*.csv"))
    if not files:
        sys.exit("no Tprofile_center_frame_*.csv files in %s" % folder)
    frames = []
    for f in files:
        m = TIME_RE.search(f.name)
        if not m:
            print("  skipped (no time in the name): %s" % f.name)
            continue
        t = int(m.group(1)) + int(m.group(2)) / 10 ** len(m.group(2))
        with open(f, newline="") as fh:
            rows = list(csv.reader(fh))
        head = [h.strip() for h in rows[0]]
        iy, it = head.index("y_mm"), head.index("temperature_K")
        y, T = [], []
        for r in rows[1:]:
            try:
                yv, tv = float(r[iy]), float(r[it])
            except (ValueError, IndexError):
                continue
            if np.isfinite(yv) and np.isfinite(tv):
                y.append(yv + y_offset)
                T.append(tv)
        y, T = np.array(y), np.array(T)
        order = np.argsort(y)
        frames.append((t, y[order], T[order]))
    frames.sort(key=lambda x: x[0])
    times = np.array([f[0] for f in frames])
    print("experiment: %d frames, t = %g ... %g s, %d valid points in the first frame, "
          "height %.2f ... %.2f mm"
          % (len(frames), times[0], times[-1], len(frames[0][1]),
             frames[0][1].min(), frames[0][1].max()))
    return times, [(f[1], f[2]) for f in frames]


def read_case(case, label):
    info = read_info(case)
    mesh = Mesh(info)
    n = mesh.n_cells
    out = dict(label=label, info=info, mesh=mesh, times=[], T=[], level=[])
    for t, d in time_dirs(case):
        T = mesh.to_grid(read_field(d / "T", n))
        al = np.clip(mesh.to_grid(read_field(d / "alpha.liquid", n)), 0, 1)
        out["times"].append(t)
        out["T"].append(T[0, :])                                  # axis column
        out["level"].append(np.sum(al[0, :] * mesh.dz))          # water height on the axis
    out["times"] = np.array(out["times"])
    out["T"] = np.array(out["T"])
    out["level"] = np.array(out["level"])
    out["zc"] = mesh.zc * 1e3
    out["zf"] = mesh.zf * 1e3
    print("%s (%s): %d time directories, t = %g ... %g s"
          % (label, case, len(out["times"]), out["times"][0], out["times"][-1]))
    return out


# --------------------------------------------------------------------------- #
# Comparison
# --------------------------------------------------------------------------- #
def cell_average(y, T, zf):
    """Mean of the measured points in every cell [zf[k], zf[k+1]); NaN if empty."""
    idx = np.searchsorted(zf, y, side="right") - 1
    ok = (idx >= 0) & (idx < len(zf) - 1)
    s = np.bincount(idx[ok], weights=T[ok], minlength=len(zf) - 1)
    c = np.bincount(idx[ok], minlength=len(zf) - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(c > 0, s / np.maximum(c, 1), np.nan)


def point_value(y, T, z, half_width):
    sel = np.abs(y - z) <= half_width
    return T[sel].mean() if sel.any() else np.nan


def compare(sim, exp_t, exp_frames, max_dt):
    """Matched simulation times with cell-averaged experiment and errors."""
    res = dict(times=[], i_exp=[], T_exp=[], T_sim=[], water={}, gas={})
    for key in ("water", "gas"):
        res[key] = dict(bias=[], rms=[], n=[])
    for i, t in enumerate(sim["times"]):
        j = int(np.argmin(np.abs(exp_t - t)))
        if abs(exp_t[j] - t) > max_dt:
            continue
        y, T = exp_frames[j]
        te = cell_average(y, T, sim["zf"])
        ts = sim["T"][i]
        res["times"].append(t)
        res["i_exp"].append(j)
        res["T_exp"].append(te)
        res["T_sim"].append(ts)
        water = sim["zc"] < sim["level"][i] * 1e3
        for key, sel in (("water", water), ("gas", ~water)):
            d = (ts - te)[sel & np.isfinite(te)]
            res[key]["bias"].append(d.mean() if d.size else np.nan)
            res[key]["rms"].append(np.sqrt(np.mean(d ** 2)) if d.size else np.nan)
            res[key]["n"].append(d.size)
    for k in ("times", "i_exp"):
        res[k] = np.array(res[k])
    res["T_exp"] = np.array(res["T_exp"])
    res["T_sim"] = np.array(res["T_sim"])
    for key in ("water", "gas"):
        for m in res[key]:
            res[key][m] = np.array(res[key][m])
    return res


def probe_heights(info):
    """Heights [mm] of the point-temperature plot."""
    fill = info["fill_height"] * 1e3
    h = info["well_height"] * 1e3
    return [("bottom (0.5 mm)", 0.5),
            ("mid-water (%.2f mm)" % (0.5 * fill), 0.5 * fill),
            ("below the surface (%.2f mm)" % (fill - 0.5), fill - 0.5),
            ("gas, mid (%.2f mm)" % (0.5 * (fill + h)), 0.5 * (fill + h))]


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def draw_profiles(ax, t, exp_y, exp_T, sims, h_mm, t_range):
    ax.plot(exp_T - C2K, exp_y, color="0.65", lw=0.6, label="experiment, all pixels")
    zf = sims[0]["zf"]
    te = cell_average(exp_y, exp_T, zf)
    ax.plot(te - C2K, 0.5 * (zf[1:] + zf[:-1]), "k.", ms=3,
            label="experiment, cell mean (t = %.0f s)" % t)
    for c, sim in zip(COLORS, sims):
        i = int(np.argmin(np.abs(sim["times"] - t)))
        ax.plot(sim["T"][i] - C2K, sim["zc"], color=c, lw=1.6,
                label="%s (t = %.0f s)" % (sim["label"], sim["times"][i]))
        ax.axhline(sim["level"][i] * 1e3, color=c, ls=":", lw=0.8)
    ax.axhline(h_mm, color="gray", lw=0.8)
    ax.set_ylim(0, max(h_mm, exp_y.max() if exp_y.size else h_mm) * 1.02)
    ax.set_xlim(*t_range)
    ax.set_xlabel("temperature [degC]")
    ax.set_ylabel("height above the bottom [mm]")
    ax.grid(alpha=0.3)


def nearest_times(available, wanted):
    out = []
    for w in wanted:
        t = available[int(np.argmin(np.abs(available - w)))]
        if t not in out:
            out.append(t)
    return out


def plot_snapshots(exp_t, exp_frames, sims, h_mm, t_range, snap, path):
    times = nearest_times(sims[0]["times"][sims[0]["times"] <= exp_t[-1] + 0.5], snap)
    n = len(times)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 4.2 * rows), squeeze=False,
                             sharey=True)
    for ax, t in zip(axes.flat, times):
        j = int(np.argmin(np.abs(exp_t - t)))
        y, T = exp_frames[j]
        draw_profiles(ax, t, y, T, sims, h_mm, t_range)
        ax.set_title("t = %.0f s" % t, fontsize=10)
        ax.legend(fontsize=6, loc="upper right")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle("Temperature on the well axis: experiment vs simulation "
                 "(dotted: simulated water surface, gray: well top)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def animate(exp_t, exp_frames, sims, results, h_mm, t_range, path, fps):
    base = results[0]
    fig = plt.figure(figsize=(11, 5.5))
    ax_p = fig.add_axes([0.07, 0.11, 0.36, 0.78])
    ax_e = fig.add_axes([0.53, 0.11, 0.44, 0.78])
    writer = PillowWriter(fps=fps)
    with writer.saving(fig, str(path), dpi=90):
        for k, t in enumerate(base["times"]):
            ax_p.clear()
            ax_e.clear()
            y, T = exp_frames[base["i_exp"][k]]
            draw_profiles(ax_p, t, y, T, sims, h_mm, t_range)
            ax_p.legend(fontsize=7, loc="upper right")
            for c, sim, res in zip(COLORS, sims, results):
                ax_e.plot(res["times"], res["water"]["rms"], color=c,
                          label="%s, water (RMS)" % sim["label"])
                ax_e.plot(res["times"], res["gas"]["rms"], color=c, ls="--",
                          label="%s, gas (RMS)" % sim["label"])
            ax_e.axvline(t, color="k", lw=0.8)
            ax_e.set_xlabel("time [s]")
            ax_e.set_ylabel("RMS difference simulation - experiment [K]")
            ax_e.grid(alpha=0.3)
            ax_e.legend(fontsize=7, loc="upper left")
            fig.suptitle("Temperature on the well axis   |   t = %3.0f s" % t, fontsize=12)
            writer.grab_frame()
        for _ in range(fps):
            writer.grab_frame()
    plt.close(fig)


def plot_errors(sims, results, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for c, sim, res in zip(COLORS, sims, results):
        for key, ls in (("water", "-"), ("gas", "--")):
            a1.plot(res["times"], res[key]["bias"], color=c, ls=ls,
                    label="%s, %s" % (sim["label"], key))
            a2.plot(res["times"], res[key]["rms"], color=c, ls=ls,
                    label="%s, %s" % (sim["label"], key))
    a1.axhline(0, color="k", lw=0.6)
    a1.set_ylabel("mean difference simulation - experiment [K]")
    a2.set_ylabel("RMS difference simulation - experiment [K]")
    for a in (a1, a2):
        a.set_xlabel("time [s]")
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.suptitle("Axis temperature profile: difference to the experiment "
                 "(water / gas split at the simulated water surface)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def point_series(exp_t, exp_frames, sims, probes, half_width):
    """{probe label: (T_exp over exp_t, [T_sim over sim times per case])}"""
    out = {}
    for name, z in probes:
        te = np.array([point_value(y, T, z, half_width) for y, T in exp_frames])
        ts = [np.array([np.interp(z, s["zc"], prof) for prof in s["T"]]) for s in sims]
        out[name] = (z, te, ts)
    return out


def plot_points(exp_t, sims, series, path):
    n = len(series)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.2), squeeze=False)
    for ax, (name, (z, te, ts)) in zip(axes.flat, series.items()):
        ax.plot(exp_t, te - C2K, color="k", lw=1.0, label="experiment")
        for c, sim, T in zip(COLORS, sims, ts):
            ax.plot(sim["times"], T - C2K, color=c, lw=1.5, label=sim["label"])
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("time [s]")
        ax.set_ylabel("temperature [degC]")
        ax.set_xlim(0, exp_t[-1])
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Temperature on the well axis at fixed heights", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# CSV output
# --------------------------------------------------------------------------- #
def write_csvs(out, sims, results, exp_t, series):
    with open(out / "profiles_compared.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "time_s", "height_mm", "in_water", "T_exp_K", "T_sim_K", "diff_K"])
        for sim, res in zip(sims, results):
            for k, t in enumerate(res["times"]):
                i = int(np.argmin(np.abs(sim["times"] - t)))
                lev = sim["level"][i] * 1e3
                for z, te, ts in zip(sim["zc"], res["T_exp"][k], res["T_sim"][k]):
                    w.writerow([sim["label"], "%g" % t, "%.4f" % z, int(z < lev),
                                "%.3f" % te if np.isfinite(te) else "",
                                "%.3f" % ts,
                                "%.3f" % (ts - te) if np.isfinite(te) else ""])
    with open(out / "errors_vs_time.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "time_s", "water_mean_diff_K", "water_rms_K", "water_cells",
                    "gas_mean_diff_K", "gas_rms_K", "gas_cells"])
        for sim, res in zip(sims, results):
            for k, t in enumerate(res["times"]):
                w.writerow([sim["label"], "%g" % t]
                           + ["%.3f" % res["water"]["bias"][k], "%.3f" % res["water"]["rms"][k],
                              res["water"]["n"][k],
                              "%.3f" % res["gas"]["bias"][k], "%.3f" % res["gas"]["rms"][k],
                              res["gas"]["n"][k]])
    with open(out / "point_temperatures.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source", "probe", "height_mm", "time_s", "T_K"])
        for name, (z, te, ts) in series.items():
            for t, v in zip(exp_t, te):
                w.writerow(["experiment", name, "%.3f" % z, "%g" % t,
                            "%.3f" % v if np.isfinite(v) else ""])
            for sim, T in zip(sims, ts):
                for t, v in zip(sim["times"], T):
                    w.writerow([sim["label"], name, "%.3f" % z, "%g" % t, "%.3f" % v])


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", type=Path, default=HERE / "Temperature_Profiles_CSV",
                    help="folder with the Tprofile_center_frame_*.csv files")
    ap.add_argument("--cases", type=Path, nargs="+",
                    default=[HERE / "case", HERE / "case_open"])
    ap.add_argument("--labels", nargs="+", default=None,
                    help="names of the cases in the plots (default: sealed open)")
    ap.add_argument("--out", type=Path, default=HERE / "results_experiment")
    ap.add_argument("--snap-times", type=float, nargs="+",
                    default=[0, 60, 120, 180, 240, 300, 360, 419],
                    help="times of the snapshot figure [s] (nearest written time is used)")
    ap.add_argument("--y-offset", type=float, default=0.0,
                    help="added to the measured heights y_mm [mm]")
    ap.add_argument("--max-dt", type=float, default=0.5,
                    help="largest time difference experiment/simulation that is compared [s]")
    ap.add_argument("--probe-width", type=float, default=0.15,
                    help="half height of the window averaged for the point temperatures [mm]")
    ap.add_argument("--no-gif", action="store_true", help="skip the animated GIF")
    ap.add_argument("--fps", type=int, default=8)
    args = ap.parse_args()

    labels = args.labels
    if labels is None:
        default = {"case": "sealed", "case_open": "open"}
        labels = [default.get(c.resolve().name, c.resolve().name) for c in args.cases]
    if len(labels) != len(args.cases):
        sys.exit("--labels needs one name per case")

    exp_t, exp_frames = read_experiment(args.exp, args.y_offset)
    sims = []
    for case, label in zip(args.cases, labels):
        if not case.is_dir():
            print("  %s not found - skipped" % case)
            continue
        sims.append(read_case(case, label))
    if not sims:
        sys.exit("no simulation case found")

    h_mm = sims[0]["info"]["well_height"] * 1e3
    all_T = np.concatenate([T for _, T in exp_frames] + [s["T"].ravel() for s in sims]) - C2K
    t_range = (np.floor(all_T.min()) - 0.5, np.ceil(all_T.max()) + 0.5)

    results = [compare(s, exp_t, exp_frames, args.max_dt) for s in sims]
    for sim, res in zip(sims, results):
        if len(res["times"]) == 0:
            sys.exit("%s: no simulation time matches an experiment frame" % sim["label"])
        print("%s: %d times compared; at t = %g s RMS water %.2f K, gas %.2f K; "
              "mean (sim - exp) water %+.2f K, gas %+.2f K"
              % (sim["label"], len(res["times"]), res["times"][-1],
                 res["water"]["rms"][-1], res["gas"]["rms"][-1],
                 res["water"]["bias"][-1], res["gas"]["bias"][-1]))

    args.out.mkdir(parents=True, exist_ok=True)
    plot_snapshots(exp_t, exp_frames, sims, h_mm, t_range, args.snap_times,
                   args.out / "profiles_snapshots.png")
    plot_errors(sims, results, args.out / "error_vs_time.png")
    series = point_series(exp_t, exp_frames, sims, probe_heights(sims[0]["info"]),
                          args.probe_width)
    plot_points(exp_t, sims, series, args.out / "point_temperatures.png")
    write_csvs(args.out, sims, results, exp_t, series)
    if not args.no_gif:
        print("writing the GIF ...")
        animate(exp_t, exp_frames, sims, results, h_mm, t_range,
                args.out / "profiles.gif", args.fps)
    print("Figures and CSV written to %s" % args.out)


if __name__ == "__main__":
    main()
