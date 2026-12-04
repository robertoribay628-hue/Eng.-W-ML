"""
plot_vae_pt_evolution.py - look at pressure and temperature (and all other channels) in the RDE .npz, for randomly
chosen VAE (synthetic) cases AND for OpenFOAM (real) cases, to see whether the data are off everywhere or only in the VAE part.

Command line:
    python plot_vae_pt_evolution.py rde_full_dataset_72cases.npz --csv RDE_hybrid_dataset_v9.csv
        5 random VAE cases (p, T)  +  2 random OpenFOAM cases (p, T)  +  all six channels for 2 OpenFOAM and 2 VAE cases
    options:  --n 5 (VAE cases)   --real 2 (OpenFOAM cases; 0 = skip that section)   --seed 3   --out prefix   --show
In Jupyter:
    from plot_vae_pt_evolution import plot_vae_pt_evolution, plot_real_vs_vae
    plot_vae_pt_evolution("rde_full_dataset_72cases.npz", n_cases=5, show=True)
    plot_real_vs_vae("rde_full_dataset_72cases.npz", n_real=2, n_vae=2, csv_path="RDE_hybrid_dataset_v9.csv", show=True)

Figures written as PNG (prefix.png names printed at the end):
  <prefix>_timeseries.png      p and T vs time: spatial mean (line) and spatial min-max (band), own y-axis per panel
  <prefix>_maps_p.png / _maps_T.png   the full 150 x 300 fields at four snapshots (one colour scale per row)
  real_vs_vae_channels.png     all six channels vs time, OpenFOAM cases (blue) beside VAE cases (orange)
  real_vs_vae_real_*.png       the same p / T figures for the OpenFOAM cases, with the CSV's own maxima overlaid if --csv is given
Values are plotted exactly as stored (no normalisation). Needs numpy and matplotlib (+ pandas only for --csv).
The file must hold a 5-D 'fields' array (cases, time, channel, H, W) with channels p, T, Ux, Uy, Y_H2, Y_O2.
"""
import argparse
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

CHANNELS = ["p", "T", "Ux", "Uy", "Y_H2", "Y_O2"]
LABEL = {"p": "pressure [Pa]", "T": "temperature [K]", "Ux": "Ux [m/s]", "Uy": "Uy [m/s]", "Y_H2": "Y_H2 [-]", "Y_O2": "Y_O2 [-]"}
DT_US = 50.0                       # snapshot spacing in microseconds (0.05 ms, 20 snapshots up to 1 ms)
BLUE, ORANGE, GREY = "#2a6fbb", "#d55e00", "#8a8a8a"
_fmt = FuncFormatter(lambda v, _: f"{v:.4g}")


# ------------------------------------------------------------------ helpers
def _open(path):
    z = np.load(path, allow_pickle=False)
    F = z["fields"]
    if F.ndim != 5:
        raise ValueError(f"'fields' should be 5-D, got shape {F.shape}")
    if F.shape[2] == 6:                                  # (case, time, channel, H, W)
        get = lambda i, c: F[i, :, c]
    elif F.shape[-1] == 6:                               # (case, time, H, W, channel)
        get = lambda i, c: F[i, ..., c]
    else:
        raise ValueError(f"cannot find the length-6 channel axis in {F.shape}")
    n = F.shape[0]
    if "is_synthetic" in z.files:
        syn = z["is_synthetic"].astype(bool)
    else:
        print("NOTE: no 'is_synthetic' key; assuming the first 12 cases are real and the rest synthetic.")
        syn = np.arange(n) >= 12
    return F, get, syn


def _series(a):
    """(T, H, W) -> per-snapshot spatial min, mean, max."""
    f = np.asarray(a, dtype=np.float64).reshape(a.shape[0], -1)
    return f.min(1), f.mean(1), f.max(1)


def _seed_rng(seed):
    if seed is None:
        seed = int(np.random.SeedSequence().entropy % (2 ** 31))
    return seed, np.random.default_rng(seed)


def _names(idx_pool, chosen, kind):
    return [f"{kind} {int(np.flatnonzero(idx_pool == i)[0]) + 1} (file index {i})" for i in chosen]


def _note_flat(ax, lo, mean, hi):
    if np.all(hi - lo <= 1e-9 * np.maximum(np.abs(hi), 1e-300)):
        ax.text(0.5, 0.36, "uniform in space at every snapshot", transform=ax.transAxes, ha="center", fontsize=8, color=GREY)
    if np.ptp(mean) <= 1e-9 * max(abs(mean).max(), 1e-300):
        ax.text(0.5, 0.62, "constant in time", transform=ax.transAxes, ha="center", fontsize=8, color=GREY)


def _read_csv(csv_path, n_real):
    """CSV spatial maxima per snapshot for the real cases, in CSV order (RDE_01, RDE_02, ...)."""
    import pandas as pd
    df = pd.read_csv(csv_path)
    cases = list(pd.unique(df["case"]))
    if len(cases) != n_real:
        print(f"NOTE: the CSV has {len(cases)} cases but the .npz has {n_real} real ones; the CSV overlay is skipped.")
        return None
    out = {}
    for k, c in enumerate(cases):
        d = df[df["case"] == c].sort_values("time")
        out[k] = dict(name=c, p_max=d["p_max"].to_numpy(float), T_max=d["T_max"].to_numpy(float))
    return out


def _ts_figure(get, chosen, names, color, title, out, t_us, csv_rows=None):
    n = len(chosen)
    fig, axes = plt.subplots(2, n, figsize=(max(3.4 * n, 6.4), 5.6), sharex=True, constrained_layout=True, squeeze=False)
    for col, (i, nm) in enumerate(zip(chosen, names)):
        for row, v in enumerate(("p", "T")):
            ax = axes[row, col]; lo, mean, hi = _series(get(i, CHANNELS.index(v)))
            ax.fill_between(t_us, lo, hi, color=color, alpha=0.18, lw=0, label="spatial min to max")
            ax.plot(t_us, mean, color=color, lw=1.8, marker="o", ms=3, label="spatial mean")
            if csv_rows is not None and col in csv_rows:
                ax.plot(t_us, csv_rows[col][f"{v}_max"], ls="none", marker="x", ms=5, color="black", label="CSV spatial maximum")
            ax.yaxis.set_major_formatter(_fmt); ax.spines[["top", "right"]].set_visible(False)
            _note_flat(ax, lo, mean, hi)
            if col == 0: ax.set_ylabel(LABEL[v])
            if row == 0: ax.set_title(nm, fontsize=9)
            if row == 1: ax.set_xlabel("time [µs]")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle(title); fig.savefig(out, dpi=150)
    return fig


def _map_figures(get, chosen, names, snapshots, t_us, prefix, what):
    figs = []
    for v in ("p", "T"):
        c = CHANNELS.index(v)
        fig, axes = plt.subplots(len(chosen), len(snapshots), figsize=(3.3 * len(snapshots) + 1.2, 1.9 * len(chosen) + 0.6), constrained_layout=True, squeeze=False)
        for r, (i, nm) in enumerate(zip(chosen, names)):
            sub = np.asarray(get(i, c)[snapshots], dtype=np.float64)
            vmin, vmax = sub.min(), sub.max()
            flat = vmax - vmin <= 1e-9 * max(abs(vmax), abs(vmin), 1e-300)
            if flat:                                                             # perfectly flat: widen so the colour bar is valid
                vmin, vmax = vmin - 0.5 * abs(vmin) - 1e-300, vmax + 0.5 * abs(vmax) + 1e-300
            for k, s in enumerate(snapshots):
                ax = axes[r, k]
                im = ax.imshow(sub[k], origin="lower", cmap="viridis", vmin=vmin, vmax=vmax, aspect="equal", interpolation="nearest")
                ax.set_xticks([]); ax.set_yticks([])
                if flat: ax.text(0.5, 0.5, "uniform field", transform=ax.transAxes, ha="center", va="center", fontsize=9, color="white")
                if r == 0: ax.set_title(f"t = {t_us[s]:.0f} µs", fontsize=9)
                if k == 0: ax.set_ylabel(nm.replace(" (file", "\n(file"), fontsize=8)
            cb = fig.colorbar(im, ax=axes[r, :], shrink=0.9, pad=0.01, format=_fmt); cb.ax.tick_params(labelsize=7)
        fig.suptitle(f"{what}: {LABEL[v]}, full 150 x 300 field (one colour scale per row; x to the right, y up)")
        fig.savefig(f"{prefix}_maps_{v}.png", dpi=150); figs.append(fig)
    return figs


# ------------------------------------------------------------------ public: VAE cases (and, optionally, OpenFOAM cases)
def plot_vae_pt_evolution(path, n_cases=5, seed=None, snapshots=(0, 6, 13, 19), out_prefix="vae_pt", show=False):
    F, get, syn = _open(path)
    syn_idx, real_idx = np.flatnonzero(syn), np.flatnonzero(~syn)
    if len(syn_idx) < n_cases:
        raise ValueError(f"only {len(syn_idx)} synthetic cases in the file")
    seed, rng = _seed_rng(seed)
    chosen = np.sort(rng.choice(syn_idx, size=n_cases, replace=False))
    names = _names(syn_idx, chosen, "VAE case")
    print(f"{path}: {len(real_idx)} real + {len(syn_idx)} synthetic cases. Random seed {seed} (pass seed={seed} to repeat this choice).")
    print("Chosen:", ", ".join(names), "\n")
    t_us = DT_US * (np.arange(F.shape[1]) + 1)
    snapshots = [s for s in snapshots if s < F.shape[1]]

    S = {(i, v): _series(get(i, CHANNELS.index(v))) for i in chosen for v in ("p", "T")}
    print(f"{'case':<34}{'p min':>12}{'p max':>12}{'p mean(t0)':>13}{'p mean(last)':>14}{'T min':>12}{'T max':>12}{'T mean(t0)':>13}{'T mean(last)':>14}")
    for i, nm in zip(chosen, names):
        p, T_ = S[(i, "p")], S[(i, "T")]
        print(f"{nm:<34}{p[0].min():>12.4g}{p[2].max():>12.4g}{p[1][0]:>13.4g}{p[1][-1]:>14.4g}{T_[0].min():>12.4g}{T_[2].max():>12.4g}{T_[1][0]:>13.4g}{T_[1][-1]:>14.4g}")
    if len(real_idx):
        r = real_idx[0]; pr, Tr = _series(get(r, 0)), _series(get(r, 1))
        print(f"\nFor context, real case (file index {r}): p {pr[0].min():.4g} to {pr[2].max():.4g} Pa, T {Tr[0].min():.4g} to {Tr[2].max():.4g} K.")
        syn_pmax = np.median([S[(i, 'p')][2].max() for i in chosen])
        if syn_pmax < 1e-3 * pr[2].max():
            print(f"NOTE: the synthetic pressures here (median peak {syn_pmax:.3g} Pa) are about {pr[2].max() / max(syn_pmax, 1e-300):.1g} times smaller than the real case's. "
                  "They are plotted as stored; they are not in physical units, so read the axes, not the colours.")

    figs = [_ts_figure(get, chosen, names, BLUE, "Pressure and temperature vs time, random VAE cases (each panel has its own y-axis; values as stored)",
                       f"{out_prefix}_timeseries.png", t_us)]
    figs += _map_figures(get, chosen, names, snapshots, t_us, out_prefix, "VAE cases")
    print(f"\nSaved {out_prefix}_timeseries.png, {out_prefix}_maps_p.png, {out_prefix}_maps_T.png")
    if show:
        plt.show()
    return figs, chosen


# ------------------------------------------------------------------ public: OpenFOAM cases next to VAE cases, all channels
def plot_real_vs_vae(path, n_real=2, n_vae=2, seed=None, csv_path=None, snapshots=(0, 6, 13, 19), out_prefix="real_vs_vae", show=False):
    """Are all the stored fields off, or only the VAE ones? Shows n_real OpenFOAM and n_vae VAE cases in every channel."""
    F, get, syn = _open(path)
    syn_idx, real_idx = np.flatnonzero(syn), np.flatnonzero(~syn)
    if len(real_idx) < n_real or len(syn_idx) < n_vae:
        raise ValueError("not enough real or synthetic cases in the file")
    seed, rng = _seed_rng(seed)
    real = np.sort(rng.choice(real_idx, size=n_real, replace=False)); vae = np.sort(rng.choice(syn_idx, size=n_vae, replace=False))
    real_names = _names(real_idx, real, "OpenFOAM case"); vae_names = _names(syn_idx, vae, "VAE case")
    t_us = DT_US * (np.arange(F.shape[1]) + 1); snapshots = [s for s in snapshots if s < F.shape[1]]
    print(f"{path}: {len(real_idx)} real + {len(syn_idx)} synthetic cases. Seed {seed}.")
    print("OpenFOAM:", ", ".join(real_names)); print("VAE:     ", ", ".join(vae_names), "\n")

    # ---- per-channel ranges, real vs VAE (min / max over all space and time)
    R = {(i, c): _series(get(i, c)) for i in list(real) + list(vae) for c in range(6)}
    rng_of = lambda grp, c: (min(R[(i, c)][0].min() for i in grp), max(R[(i, c)][2].max() for i in grp))
    print(f"{'channel':<7}{'OpenFOAM min':>15}{'OpenFOAM max':>15}{'VAE min':>15}{'VAE max':>15}   verdict")
    off = []
    for c, ch in enumerate(CHANNELS):
        rlo, rhi = rng_of(real, c); vlo, vhi = rng_of(vae, c)
        rs, vs = max(abs(rlo), abs(rhi)), max(abs(vlo), abs(vhi))
        if vs < 1e-3 * rs or vs > 1e3 * rs: verdict = "VAE values differ from OpenFOAM by more than 1000x"; off.append(ch)
        elif vs < 0.1 * rs or vs > 10 * rs: verdict = "VAE values differ from OpenFOAM by more than 10x"; off.append(ch)
        else: verdict = "same order of magnitude"
        print(f"{ch:<7}{rlo:>15.4g}{rhi:>15.4g}{vlo:>15.4g}{vhi:>15.4g}   {verdict}")
    print("\nChannels where the chosen VAE cases are far from the OpenFOAM cases:", ", ".join(off) if off else "none")

    # ---- the OpenFOAM cases against the CSV (is the stored real data what the simulation statistics say?)
    csv_rows = None
    if csv_path:
        csv = _read_csv(csv_path, len(real_idx))
        if csv is not None:
            pos = {int(i): k for k, i in enumerate(real_idx)}; csv_rows = {}
            print("\nOpenFOAM cases vs the CSV (worst relative difference of the spatial maximum over the 20 snapshots), ALL real cases:")
            bad = []
            for i in real_idx:
                row = csv[pos[int(i)]]
                p_i, T_i = _series(get(i, 0))[2], _series(get(i, 1))[2]
                dp = np.abs(p_i / row["p_max"] - 1).max() * 100; dT = np.abs(T_i / row["T_max"] - 1).max() * 100
                tag = "   <-- chosen for the figures" if int(i) in set(int(j) for j in real) else ""
                print(f"  {row['name']} (file index {i}): p {dp:.3g}%   T {dT:.3g}%{tag}")
                if max(dp, dT) > 1.0: bad.append(row["name"])
            for col, i in enumerate(real):
                csv_rows[col] = csv[pos[int(i)]]
            if not bad:
                print("  -> all 12 OpenFOAM cases in the .npz match the CSV, so the real part of the file is consistent with the simulation statistics "
                      "(and the case order and channel order are right for it).")
            else:
                print(f"  -> mismatch above 1% for {bad}: the case order, the channel order or the stored values are not what the CSV describes.")

    figs = []
    # ---- OpenFOAM p / T figures (with the CSV maxima overlaid) and maps
    figs.append(_ts_figure(get, real, real_names, BLUE, "Pressure and temperature vs time, OpenFOAM cases (each panel has its own y-axis; x = CSV spatial maximum)",
                           f"{out_prefix}_real_timeseries.png", t_us, csv_rows))
    figs += _map_figures(get, real, real_names, snapshots, t_us, f"{out_prefix}_real", "OpenFOAM cases")

    # ---- all channels, real beside VAE
    cols = [(i, nm, BLUE) for i, nm in zip(real, real_names)] + [(i, nm, ORANGE) for i, nm in zip(vae, vae_names)]
    fig, axes = plt.subplots(6, len(cols), figsize=(3.3 * len(cols) + 0.8, 11), sharex=True, constrained_layout=True, squeeze=False)
    for col, (i, nm, color) in enumerate(cols):
        for row, ch in enumerate(CHANNELS):
            ax = axes[row, col]; lo, mean, hi = R[(i, row)]
            ax.fill_between(t_us, lo, hi, color=color, alpha=0.18, lw=0); ax.plot(t_us, mean, color=color, lw=1.6, marker="o", ms=2.5)
            ax.yaxis.set_major_formatter(_fmt); ax.tick_params(labelsize=7); ax.spines[["top", "right"]].set_visible(False)
            _note_flat(ax, lo, mean, hi)
            if col == 0: ax.set_ylabel(LABEL[ch], fontsize=8)
            if row == 0: ax.set_title(nm.replace(" (file", "\n(file"), fontsize=8, color=color)
            if row == 5: ax.set_xlabel("time [µs]", fontsize=8)
    fig.suptitle("All six channels vs time: OpenFOAM cases (blue) beside VAE cases (orange). Line = spatial mean, band = spatial min to max; every panel has its own y-axis")
    fig.savefig(f"{out_prefix}_channels.png", dpi=150); figs.append(fig)
    print(f"\nSaved {out_prefix}_channels.png, {out_prefix}_real_timeseries.png, {out_prefix}_real_maps_p.png, {out_prefix}_real_maps_T.png")
    if show:
        plt.show()
    return figs, real, vae


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("npz"); ap.add_argument("--n", type=int, default=5, help="number of random VAE cases for the p/T figures")
    ap.add_argument("--real", type=int, default=2, help="number of OpenFOAM cases for the real-vs-VAE section (0 = skip it)")
    ap.add_argument("--csv", default=None, help="RDE_hybrid_dataset_v9.csv: overlays the CSV maxima on the OpenFOAM cases")
    ap.add_argument("--seed", type=int, default=None, help="fix the random choice"); ap.add_argument("--out", default="vae_pt", help="output file prefix")
    ap.add_argument("--show", action="store_true", help="also open the figures in a window")
    a = ap.parse_args()
    if not a.show: matplotlib.use("Agg")
    plot_vae_pt_evolution(a.npz, a.n, a.seed, out_prefix=a.out, show=a.show)
    if a.real > 0:
        print("\n" + "=" * 100 + "\n")
        plot_real_vs_vae(a.npz, a.real, 2, a.seed, a.csv, out_prefix=a.out.replace("vae_pt", "real_vs_vae") if a.out == "vae_pt" else a.out + "_real_vs_vae", show=a.show)
