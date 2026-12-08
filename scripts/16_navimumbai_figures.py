"""Two Reddit figures for the 6 Navi Mumbai monitors, from pm25_clean.parquet.

reports/figures/navimumbai_hours.png (1600x900): heatmap of median PM2.5 by
hour of day (IST) over all available days, worst and cleanest hour marked.

reports/figures/navimumbai_diurnal.png (1080x1350): dark line chart of winter
(Nov-Feb) hourly medians. Callout text is built from the numbers and asserted,
so a data refresh cannot leave a stale claim.

Prints the numbers behind both so the images can be checked.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.patheffects import withStroke
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parent.parent
CLEAN_PATH = ROOT / "data" / "processed" / "pm25_clean.parquet"
FIG_DIR = ROOT / "reports" / "figures"
HOURS_PATH = FIG_DIR / "navimumbai_hours.png"
DIURNAL_PATH = FIG_DIR / "navimumbai_diurnal.png"
TZ = "Asia/Kolkata"
WINTER = {11, 12, 1, 2}
WHO_24H = 15

# site in the data -> (heatmap row label, diurnal line label)
STATIONS = {
    "Kopripada-Vashi, Navi Mumbai": ("Kopripada-Vashi", "Vashi"),
    "CBD Belapur, Belapur": ("CBD Belapur", "CBD Belapur"),
    "Sanpada, Navi Mumbai": ("Sanpada", "Sanpada"),
    "Mahape, Navi Mumbai": ("Mahape", "Mahape"),
    "Sector-2E Kalamboli, Navi Mumbai": ("Sector-2E Kalamboli", "Kalamboli"),
    "Tondare-Taloja, Navi Mumbai": ("Tondare-Taloja", "Taloja"),
}


def hour_name(h):
    return {0: "midnight", 12: "noon"}.get(h, f"{h % 12} {'am' if h < 12 else 'pm'}")


def clock(h):
    """Axis-style hour: 0 -> "12 am", 12 -> "noon"."""
    return "noon" if h == 12 else f"{h % 12 or 12} {'am' if h < 12 else 'pm'}"


def window(h):
    """Hours h and h+1 -> "7-9 am", "11 am-1 pm", "10 pm-midnight"."""
    a, b = h % 24, (h + 2) % 24
    if a not in (0, 12) and b not in (0, 12) and (a < 12) == (b < 12):
        return f"{a % 12}-{hour_name(b)}"
    return f"{hour_name(a)}-{hour_name(b)}"


def windows(row):
    """(worst, best) start hour of a 2-hour window, wrapping past midnight."""
    pair = row + np.roll(row, -1)
    return int(np.argmax(pair)), int(np.argmin(pair))


def medians(months=None, label=0):
    """Median PM2.5 by IST hour, one row per station, rows in STATIONS order."""
    c = pd.read_parquet(CLEAN_PATH)
    c = c[c["site"].isin(STATIONS)]
    missing = set(STATIONS) - set(c["site"])
    if missing:
        sys.exit(f"sites not in {CLEAN_PATH.name}: {sorted(missing)}")
    ist = c["timestamp"].dt.tz_convert(TZ)
    if months:
        keep = ist.dt.month.isin(months)
        c, ist = c[keep], ist[keep]
    m = (c.assign(hour=ist.dt.hour).groupby(["site", "hour"])["value"].median()
         .unstack().reindex(list(STATIONS))
         .rename(index={s: names[label] for s, names in STATIONS.items()}))
    if m.shape != (6, 24) or m.isna().any().any():
        sys.exit("some station is missing an hour of day")
    return m, ist.min(), ist.max()


# ---------------------------------------------------------------- heatmap

H_INK, H_SOFT, H_FAINT, H_BG = "#0b0b0b", "#52514e", "#8c8a84", "#fcfcfb"
H_CMAP = LinearSegmentedColormap.from_list(
    "clean_dirty", ["#1a9850", "#a6d96a", "#fee08b", "#f46d43", "#a50026", "#5c0011"])


def draw_hours(m, start, end):
    m = m.loc[m.mean(axis=1).sort_values(ascending=False).index]  # dirtiest row on top
    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor=H_BG)
    ax = fig.add_axes([0.175, 0.20, 0.70, 0.56])
    cax = fig.add_axes([0.895, 0.20, 0.018, 0.56])

    v = m.to_numpy()
    im = ax.imshow(v, cmap=H_CMAP, aspect="auto", vmin=np.floor(v.min() / 5) * 5,
                   vmax=np.ceil(v.max() / 5) * 5)
    for r in range(v.shape[0]):
        for h in range(24):
            # dark text on light cells, white on dark ones
            rgb = np.array(H_CMAP(im.norm(v[r, h]))[:3])
            light = rgb @ [0.2126, 0.7152, 0.0722] > 0.5
            ax.text(h, r, f"{v[r, h]:.0f}", ha="center", va="center", fontsize=15,
                    color=H_INK if light else "white")
        worst, best = int(np.argmax(v[r])), int(np.argmin(v[r]))
        ax.add_patch(Rectangle((worst - .5, r - .5), 1, 1, fill=False, ec=H_INK, lw=4, zorder=3))
        ax.add_patch(Rectangle((best - .5, r - .5), 1, 1, fill=False, ec=H_INK, lw=3,
                               ls=(0, (2, 1.5)), zorder=3))
        ax.text(worst, r - .5, "▲", ha="center", va="center", fontsize=13, color=H_INK, zorder=4)
        ax.text(best, r + .5, "▼", ha="center", va="center", fontsize=13, color=H_INK, zorder=4)

    ax.set_yticks(range(len(m)), m.index, fontsize=19, color=H_INK)
    ticks = list(range(0, 24, 3))
    ax.set_xticks(ticks, [clock(h) for h in ticks], fontsize=17, color=H_SOFT)
    ax.tick_params(length=0, pad=8)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-.5, 24), minor=True)
    ax.set_yticks(np.arange(-.5, len(m)), minor=True)
    ax.grid(which="minor", color=H_BG, linewidth=2)  # 2px gap between cells

    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=15, colors=H_SOFT, length=0)
    cb.set_label("Typical PM2.5 (µg/m³)", fontsize=17, color=H_INK, labelpad=12)

    fig.text(0.03, 0.95, "When is the air worst in Navi Mumbai?", fontsize=40,
             fontweight="bold", color=H_INK, va="top")
    fig.text(0.03, 0.865, "Typical PM2.5 by hour of day, 6 government monitors (CPCB/MPCB)",
             fontsize=22, color=H_SOFT, va="top")
    fig.text(0.175, 0.105, "▲ solid box = worst hour      ▼ dashed box = cleanest hour"
             "      Each cell is the median for that hour (IST)",
             fontsize=15, color=H_SOFT, va="top")
    fig.text(0.03, 0.035, f"Hourly data {start:%d %b %Y} – {end:%d %b %Y}",
             fontsize=13, color=H_FAINT)
    fig.text(0.97, 0.035, "mumbai-air-quality.streamlit.app", fontsize=13,
             color=H_FAINT, ha="right")
    fig.savefig(HOURS_PATH, facecolor=H_BG)
    plt.close(fig)


# ---------------------------------------------------------- diurnal lines

BG, INK, INK_SOFT, INK_FAINT, GRID = "#141413", "#f0efec", "#c3c2b7", "#8c8a84", "#2c2c2a"
# dataviz dark categorical slots 1-5 and 7; validated as a set on the dark
# surface (worst adjacent CVD dE 8.4); direct labels are the secondary encoding.
COLOURS = {"Sanpada": "#3987e5", "CBD Belapur": "#d95926", "Taloja": "#199e70",
           "Kalamboli": "#c98500", "Vashi": "#d55181", "Mahape": "#9085e9"}
BANDS = [  # (start, end, colour, alpha, label)
    (0, 6, "#3a5bd9", 0.16, "night"), (21, 24, "#3a5bd9", 0.16, None),
    (7, 10, "#f08a24", 0.16, "morning\nrush"), (12, 17, "#f5df6b", 0.10, "afternoon"),
    (18, 21, "#f08a24", 0.16, "evening\nrush"),
]


def spread_labels(ys, gap):
    """Nudge label heights apart by at least `gap`, keeping their order."""
    order = np.argsort(ys)
    out = np.array(ys, float)
    for _ in range(50):
        for a, b in zip(order, order[1:]):
            if out[b] - out[a] < gap:
                mid = (out[a] + out[b]) / 2
                out[a], out[b] = mid - gap / 2, mid + gap / 2
    return out


def callouts(m):
    """[(text, (x, y) point, (x, y) text position)] from the real numbers."""
    morning = m.loc[:, 5:10]
    top2 = morning.max(axis=1).sort_values(ascending=False).index[:2]
    hrs = [int(morning.loc[s].idxmax()) for s in top2]
    vals = [morning.loc[s].max() for s in top2]
    when = (f"both at {hour_name(hrs[0])}" if hrs[0] == hrs[1]
            else f"at {hour_name(hrs[0])} and {hour_name(hrs[1])}")
    morning_text = (f"Morning peak: {top2[0]} {vals[0]:.0f}\n"
                    f"and {top2[1]} {vals[1]:.0f}, {when}")

    _, best = windows(m.mean().to_numpy())
    assert best == 15, f"city-wide cleanest window moved to {window(best)}"
    clean_text = f"Cleanest window across\nthe city: {window(best)}"

    rising = [s for s in m.index if m.loc[s, 23] - m.loc[s, 18] >= 5]
    assert len(rising) >= 5, rising
    where = "in all 6 areas" if len(rising) == 6 else f"in {len(rising)} of 6 areas"
    evening_text = f"Climbs again from 6 pm\n{where}"

    hi = m.loc[:, best + 1].max()  # arrow tip lands on the top line
    return [(morning_text, (hrs[0], vals[0]), (0.2, 98)),
            (clean_text, (best + 1, hi), (best + 1, 70)),
            (evening_text, (20, m.loc["Taloja", 20]), (19.5, 88))]


def draw_diurnal(m, start, end):
    fig = plt.figure(figsize=(10.8, 13.5), dpi=100, facecolor=BG)
    ax = fig.add_axes([0.10, 0.12, 0.66, 0.58])
    ax.set_facecolor(BG)
    fig.text(0.05, 0.965, "Navi Mumbai's air\nhas rush hours too", fontsize=50,
             fontweight="bold", color=INK, va="top", linespacing=1.1)
    fig.text(0.05, 0.83, "Typical winter PM2.5 by hour,\n6 government monitors",
             fontsize=25, color=INK_SOFT, va="top", linespacing=1.3)

    for a, b, c, alpha, label in BANDS:
        ax.axvspan(a, b, color=c, alpha=alpha, lw=0, zorder=0)
        if label:
            ax.text((a + b) / 2, 3, label, ha="center", va="bottom", fontsize=14,
                    color=INK_SOFT, linespacing=1.1)

    ax.axhline(WHO_24H, color=INK_FAINT, lw=1.6, ls=(0, (5, 4)), zorder=1)
    ax.text(23.4, WHO_24H, "WHO guideline\n(15 µg/m³)", fontsize=15,
            color=INK_SOFT, va="center", ha="left", linespacing=1.2)

    fine = np.linspace(0, 23, 400)
    ends = {}
    for name, row in m.iterrows():
        smooth = PchipInterpolator(np.arange(24), row.to_numpy())(fine)  # passes through every median, no overshoot
        ax.plot(fine, smooth, color=COLOURS[name], lw=3.2, solid_capstyle="round", zorder=3,
                path_effects=[withStroke(linewidth=6, foreground=BG)])
        ends[name] = row[23]
    label_y = spread_labels(list(ends.values()), gap=4.6)
    for (name, y_end), y_lab in zip(ends.items(), label_y):
        ax.plot([23, 23.6], [y_end, y_lab], color=COLOURS[name], lw=2, zorder=3, clip_on=False)
        ax.plot([23.6], [y_lab], "o", ms=9, color=COLOURS[name], zorder=4, clip_on=False)
        ax.text(24.0, y_lab, name, fontsize=19, fontweight="bold", color=INK,
                va="center", ha="left", clip_on=False)

    for text, xy, xytext in callouts(m):
        ax.annotate(text, xy, xytext, fontsize=17, color=INK, ha="left" if xytext[0] < 5 else "center",
                    va="top", linespacing=1.25, zorder=6,
                    arrowprops=dict(arrowstyle="-|>", color=INK_SOFT, lw=1.5,
                                    shrinkA=4, shrinkB=3, mutation_scale=16))

    ax.set_xlim(0, 23)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 6, 12, 18, 23], ["12 am", "6 am", "noon", "6 pm", "11 pm"],
                  fontsize=17, color=INK_SOFT)
    ax.set_yticks([0, 20, 40, 60, 80], [0, 20, 40, 60, 80], fontsize=17, color=INK_SOFT)
    ax.set_ylabel("PM2.5 (µg/m³)", fontsize=17, color=INK_SOFT, labelpad=10)
    ax.tick_params(length=0, pad=8)
    for y in (20, 40, 60, 80):
        ax.axhline(y, color=GRID, lw=1, zorder=0.5)
    for s in ax.spines.values():
        s.set_visible(False)

    fig.text(0.05, 0.03, f"Winter data {start:%b %Y} – {end:%b %Y}, hourly medians, IST",
             fontsize=14, color=INK_FAINT)
    fig.text(0.95, 0.03, "mumbai-air-quality.streamlit.app", fontsize=14,
             color=INK_FAINT, ha="right")
    fig.savefig(DIURNAL_PATH, facecolor=BG)
    plt.close(fig)


def main():
    assert window(7) == "7-9 am" and window(15) == "3-5 pm"
    assert window(11) == "11 am-1 pm" and window(22) == "10 pm-midnight"
    assert window(23) == "11 pm-1 am" and window(10) == "10 am-noon"
    assert windows(np.array([5, 0, 0] + [1] * 20 + [5])) == (23, 1)
    assert list(spread_labels([10, 11, 30], 4)) == [8.5, 12.5, 30]
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    m, start, end = medians()
    print(f"all days {start:%Y-%m-%d} .. {end:%Y-%m-%d} IST")
    for name, row in m.iterrows():
        w, b = int(row.idxmax()), int(row.idxmin())
        print(f"  {name:20s} worst {clock(w):>6s} ({row[w]:.0f})  "
              f"cleanest {clock(b):>6s} ({row[b]:.0f})")
    draw_hours(m, start, end)
    print(f"wrote {HOURS_PATH.relative_to(ROOT)}")

    m, start, end = medians(WINTER, label=1)
    print(f"winter {start:%Y-%m-%d} .. {end:%Y-%m-%d} IST")
    for name, row in m.iterrows():
        print(f"  {name:12s} peak {hour_name(int(row.idxmax())):>8s} ({row.max():.0f})"
              f"   lowest {hour_name(int(row.idxmin())):>8s} ({row.min():.0f})")
    for text, _, _ in callouts(m):
        print("  callout:", text.replace("\n", " "))
    draw_diurnal(m, start, end)
    print(f"wrote {DIURNAL_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
