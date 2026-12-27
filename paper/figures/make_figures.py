"""Figures for the field-level disagreement paper, drawn from the final result tables.

Every number is the mean over three seeds (42, 43, 44) and five folds of the final
nine-arm runs, as printed in the manuscript's tables. Run from this folder:
python make_figures.py
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

plt.rcParams.update({"font.family": "Arial", "font.size": 8, "pdf.fonttype": 42,
                     "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b",
                     "xtick.color": "#52514e", "ytick.color": "#52514e",
                     "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, AQUA, GREY, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984", "#7a5cc4"

# ---------------------------------------------------------------- Figure 2
lidc = {"fields": ["Subtlety", "Sphericity", "Margin", "Lobulation", "Spiculation",
                   "Texture", "Malignancy"],
        "H_fld": [.488, .150, .528, .475, .465, .554, .449],
        "P_emd": [.428, .055, .477, .411, .439, .510, .364],
        "D_reg": [-.176, .025, .088, .211, .270, -.006, .418]}
chaksu = {"fields": ["ACDR", "VCDR", "HCDR", "Disc area", "Cup area", "Rim area",
                     "Disc height", "Disc width", "Cup height", "Cup width"],
          "H_fld": [.218, .284, .324, .260, .532, .221, .226, .227, .477, .510],
          "P_emd": [.095, .174, .220, .219, .521, .198, .218, .189, .463, .502],
          "D_reg": [.138, .232, .250, .188, .410, -.021, .178, .148, .369, .372]}

# 95% intervals (paper/analysis/perfield_intervals.py)
lidc["ci"] = {"H_fld": ([.432, .096, .474, .424, .409, .511, .388], [.544, .205, .575, .525, .522, .595, .502]),
              "P_emd": ([.369, .004, .420, .351, .379, .461, .303], [.485, .106, .530, .469, .496, .554, .424]),
              "D_reg": ([-.236, -.034, .026, .155, .207, -.063, .357], [-.115, .089, .152, .271, .328, .046, .474])}
chaksu["ci"] = {"H_fld": ([.172, .239, .282, .216, .495, .172, .180, .179, .434, .471], [.262, .328, .372, .305, .571, .264, .274, .274, .519, .547]),
                "P_emd": ([.056, .132, .180, .174, .484, .152, .167, .139, .420, .462], [.137, .214, .264, .264, .558, .249, .266, .237, .504, .541]),
                "D_reg": ([.096, .187, .205, .144, .372, -.065, .133, .103, .327, .332], [.185, .273, .293, .231, .446, .025, .222, .192, .408, .411])}
fig, axes = plt.subplots(1, 2, figsize=(6.84, 3.6),
                         gridspec_kw={"width_ratios": [7, 10]})
for ax, d, title in ((axes[0], lidc, "LIDC-IDRI (7 fields)"),
                     (axes[1], chaksu, "Chákṣu (10 fields)")):
    y = np.arange(len(d["fields"]))[::-1]
    h = 0.26
    for k, (arm, col, lab) in enumerate((("H_fld", BLUE, "Field-disp (ours)"),
                                         ("P_emd", AQUA, "Field-soft"),
                                         ("D_reg", ORANGE, "DUP"))):
        ax.barh(y + (1 - k) * h, d[arm], height=h - 0.03, color=col, label=lab,
                edgecolor="white", linewidth=0.6)
        ax.hlines(y + (1 - k) * h, *d["ci"][arm], color="#0b0b0b", lw=0.7)
    ax.axvline(0, color="#52514e", lw=0.6)
    ax.set_yticks(y, d["fields"])
    ax.set_xlim(-0.26, 0.64)
    ax.set_xlabel("Spearman ρ with the panel's disagreement on that field")
    ax.set_title(title, fontsize=8.5, loc="left")
    ax.grid(axis="x", color="#e4e3df", lw=0.5)
    ax.set_axisbelow(True)
h_, l_ = axes[0].get_legend_handles_labels()
fig.legend(h_, l_, frameon=False, loc="lower center", ncol=3, fontsize=8)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig("fig_perfield.pdf")

# ---------------------------------------------------------------- Figure 3
# (a) LIDC-IDRI level split (paper/analysis/level_split.py, Table 5); (b) Chaksu, three parts,
# and (c) the check on planted signals (paper/analysis/level_sources.py).
arms = ["Field-disp (ours)", "Field-soft", "DUP", "Soft-KL", "Shuffled control"]
three = [("(a) LIDC-IDRI (CT)", arms, [[.433, .012], [.387, -.004], [.124, -.006], [.095, .000], [.112, -.011]], .78),
         ("(b) Chákṣu (fundus)", [""] * 5, [[.180, .038, .109], [.165, .019, .094], [.137, .018, .071], [.082, .004, .124], [.019, .006, .006]], .62),
         ("(c) Planted signals", ["Knows\nlevel", "Knows\nhabits", "Knows\ndisputes"], [[.165, .005, -.006], [.205, .060, .014], [.022, -.059, .230]], .50)]
CI = {2: [(-.002, .023), (-.017, .007), (-.019, .007), (-.011, .012), (-.019, -.003)],
      3: [(.085, .133), (.076, .114), (.046, .095), (.098, .152), (-.005, .017)]}
fig, axes = plt.subplots(1, 3, figsize=(6.84, 2.75), gridspec_kw={"width_ratios": [1, 1.05, 1.05]})
for ax, (t, labs, rows, xm) in zip(axes, three):
    n = len(rows); y = np.arange(n)[::-1]; cols = [GREY, BLUE] if len(rows[0]) == 2 else [GREY, ORANGE, BLUE]
    for i, (yi, v) in enumerate(zip(y, rows)):
        left = 0
        for x, c in zip(v, cols):
            if x > 0:
                ax.barh(yi, x, left=left, color=c, height=.62 if n == 5 else .42, edgecolor="white", linewidth=.6); left += x
            elif x < -.02:
                ax.barh(yi, x, color=c, height=.42, edgecolor="white", linewidth=.6)
        txt = " + ".join(f"{x:.3f}" for x in v).replace("+ -", "\u2212 ")
        if n == 5:                          # 95% interval of the last part, drawn from where that part starts
            lo, hi = CI[len(v)][i]; b0 = sum(v[:-1])
            ax.plot([b0 + lo, b0 + hi], [yi, yi], color="#0b0b0b", lw=.8); left = max(left, b0 + hi)
            ax.text(left + .02, yi, txt, va="center", fontsize=6.2, color="#0b0b0b")
        else:
            ax.text(.006, yi + .25, txt, va="bottom", fontsize=6.2, color="#0b0b0b")
    ax.set_yticks(y, labs, fontsize=7); ax.set_ylim(-.6, n - .4)
    ax.set_xlim(-.08 if n == 3 else 0, .32 if n == 3 else xm); ax.set_xlabel("Spearman ρ"); ax.set_title(t, fontsize=8, loc="left")
axes[2].axvline(0, color="#52514e", lw=.6)
fig.legend([Patch(color=GREY), Patch(color=ORANGE), Patch(color=BLUE)],
           ["follows the level", "follows the experts' habits", "beyond both (a: beyond the level)"],
           frameon=False, loc="lower center", ncol=3, fontsize=7.5)
fig.tight_layout(rect=(0, .07, 1, 1))
fig.savefig("fig_level.pdf")
print("wrote fig_perfield.pdf, fig_level.pdf")

# ---------------------------------------------------------------- Supplementary Figure S1
# Triage outcomes of six rules, the values of Supplementary Table S6
# (paper/analysis/ms_w03.py). Means over three seeds and five folds.
GOLD, LIGHT = "#d9a21b", "#c9c8c3"
rules = [("Uncertainty threshold, 5%", GREY), ("Certainty, same automation", PURPLE),
         ("Random referral, same shares", LIGHT), ("Rule with Soft-KL signal", GOLD),
         ("Rule with Field-soft signal", AQUA), ("Rule with Field-disp signal (ours)", BLUE)]
served = {"LIDC-IDRI": ([24.0, 14.1, 10.4, 13.3, 11.6, 9.4], [30.9, 14.1, 12.1, 11.9, 8.6, 6.4]),
          "Chákṣu": ([58.3, 39.0, 30.3, 20.4, 20.7, 20.4], [9.3, 3.3, 3.7, 5.8, 5.4, 5.0])}
fig, axes = plt.subplots(1, 4, figsize=(6.84, 2.6))
for j, (coh, d) in enumerate(served.items()):
    for i, lab in enumerate(("Highly disputed cleared (%)", "Missed positives per 1000")):
        ax = axes[2 * j + i]
        ax.bar(range(6), d[i], width=0.78, color=[c for _, c in rules])
        for x, v in enumerate(d[i]):
            ax.text(x, v, f"{v:.1f}", ha="center", va="bottom", fontsize=6.2, color="#0b0b0b")
        ax.set_title(f"{coh}\n{lab}", fontsize=8, loc="left")
        ax.set_xticks([])
        ax.set_ylim(0, max(d[i]) * 1.12)
        ax.grid(axis="y", color="#e4e3df", lw=0.5)
        ax.set_axisbelow(True)
fig.legend([Patch(color=c) for _, c in rules], [n for n, _ in rules], frameon=False,
           loc="lower center", ncol=3, fontsize=7)
fig.tight_layout(rect=(0, 0.14, 1, 1))
fig.savefig("fig_served.pdf")
print("wrote fig_served.pdf")

# ---------------------------------------------------------------- Supplementary Figure S2
# Matched reading budgets: share of the Confidence classifier's negative calls sent
# to a reader, chosen by each signal; label-free cuts (reanalysis of saved test
# predictions). Means over three seeds and five folds.
budgets = [10, 20, 30, 40, 50, 60, 70]
curves = {
    "LIDC-IDRI": {
        "Uncertainty":  ([35.2, 29.6, 24.1, 16.7, 10.4, 7.0, 4.4], [54.7, 38.3, 26.8, 17.6, 9.2, 6.5, 3.8]),
        "MC dropout":   ([37.8, 32.6, 24.1, 18.5, 13.0, 6.7, 4.4], [56.2, 39.8, 28.7, 18.0, 10.3, 6.9, 3.8]),
        "DUP":          ([40.7, 34.8, 28.5, 20.4, 13.7, 8.1, 5.6], [55.1, 42.5, 32.5, 22.2, 14.9, 8.0, 4.2]),
        "Field-soft":   ([32.2, 23.3, 16.3, 11.1, 7.4, 3.7, 1.9], [60.1, 44.8, 31.0, 22.2, 13.4, 6.9, 3.4]),
        "Field-disp (ours)": ([30.4, 19.3, 12.6, 7.8, 5.6, 3.3, 2.6], [60.8, 47.1, 36.0, 24.9, 18.0, 10.7, 4.6]),
        "Random":       ([39.3, 35.0, 30.6, 26.2, 21.9, 17.5, 13.1], [73.0, 64.9, 56.8, 48.7, 40.6, 32.4, 24.3])},
    "Chákṣu": {
        "Uncertainty":  ([82.0, 76.8, 70.4, 60.5, 52.1, 44.2, 36.0], [26.4, 15.7, 10.0, 6.5, 4.0, 3.0, 3.0]),
        "MC dropout":   ([82.7, 76.8, 68.6, 61.7, 53.3, 45.9, 36.5], [27.9, 16.9, 11.0, 6.7, 5.5, 3.2, 2.7]),
        "DUP":          ([66.2, 50.4, 37.0, 26.7, 18.5, 11.9, 7.9], [38.1, 37.6, 35.4, 33.4, 29.9, 25.9, 23.7]),
        "Field-soft":   ([63.5, 45.4, 33.1, 24.4, 18.8, 13.3, 10.4], [37.9, 37.6, 36.9, 35.9, 33.9, 31.1, 26.9]),
        "Field-disp (ours)": ([61.5, 46.9, 35.3, 23.7, 16.5, 10.9, 7.4], [38.1, 35.9, 35.1, 34.4, 31.4, 28.4, 24.2]),
        "Random":       ([79.1, 70.3, 61.5, 52.7, 44.0, 35.2, 26.4], [35.0, 31.1, 27.2, 23.3, 19.4, 15.5, 11.7])}}
style = {"Uncertainty": (GREY, "-"), "MC dropout": (GREY, "--"), "DUP": (ORANGE, "-"),
         "Field-soft": (AQUA, "-"), "Field-disp (ours)": (BLUE, "-"), "Random": ("#b9b8b3", ":")}
fig, axes = plt.subplots(1, 4, figsize=(6.84, 2.5))
for j, (coh, d) in enumerate(curves.items()):
    for i, lab in enumerate(("Highly disputed cleared (%)", "Missed positives per 1000")):
        ax = axes[2 * j + i]
        for name, vals in d.items():
            c, ls = style[name]
            ax.plot(budgets, vals[i], color=c, ls=ls, lw=1.4 if "ours" in name else 1.0,
                    marker="o", ms=2.2, label=name)
        ax.set_title(f"{coh}\n{lab}", fontsize=8, loc="left")
        ax.set_xlabel("Negative calls read (%)", fontsize=7)
        ax.set_ylim(bottom=0)
        ax.grid(color="#e4e3df", lw=0.5)
        ax.set_axisbelow(True)
h_, l_ = axes[0].get_legend_handles_labels()
fig.legend(h_, l_, frameon=False, loc="lower center", ncol=6, fontsize=7)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig("fig_budget.pdf")
print("wrote fig_budget.pdf")
