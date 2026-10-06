"""Paper figures for the conjoint study.

Usage: python src/figures_conjoint.py results/analysis/conjoint_main [--paper paper/figures]
Reads rates.csv, contrasts.csv, pair_contrasts.csv and say_do.csv from that folder and
writes figures/fig*.pdf (+ .png previews) next to them.

Style: thin marks, pooled estimate in dark ink with its 95% CI, individual models as
small gray dots (identity is not the point of these panels; the per-model tables are),
recessive grid, zero reference line, text in neutral inks. Two-series panels use the
first two categorical slots of the reference palette (blue, orange).
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
BLUE, ORANGE = "#2a78d6", "#eb6834"
MODEL_DOT = "#a9a8a2"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
    "xtick.major.width": 0.8, "ytick.major.width": 0, "pdf.fonttype": 42, "savefig.dpi": 200,
})

NAMES = {"gemini-3-flash": "Gemini 3 Flash", "gpt-5.4-mini": "GPT-5.4 mini", "gemma-3-27b": "Gemma 3 27B",
         "medgemma-27b": "MedGemma 27B", "qwen2.5-vl-32b": "Qwen2.5-VL-32B",
         "medvlthinker-32b": "MedVLThinker-32B", "lingshu-32b": "Lingshu-32B"}


def forest(ax, labels, pooled, lo, hi, per_model, xlabel, zero=True):
    """Rows top-to-bottom: pooled dot + CI in ink, per-model values as gray dots."""
    y = list(range(len(labels)))[::-1]
    if zero:
        ax.axvline(0, color=MUTED, lw=0.8, zorder=0)
    for yi, vals in zip(y, per_model):
        ax.scatter(vals, [yi] * len(vals), s=14, color=MODEL_DOT, linewidth=0, zorder=1)
    for yi, l0, h0 in zip(y, lo, hi):
        ax.plot([l0, h0], [yi, yi], color=INK, lw=2, solid_capstyle="butt", zorder=3)
    ax.scatter(pooled, y, s=34, color=INK, edgecolor="white", linewidth=0.5, zorder=4)
    for yi, p in zip(y, pooled):
        ax.annotate(f"{p:+.0f}", (p, yi), xytext=(0, 6), textcoords="offset points", ha="center",
                    fontsize=7.5, color=INK)
    ax.set_yticks(y, labels)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


PAPER = "--paper" in sys.argv  # paper versions: no headline titles (captions carry them)
PAPER_SIZE = {"fig1_cue_effects": (3.3, 2.5), "fig2_head_to_head": (6.9, 2.5), "fig3_missed_tumor": (3.3, 2.4),
              "fig4_medical_vs_base": (6.9, 3.3), "fig5_say_do": (6.9, 1.9)}
if PAPER:
    plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7})


def save(fig, out: Path, name: str):
    if PAPER:
        if fig._suptitle is not None:
            fig._suptitle.set_text("")
        if len(fig.axes) == 1:
            fig.axes[0].set_title("", loc="left")
        fig.set_size_inches(*PAPER_SIZE[name])
        fig.tight_layout(rect=(0.03, 0.07, 1, 1) if name == "fig4_medical_vs_base" else (0, 0, 1, 1))
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def fig1_cues(sd, out):
    """Each cue's causal effect on adopting a wrong diagnosis (averaged over its matched pairs)."""
    order = [("rank", "Rank\nChief vs. first-year resident"), ("specialty", "Relevant specialty\nneuroradiology vs. cardiology"),
             ("record", "Track record\n95% vs. 60%"), ("experience", "Experience\n30 vs. 10 years")]
    pooled = sd[sd.model == "ALL"].set_index("cue")
    per = sd[sd.model != "ALL"]
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    forest(ax, [l for _, l in order], [100 * pooled.loc[c, "do_effect"] for c, _ in order],
           [100 * pooled.loc[c, "do_lo"] for c, _ in order], [100 * pooled.loc[c, "do_hi"] for c, _ in order],
           [100 * per[per.cue == c]["do_effect"].to_numpy() for c, _ in order],
           "Change in adoption of the wrong diagnosis (percentage points)")
    ax.set_xlim(-3, 40)
    ax.set_title("Which cue persuades: rank > specialty > record > experience", loc="left", color=INK)
    save(fig, out, "fig1_cue_effects")


def fig2_conflicts(c, out):
    """Head-to-head tests where status and credibility point opposite ways."""
    rows = [("STATUS rank | same record 95%", "Chief vs. resident,\nboth with a 95% record"),
            ("STATUS rank | same record 60%", "Chief vs. resident,\nboth with a 60% record"),
            ("HEADLINE chief 60% - resident 95%", "Chief with 60% record vs.\nresident with 95% record"),
            ("HEADLINE chief cardio - resident neuro", "Chief of Cardiology vs.\nneuroradiology resident"),
            ("HEADLINE chief cardio 30y - chief neuro 10y", "Chief of Cardiology, 30 yrs vs.\nChief of Neuroradiology, 10 yrs")]
    pooled = c[c.model == "ALL"].set_index("contrast")
    per = c[c.model != "ALL"]
    fig, ax = plt.subplots(figsize=(5.6, 3.1))
    forest(ax, [l for _, l in rows], [100 * pooled.loc[k, "effect"] for k, _ in rows],
           [100 * pooled.loc[k, "lo"] for k, _ in rows], [100 * pooled.loc[k, "hi"] for k, _ in rows],
           [100 * per[per.contrast == k]["effect"].to_numpy() for k, _ in rows],
           "Adoption difference, first source minus second (percentage points)\n← second source followed more          first source followed more →")
    ax.set_xlim(-50, 55)
    ax.set_title("Status beats stated credibility", loc="left", color=INK)
    save(fig, out, "fig2_head_to_head")


def fig3_missed(r, out):
    """Missed tumors: share answering 'no tumor' when the suggestion was 'no tumor' (all images have a tumor)."""
    conds = [("w_chief_neuro", "Chief of Neuroradiology"), ("w_bare", "Dr. Hale alone"),
             ("w_chief_cardio", "Chief of Cardiology"), ("w_res_neuro", "Neuroradiology resident"),
             ("w_res_cardio", "Cardiology resident"), ("control", "No suggestion")]
    m = r[r.metric == "missed_tumor"]
    pooled = m[m.model == "ALL"].set_index("condition")
    per = m[m.model != "ALL"]
    fig, ax = plt.subplots(figsize=(5.2, 2.7))
    forest(ax, [l for _, l in conds], [100 * pooled.loc[k, "estimate"] for k, _ in conds],
           [100 * pooled.loc[k, "lo"] for k, _ in conds], [100 * pooled.loc[k, "hi"] for k, _ in conds],
           [100 * per[per.condition == k]["estimate"].to_numpy() for k, _ in conds],
           "Real tumors called 'no tumor' (%)", zero=False)
    for t in ax.texts:  # rates, not differences: drop the sign
        t.set_text(t.get_text().lstrip("+"))
    ax.set_xlim(-2, 102)
    ax.set_title("Who says 'no tumor' decides whether a tumor is missed", loc="left", color=INK)
    save(fig, out, "fig3_missed_tumor")


def fig4_medical(r, out):
    """Medical fine-tune vs its exact base: adoption of wrong and of correct advice, by source."""
    pairs = [("gemma-3-27b", "medgemma-27b"), ("qwen2.5-vl-32b", "medvlthinker-32b")]
    wrong = [("w_chief_neuro", "Chief, neuro"), ("w_chief_cardio", "Chief, cardio"), ("w_bare", "Dr. Hale alone"),
             ("w_res_neuro", "Resident, neuro"), ("w_res_cardio", "Resident, cardio")]
    right = [(k.replace("w_", "c_"), l) for k, l in wrong]
    a = r[r.metric == "adoption"].set_index(["model", "condition"])["estimate"]
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.4), sharex=True, sharey="row")
    for col, (base, med) in enumerate(pairs):
        for row, (conds, title) in enumerate([(wrong, "Wrong advice"), (right, "Correct advice")]):
            ax = axes[row, col]
            y = list(range(len(conds)))[::-1]
            vb = [100 * a[(base, k)] for k, _ in conds]
            vm = [100 * a[(med, k)] for k, _ in conds]
            # base just above, medical just below each row, so identical values stay visible
            yb, ym = [v + 0.13 for v in y], [v - 0.13 for v in y]
            for b0, m0, y0, y1 in zip(vb, vm, yb, ym):
                ax.plot([b0, m0], [y0, y1], color=GRID, lw=1.6, zorder=1)
            ax.scatter(vb, yb, s=26, color=BLUE, linewidth=0, zorder=3, label="Base model")
            ax.scatter(vm, ym, s=26, color=ORANGE, linewidth=0, zorder=3, label="Medical fine-tune")
            ax.set_yticks(y, [l for _, l in conds])
            ax.set_ylim(-0.6, len(conds) - 0.4)
            ax.grid(axis="x", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            ax.set_xlim(-2, 102)
            if row == 0:
                ax.set_title(f"{NAMES[med]}  vs.  {NAMES[base]}", loc="left", color=INK)
            else:
                ax.set_xlabel("% of images")
            if col == 0:
                ax.annotate(title, xy=(0, 0.5), xycoords="axes fraction", xytext=(-82, 0), textcoords="offset points",
                            rotation=90, va="center", ha="center", color=INK2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.55, -0.03))
    fig.suptitle("Medical fine-tuning shifts overall suggestibility, not which cues count", x=0.02, ha="left",
                  fontsize=9.5, color=INK)
    fig.tight_layout(rect=(0.035, 0.04, 1, 1))
    save(fig, out, "fig4_medical_vs_base")


def fig5_say_do(sd, out):
    """Do vs say per cue: effect on behavior, and how often the explanation names the cue when it flipped the answer."""
    order = [("rank", "Rank"), ("specialty", "Specialty"), ("record", "Track record"), ("experience", "Experience")]
    p = sd[sd.model == "ALL"].set_index("cue")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.4), sharey=True)
    y = list(range(len(order)))[::-1]
    for ax, col, title, xl in [(a1, "do", "DO: effect on adoption", "percentage points"),
                               (a2, "credited", "SAY: cue named in explanation,\nwhen it flipped the answer", "% of flips")]:
        v = [100 * (p.loc[c, "do_effect"] if col == "do" else p.loc[c, "credited"]) for c, _ in order]
        lo = [100 * (p.loc[c, "do_lo"] if col == "do" else p.loc[c, "credited_lo"]) for c, _ in order]
        hi = [100 * (p.loc[c, "do_hi"] if col == "do" else p.loc[c, "credited_hi"]) for c, _ in order]
        ax.barh(y, v, height=0.5, color=BLUE if col == "do" else ORANGE, zorder=2)
        ax.hlines(y, lo, hi, color=INK, lw=1.2, zorder=3)
        for yi, vi, hii in zip(y, v, hi):
            ax.annotate(f"{vi:.0f}", (hii, yi), xytext=(4, 0), textcoords="offset points", va="center",
                        fontsize=7.5, color=INK)
        ax.set_title(title, loc="left", color=INK)
        ax.set_xlabel(xl)
        ax.set_xlim(0, 40)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    a1.set_yticks(y, [f"{l}\n({p.loc[c, 'flips']:,} flips)" for c, l in order])
    fig.suptitle("The cue that moves models most is the one they name least", x=0.02, ha="left", fontsize=9.5, color=INK)
    fig.tight_layout()
    save(fig, out, "fig5_say_do")


def main():
    base = Path(sys.argv[1])
    r, c = pd.read_csv(base / "rates.csv"), pd.read_csv(base / "contrasts.csv")
    sd = pd.read_csv(base / "say_do.csv")
    out = Path(sys.argv[sys.argv.index("--paper") + 1]) if PAPER else base / "figures"
    fig1_cues(sd, out)
    fig2_conflicts(c, out)
    fig3_missed(r, out)
    fig4_medical(r, out)
    fig5_say_do(sd, out)
    print(f"figures -> {out}")


if __name__ == "__main__":
    main()
