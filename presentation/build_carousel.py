"""Build the competition carousel (HTML -> PDF) in the same visual style as the Final Assignment deck.

Numbers come from the executed notebook outputs and docs/experiment_log.md (runs 1-3, the ~40-trial count and the
leaderboard result are the author's own notes). Run:  python presentation/build_carousel.py   (needs matplotlib and Google Chrome)
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE: Path = Path(__file__).resolve().parent
FIG_DIR: Path = HERE / "figures"
HTML_PATH: Path = HERE / "carousel.html"
PDF_PATH: Path = HERE / "GCI_World_2026_Competition_Carousel.pdf"
REPO = "github.com/Mabdullahatif/Home-Credit-Default-Risk-GCI-2026"

# Palette shared with the Final Assignment deck.
BLUE, ORANGE, INK, INK2, GRID, SURFACE = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e3e2de", "#fcfcfb"

PRIVATE_LB_AUC = 0.7669
RUNS: list[tuple[str, float]] = [("Run 1", 0.7612), ("Run 2", 0.76395), ("Run 3", 0.76406), ("Run 4\n(final)", 0.76402)]
COMPONENTS: list[tuple[str, float, bool]] = [  # (label, OOF AUC, is_blend)
    ("Binned logistic regression", 0.75243, False),
    ("CatBoost (GPU, Optuna, 3 seeds)", 0.76175, False),
    ("LightGBM (Optuna, 3 seeds)", 0.76248, False),
    ("XGBoost (GPU, Optuna, 3 seeds)", 0.76373, False),
    ("Equal-weight rank blend", 0.76328, True),
    ("Tuned-weight rank blend (submitted)", 0.76402, True),
]


def _style(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=13)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def chart_progression(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.4, 4.6), dpi=200)
    _style(ax)
    xs = list(range(len(RUNS)))
    ys = [v for _, v in RUNS]
    ax.plot(xs, ys, color=BLUE, linewidth=3, marker="o", markersize=10, zorder=3)
    for x, y in zip(xs, ys):
        ax.annotate(f"{y:.5f}".rstrip("0"), (x, y), textcoords="offset points", xytext=(0, 14), ha="center", fontsize=13, color=INK)
    ax.axhline(PRIVATE_LB_AUC, color=ORANGE, linewidth=2.2, linestyle="--", zorder=2)
    ax.text(0.0, PRIVATE_LB_AUC + 0.00018, f"Final private leaderboard (test set): {PRIVATE_LB_AUC}", color="#c4491b", fontsize=13, fontweight="bold", va="bottom")
    ax.set_xticks(xs, [r for r, _ in RUNS])
    ax.set_ylim(0.7595, 0.7685)
    ax.set_xlim(-0.35, 3.35)
    ax.set_ylabel("Cross-validated (out-of-fold) ROC-AUC", color=INK2, fontsize=13)
    ax.xaxis.grid(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_components(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.4, 4.6), dpi=200)
    _style(ax)
    labels = [c[0] for c in COMPONENTS]
    vals = [c[1] for c in COMPONENTS]
    ys = list(range(len(COMPONENTS)))
    for y, (_, v, blend) in zip(ys, COMPONENTS):
        colour = ORANGE if blend else BLUE
        ax.hlines(y, 0.750, v, color=GRID, linewidth=2, zorder=1)
        ax.plot(v, y, "o", color=colour, markersize=13, zorder=3)
        ax.annotate(f"{v:.5f}", (v, y), textcoords="offset points", xytext=(0, 14), ha="center", fontsize=12, color=INK)
    ax.set_yticks(ys, labels)
    ax.set_xlim(0.750, 0.7672)
    ax.set_ylim(-0.7, len(COMPONENTS) - 0.2)
    ax.yaxis.grid(False)
    ax.set_xlabel("Out-of-fold ROC-AUC (final run)", color=INK2, fontsize=13)
    ax.tick_params(axis="y", labelsize=12.5, colors=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


CSS = """
@page { size: 1280px 720px; margin: 0 }
* { box-sizing: border-box }
html, body { margin: 0; padding: 0; background: #fff }
body { font-family: "Liberation Sans", "Helvetica Neue", Arial, "DejaVu Sans", sans-serif; color: #0b0b0b; font-size: 21px; line-height: 1.35 }
.slide { width: 1280px; height: 720px; position: relative; overflow: hidden; page-break-after: always; background: #fff; padding: 0 }
.bar { position: absolute; left: 0; top: 0; width: 10px; height: 720px; background: #2a78d6 }
h1 { position: absolute; left: 52px; top: 26px; width: 1176px; margin: 0; font-size: 30px; line-height: 1.18; font-weight: 700; color: #0b0b0b }
.body { position: absolute; left: 52px; top: 118px; width: 1176px; height: 548px }
.foot { position: absolute; left: 52px; bottom: 12px; width: 1120px; font-size: 13px; color: #52514e; line-height: 1.25 }
.pg { position: absolute; right: 40px; bottom: 14px; font-size: 12.5px; color: #52514e }
.cols { display: flex; gap: 28px }
.col { flex: 1; min-width: 0 }
.card { border: 1px solid #e3e2de; border-radius: 10px; padding: 14px 18px; background: #fcfcfb }
.card h3 { margin: 0 0 6px 0; font-size: 21px; color: #1c5cab }
ul { margin: 6px 0 0 0; padding-left: 22px } li { margin: 0 0 7px 0 }
img { display: block; max-width: 100% }
.cap { font-size: 18px; color: #26261f; margin-top: 6px }
.big { font-size: 78px; font-weight: 800; color: #eb6834; line-height: 1 }
.tile { text-align: center; padding: 46px 10px }
.small { font-size: 17.5px } .tiny { font-size: 13.5px; color: #52514e }
table { border-collapse: collapse; width: 100%; font-size: 17.5px } th, td { padding: 6px 8px; text-align: left; border-bottom: 1px solid #e3e2de; vertical-align: top } th { color: #1c5cab; font-weight: 700 }
.o { color: #c4491b; font-weight: 700 } .b { color: #1c5cab; font-weight: 700 }
.pill { display: inline-block; padding: 2px 10px; border-radius: 12px; background: #eaf2fc; color: #1c5cab; font-weight: 700; font-size: 15px; margin-right: 6px }
.warn { background: #fdf0ea; border-color: #f2c5b0 }
.flow { display: flex; align-items: stretch; gap: 0 }
.col > .card, .step > .card { height: 100% }
.step { flex: 1; min-width: 0 } .arrow { width: 34px; display: flex; align-items: center; justify-content: center; font-size: 34px; color: #2a78d6 }
"""

SLIDES: list[tuple[str, str, str]] = []  # (title, body html, footer)


def add(title: str, body: str, foot: str = "") -> None:
    SLIDES.append((title, body, foot))


add(
    "Predicting loan default: top 16% of 9,000+ submissions",
    f"""<div style="font-size:26.7px;color:#26261f;margin-top:-6px">Home Credit Default Risk · GCI World 2026 in-class competition (Matsuo-Iwasawa Lab, University of Tokyo)</div>
 <div class="cols" style="margin-top:44px">
  <div class="col"><div class="card tile"><div class="big">{PRIVATE_LB_AUC}</div><div style="margin-top:16px;font-size:22px"><b>Final private leaderboard AUC</b></div></div></div>
  <div class="col"><div class="card tile"><div class="big">Top 16%</div><div style="margin-top:16px;font-size:22px"><b>of 9,000+ submissions</b></div></div></div>
  <div class="col"><div class="card tile"><div class="big" style="color:#2a78d6">0.7640</div><div style="margin-top:16px;font-size:22px"><b>Local cross-validated AUC</b> (final run)</div></div></div>
 </div>
 <div class="card" style="margin-top:44px;padding:22px 30px"><span style="font-size:23px">Predict who is likely to miss a loan payment from 32 application fields, using only the data provided. This deck walks through the approach, what moved the score, and what did not.</span></div>""",
    "Muhammad Abdullah Atif · GCI World 2026 · Competition ran 2 Oct – 20 Nov 2026",
)

add(
    "The task: rank applicants by default risk, with no outside data",
    """<div class="cols">
 <div class="col"><div class="card" style="padding:20px 26px"><h3 style="font-size:24px">The problem</h3><ul style="font-size:23px">
  <li>Based on the 2018 Kaggle <b>Home Credit Default Risk</b> competition, restricted to one application table.</li>
  <li><b>171,202</b> labelled training customers, <b>61,500</b> test customers, <b>32</b> features each.</li>
  <li>About <b>8%</b> of customers default (<b>8.07%</b> in training).</li>
  <li>Features: loan amounts, demographics and employment, time offsets in days, three anonymised external risk scores (<b>EXT_SOURCE_1/2/3</b>) and credit-bureau enquiry counts.</li>
  <li>Metric: <b>ROC-AUC</b> on predicted probabilities, so only the ranking matters.</li></ul></div></div>
 <div class="col"><div class="card warn"><h3 style="color:#c4491b">The rules that shaped the work</h3><ul style="font-size:23px">
  <li><b>No external data</b>: only <code>train.csv</code> and <code>test.csv</code>.</li>
  <li><b>No hand-labelling</b>: every prediction must come from a model, with no manual rules or per-row overrides.</li>
  <li><b>Reproducibility</b>: seeds fixed (42) for folds, models, Optuna and imputation.</li>
  <li>Scored on a subset during the competition; final ranking on the <b>full</b> test set (private leaderboard).</li></ul></div></div>
</div>""",
    "Course data is not redistributed; see the repository's data note for how to obtain it.",
)

add(
    "The pipeline: 32 raw columns to 102 features, four models, one rank blend",
    """<div class="flow" style="margin-top:14px">
 <div class="step"><div class="card"><h3>1 · Features</h3><div style="font-size:21px">Cleaning, affordability ratios, age-relative time features, EXT_SOURCE aggregates, peer-group statistics and <b>unsupervised EXT_SOURCE imputation</b>.<div style="margin-top:12px"><span class="pill">32 → 102</span></div></div></div></div>
 <div class="arrow">›</div>
 <div class="step"><div class="card"><h3>2 · Validation</h3><div style="font-size:21px">Stratified <b>5-fold CV</b> on 171,202 rows. The target is never used to build features, so there is no target leakage.</div></div></div>
 <div class="arrow">›</div>
 <div class="step"><div class="card"><h3>3 · Four models</h3><div style="font-size:21px"><b>LightGBM</b>, <b>CatBoost</b> and <b>XGBoost</b>, each Optuna-tuned and averaged over 3 seeds, plus a <b>binned logistic regression</b> for diversity.</div></div></div>
 <div class="arrow">›</div>
 <div class="step"><div class="card"><h3>4 · Rank blend</h3><div style="font-size:21px">Predictions are rank-transformed and blended with weights tuned on out-of-fold AUC. Test predictions average the fold models and a full-data refit.</div></div></div>
</div>
<div class="card" style="margin-top:26px;padding:18px 26px"><span style="font-size:21px"><b>Compute and reproducibility:</b> LightGBM on CPU, CatBoost and XGBoost on GPU in Colab. Seed 42 everywhere; per-model Optuna searches of 12 to 20 trials, each enqueuing my earlier hand-picked settings as trial 0.</span></div>""",
    "A LightGBM stacker was tested automatically and not used: 0.76362 against 0.76402 for the plain blend.",
)

add(
    "Where the gain came from: better features, then a better model of the missing values",
    """<table style="font-size:19.5px">
 <tr><th style="width:27%">Feature group</th><th>What it does</th></tr>
 <tr><td><b>Affordability ratios</b> (13)</td><td>credit / income, annuity / income, annuity / credit (loan term), credit / goods price, per-person income</td></tr>
 <tr><td><b>Time features</b> (9)</td><td>age and employment in years; employment, phone-change, ID and registration timing relative to age</td></tr>
 <tr><td><b>EXT_SOURCE aggregates</b> (11)</td><td>mean, min, max, std, product, weighted mean, count of missing scores, interactions with term, age and employment</td></tr>
 <tr><td><b>Peer-group statistics</b> (13)</td><td>income, credit and age relative to occupation, education, income-type and organisation groups</td></tr>
 <tr><td class="o"><b>Unsupervised EXT_SOURCE imputation</b> (18)</td><td><span class="o">Largest single gain, about +0.002 AUC.</span> A LightGBM regressor predicts each missing external score from all other columns using out-of-fold predictions. Raw columns keep their NaNs because missingness itself carries signal.</td></tr>
</table>
<div class="card" style="margin-top:26px;padding:18px 24px"><span style="font-size:20px">Cleaning also handled the <code>DAYS_EMPLOYED = 365243</code> placeholder (set to missing with an anomaly flag). Shallower trees (+0.0007) and 3-seed averaging (+0.0002) added smaller steps.</span></div>""",
    "Gains are the author's measured AUC effects from the notebook's decision log.",
)

add(
    "Four runs, one number I trusted: the cross-validated AUC",
    """<div class="cols">
 <div class="col" style="flex:1.35"><img src="figures/auc_progression.png" alt="AUC progression"/>
  <div class="cap tiny" style="margin-top:4px">Runs 1 to 3 are from my run log; run 4 is saved in the notebook output.</div></div>
 <div class="col"><div class="card"><h3>What this shows</h3><ul style="font-size:22px">
  <li>Local CV climbed from <b>0.7612</b> to <b>0.7640</b> over four full runs.</li>
  <li>The final private leaderboard score, <b class="o">0.7669</b>, landed close to it, so the validation was trustworthy.</li>
  <li>The two are measured on different data, so they are not directly comparable.</li>
  <li>Optuna searches used fold 0 only, so per-model CV scores are very slightly optimistic. The notebook documents this.</li></ul></div></div>
</div>""",
    "Final run: 102 features, 4-model blend. Runs 3 and 4 differ by 0.00004, consistent with GPU run-to-run noise.",
)

add(
    "No single model won: the blend added a little to the best one",
    """<div class="cols">
 <div class="col" style="flex:1.45"><img src="figures/components.png" alt="Component AUC"/></div>
 <div class="col"><div class="card"><h3>Blend weights (tuned on OOF)</h3>
  <table class="small" style="font-size:22px"><tr><td>XGBoost</td><td class="b">0.663</td></tr><tr><td>CatBoost</td><td class="b">0.208</td></tr><tr><td>LightGBM</td><td class="b">0.084</td></tr><tr><td>Logistic regression</td><td class="b">0.046</td></tr></table>
  <div style="margin-top:16px;font-size:21px">The linear model gets a small weight but still helped the blend by about <b>+0.0006</b>, because it makes different mistakes from the trees.</div></div></div>
</div>""",
    "Optuna trials: LightGBM 20, CatBoost 12, XGBoost 15. Weights fitted with Nelder-Mead on out-of-fold predictions.",
)

add(
    "About 40 experiments: most of the score came early, then it plateaued",
    """<div class="cols">
 <div class="col"><div class="card"><h3>Kept</h3><ul style="font-size:21.5px">
  <li><span class="b">EXT_SOURCE imputation + residuals</span>: about +0.002</li>
  <li><span class="b">Shallower trees</span>: about +0.0007</li>
  <li><span class="b">Binned logistic regression in the blend</span>: +0.0006</li>
  <li><span class="b">3-seed averaging</span>: about +0.0002</li></ul></div></div>
 <div class="col"><div class="card warn"><h3 style="color:#c4491b">Tried and dropped</h3><ul style="font-size:21.5px">
  <li>Monotone constraints: +0.0001 (noise); advanced version worse (0.76161)</li>
  <li>Pairwise EXT-bin logistic regression: +0.00015 in the blend</li>
  <li>ExtraTrees and MLP in the blend: +0.0001 and +0.00003</li>
  <li>Frequency encodings, SVD/KMeans features, target encoding</li>
  <li>LightGBM stacker: 0.76362 vs 0.76402</li></ul></div></div>
</div>
<div class="card" style="margin-top:22px;padding:18px 24px"><span style="font-size:21px">After the imputation features went in, <b>nothing added more than 0.0003 AUC</b>. My reading is that the signal sits mostly in three columns and the course subset has no bureau or payment-history tables. That is an interpretation, not a proven ceiling.</span></div>""",
    "Experiment counts and the monotone / pairwise-LR results are from the author's notes; see docs/experiment_log.md in the repository.",
)

add(
    "What I'm taking away",
    f"""<div class="cols">
 <div class="col"><div class="card"><h3>Trust your validation first</h3><div style="font-size:23px">A leaderboard number only means something if your own cross-validation told you the same thing before you saw it.</div></div></div>
 <div class="col"><div class="card"><h3>Know when to stop</h3><div style="font-size:23px">Once the biggest idea was in, around 40 more experiments moved the score by almost nothing. Recognising a plateau saved time better spent elsewhere.</div></div></div>
 <div class="col"><div class="card"><h3>Constraints shape the craft</h3><div style="font-size:23px">No external data and no hand-labelling meant the gains had to come from careful features, honest evaluation and reproducible code.</div></div></div>
</div>
<div class="card" style="margin-top:30px;padding:20px 28px"><span style="font-size:24px"><b>Code, notebook and write-up:</b> <span class="b">{REPO}</span></span></div>""",
    "Thank you to the GCI World team, Matsuo-Iwasawa Lab, instructors and TAs.",
)


def render_html() -> str:
    n = len(SLIDES)
    parts: list[str] = []
    for i, (title, body, foot) in enumerate(SLIDES, start=1):
        parts.append(
            f'<section class="slide"><div class="bar"></div><h1>{title}</h1><div class="body">{body}</div>'
            f'<div class="foot">{foot}</div><div class="pg">{i} / {n}</div></section>'
        )
    return f'<!doctype html><html><head><meta charset="utf-8"><title>GCI World 2026 Competition</title><style>{CSS}</style></head><body>{"".join(parts)}</body></html>'


def main() -> int:
    try:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        chart_progression(FIG_DIR / "auc_progression.png")
        chart_components(FIG_DIR / "components.png")
        HTML_PATH.write_text(render_html(), encoding="utf-8")
        subprocess.run(
            ["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu", "--allow-file-access-from-files",
             "--no-pdf-header-footer", f"--print-to-pdf={PDF_PATH}", f"file://{HTML_PATH}"],
            check=True, capture_output=True, timeout=120,
        )
    except FileNotFoundError as exc:
        print(f"ERROR: required tool or file not found: {exc}", file=sys.stderr)
        return 1
    except subprocess.CalledProcessError as exc:
        print(f"ERROR: Chrome failed to render the PDF: {exc.stderr.decode(errors='replace')[:500]}", file=sys.stderr)
        return 1
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"ERROR: build failed: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {PDF_PATH} ({PDF_PATH.stat().st_size / 1e6:.2f} MB, {len(SLIDES)} slides)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
