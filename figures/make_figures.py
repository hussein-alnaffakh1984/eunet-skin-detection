#!/usr/bin/env python3
"""Figures of the MTAP revision "A Unified U-Net Framework for Robust Skin Detection under
Illumination Variations and Complex Backgrounds" .

eU-Net     = lightweight network M7 (U-Net, depth 4, MLALF at the input, per-channel AHP-Fusion
             in place of the four max-pooling layers); APP is optional and not part of it.
eU-Net-PT  = pretrained hybrid hyb_mlalf_ahp2 (MLALF + MiT-B2 encoder + detail path with the
             spatial-channel AHP-Fusion gate + U-Net decoder); hyb_max = eU-Net-PT w/o MLALF & AHP-Fusion.
M3', M7'   = lightweight networks with the spatial-channel gate (M3v2, M7v2).

Run:  python3 make_figures.py      (reads ../data, writes into this folder)
Every plotted value is read from the data files; nothing is typed in by hand.
UNet++ with an ImageNet-pretrained encoder ('unetpp_imagenet') is added to Figs 4 and 6
automatically as soon as its results appear in the data files.
"""
import glob as _glob, os, pathlib, json, warnings
import numpy as np, pandas as pd, matplotlib, matplotlib.text
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, FancyBboxPatch, FancyArrowPatch
from matplotlib.transforms import Bbox
from matplotlib.ticker import MaxNLocator, FixedLocator, NullLocator, FixedFormatter
from PIL import Image
from scipy.stats import wilcoxon

# ---------------------------------------------------------------- layout-check hooks (optional external helpers; local checks below always run)
apply_figure_style = globals().get("apply_figure_style", lambda **k: None)
render_check = globals().get("render_check", lambda *a, **k: {})

# ---------------------------------------------------------------- paths
HERE = pathlib.Path(__file__).resolve().parent if "__file__" in globals() else pathlib.Path.cwd()
D = str(HERE.parent / "data") + "/"
O = str(HERE) + "/"
PREV = os.environ.get("FIG_PREVIEW_DIR", "/tmp/fig_previews") + "/"; os.makedirs(PREV, exist_ok=True)   # small copies for checking by eye

# ---------------------------------------------------------------- style (same as the figures left unchanged)
apply_figure_style(sizes=(9, 8, 8))
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "mathtext.fontset": "dejavusans",
    "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "legend.title_fontsize": 8, "figure.titlesize": 9, "figure.labelsize": 9,
    "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.minor.width": 0.8, "ytick.minor.width": 0.8,
    "lines.linewidth": 1.2, "patch.linewidth": 0.8, "lines.markeredgewidth": 0.8, "errorbar.capsize": 2,
    "axes.titlepad": 4, "axes.labelpad": 3, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "axes.titlelocation": "left",
    "savefig.bbox": "standard", "savefig.dpi": 600, "savefig.facecolor": "white", "savefig.transparent": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "pdf.fonttype": 42,
    "figure.constrained_layout.h_pad": 0.03, "figure.constrained_layout.w_pad": 0.03,
    "figure.constrained_layout.hspace": 0.04, "figure.constrained_layout.wspace": 0.04,
})
TW, SC = 6.30, 3.10          # saved widths (in) used for every figure of this revision
PL = 9                       # panel-letter size
EDGE, EDGE_LW = "#333333", 0.8

# ---------------------------------------------------------------- one colour + marker per model (Paul Tol muted)
# key: (label, colour, marker, marker area, results 'model', HGR1 'net', efficiency 'net')
MODEL = {
    "M1":    ("U-Net (M1)", "#7F7F7F", "o", 30, "M1", "unet", "unet"),
    "M2":    ("M2 (+MLALF)", "#88CCEE", "s", 30, "M2", "mlalf", "mlalf"),
    "M3":    ("M3 (+AHP-Fusion)", "#999933", "^", 34, "M3", "ahp", "ahp"),
    "M7":    ("eU-Net (M7)", "#44AA99", "D", 58, "M7", "mlalf_ahp", "mlalf_ahp"),
    "M3p":   ("M3′", "#DDCC77", "<", 34, "M3v2", None, "ahp2"),
    "M7p":   ("M7′", "#DDCC77", ">", 34, "M7v2", None, "mlalf_ahp2"),
    "UNETPP": ("UNet++", "#AA4499", "h", 36, "unetpp", "unetpp", "unetpp"),
    "UNETPPI": ("UNet++ (ImageNet)", "#AA4499", "H", 36, "unetpp_imagenet", "unetpp_imagenet", "unetpp_imagenet"),
    "DLV3":  ("DeepLabV3+", "#117733", "p", 36, "deeplabv3plus", "deeplabv3plus", "deeplabv3plus"),
    "SEGF":  ("SegFormer-B2", "#332288", "v", 34, "segformer_b2", "segformer_b2", "segformer_b2"),
    "PT0":   ("eU-Net-PT w/o MLALF & AHP-Fusion", "#CC6677", "X", 38, "hyb_max", "hyb_max", "hyb_max"),
    "PT":    ("eU-Net-PT", "#882255", "*", 70, "hyb_mlalf_ahp2", "hyb_mlalf_ahp2", "hyb_mlalf_ahp2"),
}
# networks with APP (same colour, open marker)
for k, base, res in [("M4", "M1", "M4"), ("M5", "M2", "M5"), ("M6", "M3", "M6"), ("M8", "M7", "M8")]:
    l, c, m, s, _, _, _ = MODEL[base]; MODEL[k] = (k, c, m, s, res, None, None)
OPEN = {"M4", "M5", "M6", "M8", "UNETPPI"}
LAB = lambda k: MODEL[k][0]; COLR = lambda k: MODEL[k][1]; MRK = lambda k: MODEL[k][2]; MS = lambda k: MODEL[k][3]
SHORT = {"PT0": "eU-Net-PT w/o MLALF\n& AHP-Fusion"}
def mstyle(k):
    """scatter kwargs for model k (eU-Net emphasised by size and a thicker edge)"""
    c = COLR(k)
    if k in OPEN: return dict(marker=MRK(k), s=MS(k), facecolor="white", edgecolor=c, linewidths=1.1)
    return dict(marker=MRK(k), s=MS(k), facecolor=c, edgecolor=EDGE, linewidths=1.2 if k == "M7" else EDGE_LW)
def handle(k, label=None):
    c = COLR(k); o = k in OPEN
    return Line2D([], [], ls="none", marker=MRK(k), markersize=np.sqrt(MS(k)) * 0.95, markerfacecolor="white" if o else c,
                  markeredgecolor=c if o else EDGE, markeredgewidth=1.1 if (o or k == "M7") else EDGE_LW, label=label or LAB(k))

# ---------------------------------------------------------------- data
DS3 = ["FSD", "Pratheepan", "TDSD"]; DS4 = DS3 + ["HGR1"]
R = pd.read_csv(D + "results_per_image_sd4_tta.csv")
H = pd.read_csv(D + "external_HGR1_sd4.csv")
PT_FILE = pd.read_csv(D + "paired_tests_sd4_tta.csv")
EFF = pd.read_csv(D + "efficiency_v24.csv")
FC = pd.read_csv(D + "failure_cases_sd4.csv")
def has(k, ds):
    if ds == "HGR1": return MODEL[k][5] is not None and (H.net == MODEL[k][5]).any()
    return (R.model == MODEL[k][4]).any() and ((R.model == MODEL[k][4]) & (R.dataset == ds)).any()
def pooled_per_split():
    """pixel-pooled Dice/IoU per dataset, model key and split: TP, FP, FN summed over the test images of a split"""
    rows = []
    for k, v in MODEL.items():
        for ds in DS4:
            if not has(k, ds): continue
            x = H[H.net == v[5]] if ds == "HGR1" else R[(R.model == v[4]) & (R.dataset == ds)]
            for s, g in x.groupby("split"):
                tp, fp, fn = g.tp.sum(), g.fp.sum(), g.fn.sum()
                rows.append(dict(dataset=ds, key=k, model=v[0], split=int(s), n_images=len(g),
                                 dice=2 * tp / (2 * tp + fp + fn), iou=tp / (tp + fp + fn)))
    return pd.DataFrame(rows)
PP = pooled_per_split()
PPS = PP.groupby(["dataset", "key", "model"]).agg(dice_mean=("dice", "mean"), dice_sd=("dice", "std"), iou_mean=("iou", "mean"),
                                                   iou_sd=("iou", "std"), n_splits=("split", "size"), n_images=("n_images", "min")).reset_index()
def per_image(k, ds):
    """per-image Dice indexed by (split, image)"""
    v = MODEL[k]
    x = H[H.net == v[5]] if ds == "HGR1" else R[(R.model == v[4]) & (R.dataset == ds)]
    return x.set_index(["split", "image"]).dice
def paired(a, b, ds, n_boot=5000, seed=0):
    """paired per-image Dice difference a - b over all (split, image) pairs: mean, 95% percentile bootstrap CI, Wilcoxon p"""
    j = pd.concat([per_image(a, ds).rename("a"), per_image(b, ds).rename("b")], axis=1, join="inner").dropna().sort_index()
    d = (j.a - j.b).to_numpy(); rng = np.random.RandomState(seed)          # same resampling as evaluate() in eunet_revision.py
    bm = np.array([d[rng.randint(0, len(d), len(d))].mean() for _ in range(n_boot)])
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    return dict(n=len(d), mean_diff=d.mean(), ci_lo=np.percentile(bm, 2.5), ci_hi=np.percentile(bm, 97.5), wilcoxon_p=p)
def from_file(a, b, ds):
    """the same test as stored in paired_tests_sd4_tta.csv (None if absent)"""
    name = f"{MODEL[a][4]} vs {MODEL[b][4]}"
    x = PT_FILE[(PT_FILE.dataset == ds) & (PT_FILE.comparison == name)]
    return None if x.empty else x.iloc[0][["n", "mean_diff", "ci_lo", "ci_hi", "wilcoxon_p"]].to_dict()

# ---------------------------------------------------------------- layout checks and saving
BOXES = []
def _drawn(fig):
    fig.canvas.draw(); r = fig.canvas.get_renderer(); out = []
    hidden = set()          # tick labels outside the view limits are not drawn
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval()); tol = (hi - lo) * 1e-6
            for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                if not (lo - tol <= tk.get_loc() <= hi + tol): hidden.update({id(tk.label1), id(tk.label2)})
    for t in fig.findobj(matplotlib.text.Text):
        if id(t) in hidden or not (t.get_visible() and str(t.get_text()).strip()): continue
        try: out.append((t, t.get_window_extent(r)))
        except Exception: pass
    return out
def text_overlaps(fig):
    T = _drawn(fig); out = []
    for i in range(len(T)):
        for j in range(i + 1, len(T)):
            a, b = T[i][1], T[j][1]
            if a.x0 < b.x1 - 0.5 and b.x0 < a.x1 - 0.5 and a.y0 < b.y1 - 0.5 and b.y0 < a.y1 - 0.5:
                out.append((T[i][0].get_text()[:25], T[j][0].get_text()[:25]))
    return out
def text_outside(fig):
    Wp, Hp = fig.bbox.width, fig.bbox.height
    return [t.get_text()[:30] for t, b in _drawn(fig) if b.x0 < -0.5 or b.y0 < -0.5 or b.x1 > Wp + 0.5 or b.y1 > Hp + 0.5]
def box_fit_check(fig, pad_pt=1.5):
    fig.canvas.draw(); r = fig.canvas.get_renderer(); bad = []
    for p, t in BOXES:
        pb = p.get_window_extent(r); tb = t.get_window_extent(r); pad = pad_pt * fig.dpi / 72
        if tb.x0 < pb.x0 + pad or tb.x1 > pb.x1 - pad or tb.y0 < pb.y0 + pad or tb.y1 > pb.y1 - pad:
            bad.append(t.get_text().replace("\n", " / ")[:40])
    return bad
def fontsizes(fig):
    return sorted({t.get_fontsize() for t, b in _drawn(fig)})
def save2(fig, name, w):
    p = O + name
    fig.savefig(p, dpi=600, facecolor="white")
    rc = render_check(fig, final_width_in=w, min_pt=8)
    im = Image.open(p); im.convert("RGB").save(p, dpi=(600, 600)); im = Image.open(p); wpx, hpx = im.size
    rc = {k: v for k, v in rc.items() if v}
    fs = fontsizes(fig); ov = text_overlaps(fig); outs = text_outside(fig); bf = box_fit_check(fig) if BOXES else []
    print(f"{name}: {wpx}x{hpx}px = {wpx/600:.3f} x {hpx/600:.3f} in (target w {w}); fonts {fs}",
          f"| overlaps: {ov}" if ov else "| no text overlaps", f"| outside: {outs}" if outs else "",
          f"| render_check: {rc}" if rc else "| render_check clean", f"| box misfit: {bf}" if bf else "")
    ww = round(w * 100); im.resize((ww, round(hpx * ww / wpx)), Image.LANCZOS).save(PREV + "whole_" + name)
def letter2(ax, l, dy=1.0, dx_pt=0, va="bottom"):
    """bold panel letter at the left edge of the y-axis labels, top of the axes"""
    def _xb(r):
        b = ax.yaxis.get_tightbbox(r); a = ax.get_window_extent(r)
        if b is None or b.width == 0: return a
        return Bbox.from_extents(min(b.x0, a.x0), a.y0, a.x1, a.y1)
    return ax.annotate(l, xy=(0, dy), xycoords=(_xb, "axes fraction"), xytext=(dx_pt, 0), textcoords="offset points",
                       fontsize=PL, fontweight="bold", ha="left", va=va, annotation_clip=False)
def sig(r): return bool((r["ci_lo"] > 0 or r["ci_hi"] < 0) and r["wilcoxon_p"] < 0.05)


# ======================================================================= Fig. 1 fig_architecture.png (lightweight eU-Net = M7)
C_ML, C_AHP, C_ENC, C_DEC, C_W = "#F6C9A0", "#A9DCD3", "#C9D7EA", "#E3E3E3", "white"
def mk_draw(ax, PATCHES):
    def box(x0, x1, y, h, txt, fc=C_W, ls="-", ec="#333333", bold=False, fs=8):
        p = FancyBboxPatch((x0, y - h / 2), x1 - x0, h, boxstyle="round,pad=0,rounding_size=3", fc=fc, ec=ec, lw=0.8, ls=ls, zorder=2); ax.add_patch(p)
        t = ax.text((x0 + x1) / 2, y, txt, ha="center", va="center", fontsize=fs, zorder=3, linespacing=1.15, fontweight="bold" if bold else "normal")
        BOXES.append((p, t)); PATCHES.append((txt.split("\n")[0], x0, y - h / 2, x1, y + h / 2))
    def arr(p0, p1, ls="-"):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=7, lw=0.8, color="#333333", ls=ls, zorder=1, shrinkA=0, shrinkB=0))
    def line(pts, ls="-"):
        xs, ys = zip(*pts); ax.plot(xs, ys, color="#333333", lw=0.8, ls=ls, zorder=1, solid_capstyle="butt")
    def txt(x, y, s, **k):
        k.setdefault("fontsize", 8); k.setdefault("ha", "center"); k.setdefault("va", "center"); return ax.text(x, y, s, **k)
    return box, arr, line, txt
def overlap_report(PATCHES):
    return [(a[0], b[0]) for i, a in enumerate(PATCHES) for b in PATCHES[i + 1:] if a[1] < b[3] and b[1] < a[3] and a[2] < b[4] and b[2] < a[4]]
# read the network definition to label the drawing (depth, channels) from the code itself
import re as _re
_code = open(os.environ.get("EUNET_CODE", str(HERE.parent / "eunet.py"))).read()   # network definition
DEPTH = int(_re.search(r"FINAL_KW, FINAL_AUG = '_sd4', \{'depth': (\d+)\}", _code).group(1)); BASE = int(_re.search(r"def __init__\(s, mlalf=False, ahp=False, base=(\d+)", _code).group(1))
CH = [BASE * 2 ** i for i in range(DEPTH + 1)]; RES = [256 // 2 ** i for i in range(DEPTH + 1)]
print("depth", DEPTH, "channels", CH, "resolutions", RES)
# Shows: Architecture of eU-Net: block diagram, input -> MLALF -> 4 encoder stages (32-256 ch) with AHP-Fusion down-sampling -> 512-ch bottleneck -> decoder with skip concatenation -> 1x1 conv + sigmoid; APP dashed as optional.
# Methods: fig_architecture.png
# 1. Schematic of UNet(mlalf=True, ahp=True, ahp_mode='free') with FINAL_KW depth as written in eunet_revision.py; channel counts and resolutions computed from that depth and base width for a 256 x 256 input.
# 2. Drawn with matplotlib patches; no data.
BOXES.clear(); PATCHES = []
WPT = TW * 72; HPT = 252; FH = HPT / 72
fig = plt.figure(figsize=(TW, FH)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, WPT); ax.set_ylim(0, HPT); ax.axis("off")
box, arr, line, txt = mk_draw(ax, PATCHES)
EX0, EX1, DX0, DX1, OX0, OX1 = 100, 190, 270, 360, 374, WPT - 0.6
EC, DC = (EX0 + EX1) / 2, (DX0 + DX1) / 2
ROW = [216 - 48 * i for i in range(DEPTH)]                    # encoder/decoder stage rows (top = full resolution)
AY = [r - 24 for r in ROW]                                   # AHP-Fusion rows
YB = AY[-1] - 26                                             # bottleneck row
txt(EC, 240, "Encoder", fontweight="bold"); txt(DC, 240, "Decoder", fontweight="bold")
box(0, 57, ROW[0], 26, "Input RGB\n256×256×3")
box(61, 95, ROW[0], 16, "MLALF", fc=C_ML, bold=True); arr((57, ROW[0]), (61, ROW[0])); arr((95, ROW[0]), (EX0, ROW[0]))
for i in range(DEPTH):
    box(EX0, EX1, ROW[i], 15, f"{CH[i]} ch, {RES[i]}×{RES[i]}", fc=C_ENC)
    box(EX0 + 8, EX1 - 8, AY[i], 14, "AHP-Fusion ↓2", fc=C_AHP)
    arr((EC, ROW[i] - 7.5), (EC, AY[i] + 7))
    if i + 1 < DEPTH: arr((EC, AY[i] - 7), (EC, ROW[i + 1] + 7.5))
    box(DX0, DX1, ROW[i], 15, f"{CH[i]} ch, {RES[i]}×{RES[i]}", fc=C_DEC)
    arr((EX1, ROW[i]), (DX0, ROW[i]))                        # skip connection (concatenation)
    if i + 1 < DEPTH:
        arr((DC, ROW[i + 1] + 7.5), (DC, ROW[i] - 7.5)); txt(DC + 4, (ROW[i] + ROW[i + 1]) / 2, "↑×2", ha="left")
txt((EX1 + DX0) / 2, ROW[0] + 3, "skip connection", fontsize=8, color="#444444", va="bottom")
BX0, BX1 = (EX1 + DX0) / 2 - 36, (EX1 + DX0) / 2 + 36
box(BX0, BX1, YB, 15, f"{CH[DEPTH]} ch, {RES[DEPTH]}×{RES[DEPTH]}", fc=C_ENC)
txt((BX0 + BX1) / 2, YB - 13, "bottleneck", style="italic", color="#444444")
line([(EC, AY[-1] - 7), (EC, YB)]); arr((EC, YB), (BX0, YB))
line([(BX1, YB), (DC, YB)]); arr((DC, YB), (DC, ROW[-1] - 7.5)); txt(DC + 4, (YB + ROW[-1]) / 2, "↑×2", ha="left")
# output head
box(OX0, OX1, ROW[0], 24, "1×1 conv\n+ sigmoid"); arr((DX1, ROW[0]), (OX0, ROW[0]))
YP, YT, YA = ROW[1] + 4, ROW[2] + 8, ROW[3] - 2
box(OX0, OX1, YP, 24, "probability\nmap 256×256"); arr(((OX0 + OX1) / 2, ROW[0] - 12), ((OX0 + OX1) / 2, YP + 12))
box(OX0, OX1, YT, 24, "threshold 0.5\n→ skin mask"); arr(((OX0 + OX1) / 2, YP - 12), ((OX0 + OX1) / 2, YT + 12))
box(OX0, OX1, YA, 36, "APP: optional\npost-processing,\nnot part of eU-Net", ls="--", ec="#555555")
line([(OX0, YP - 6), (OX0 - 7, YP - 6), (OX0 - 7, YA)], ls="--"); arr((OX0 - 7, YA), (OX0, YA), ls="--")   # APP acts on the probability map, in place of the fixed threshold
# key
txt(0, 176, "Blue and grey\nboxes: two\n3×3 conv–ReLU\nlayers\n\nAHP-Fusion ↓2:\nper-channel\nhybrid pooling\n\n↑×2: nearest-\nneighbour\nupsampling\n\n→ into a decoder\nbox: concatenation", ha="left", va="top", linespacing=1.2, color="#333333")
print("box-box overlaps:", overlap_report(PATCHES))
save2(fig, "fig_architecture.png", TW); plt.close(fig)


# ======================================================================= Fig. 2 fig_architecture_pt.png (pretrained hybrid = eU-Net-PT)
# Shows: Architecture of eU-Net-PT: block diagram, MLALF, ImageNet-pretrained MiT-B2 semantic path, full-resolution detail path down-sampled by the spatial-channel AHP-Fusion, U-Net decoder, 1x1 conv + sigmoid; APP dashed as optional.
# Methods: fig_architecture_pt.png
# 1. Schematic of HybridEUNet(hr='ahp2', mlalf=True) as written in eunet_revision.py (redrawn from the earlier hybrid diagram, relabelled); matplotlib patches, no data.
BOXES.clear(); PATCHES = []
S = 11                                    # vertical offset of the semantic path above the detail path
YTOP = 76 + S; FH = YTOP * 4.5 / 76
fig = plt.figure(figsize=(TW, FH)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, YTOP); ax.axis("off")
def box(x, y, w, h, t_, fc=C_W, ls="-", bold=False, ec="#333333"):
    p = FancyBboxPatch((x, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.6", fc=fc, ec=ec, lw=0.8, ls=ls, zorder=2); ax.add_patch(p)
    tt = ax.text(x + w / 2, y, t_, ha="center", va="center", fontsize=8, zorder=3, fontweight="bold" if bold else "normal", linespacing=1.15)
    BOXES.append((p, tt)); PATCHES.append((t_.split("\n")[0], x, y - h / 2, x + w, y + h / 2))
def arr(p0, p1, ls="-"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=7, lw=0.8, color="#333333", ls=ls, zorder=1, shrinkA=0, shrinkB=0))
def line(pts, ls="-"):
    xs, ys = zip(*pts); ax.plot(xs, ys, color="#333333", lw=0.8, ls=ls, zorder=1, solid_capstyle="butt")
def txt(x, y, s_, **k):
    k.setdefault("fontsize", 8); k.setdefault("ha", "center"); k.setdefault("va", "center"); return ax.text(x, y, s_, **k)
YI = 40 + S
box(0.3, YI, 10.5, 11, "Input RGB\n256×256\nin [0,1]")
box(11.9, YI, 7.6, 7, "MLALF", fc=C_ML, bold=True); arr((10.8, YI), (11.9, YI))
BX = 15.7; YN = 53 + S
box(20.0, YN, 12.9, 7.5, "ImageNet\nnormalisation")
line([(BX, YI + 3.5), (BX, YN)]); arr((BX, YN), (20.0, YN))
EX0, EW, EY0, EY1 = 33.8, 14.8, 39.5 + S, 67.8 + S
ax.add_patch(FancyBboxPatch((EX0, EY0), EW, EY1 - EY0, boxstyle="round,pad=0,rounding_size=0.8", fc="#EEF3FA", ec="#333333", lw=0.8, zorder=0))
txt(EX0, 72.3 + S, "MiT-B2 encoder\n(ImageNet-pretrained)", ha="left", linespacing=1.1)
SX = EX0 + 0.7; SW = 13.4; SC_ = SX + SW / 2; SR = SX + SW
stages = [("1/4, 64 ch", 43.5 + S), ("1/8, 128 ch", 50.5 + S), ("1/16, 320 ch", 57.5 + S), ("1/32, 512 ch", 64.5 + S)]
for t_, y in stages: box(SX, y, SW, 5, t_, fc=C_ENC)
for (t0, y0), (t1, y1) in zip(stages[:-1], stages[1:]): arr((SC_, y0 + 2.5), (SC_, y1 - 2.5))
arr((32.9, YN), (EX0, YN))
txt(EX0 - 0.6, EY0 + 3.2, "semantic\npath", style="italic", color="#444444", ha="right", linespacing=1.1)
YC1, YA1, YC2, YA2 = 8.5, 19.5, 31.0, 44.0
line([(BX, YI - 3.5), (BX, YC1)]); arr((BX, YC1), (18.5, YC1))
box(18.5, YC1, 15.5, 7.5, "CBR×2\n32 ch, 256×256")
box(26.0, YA1, 25.0, 8, "AHP-Fusion ↓2\n(spatial–channel gate)", fc=C_AHP)
arr((30.0, YC1 + 3.75), (31.0, YA1 - 4))
box(36.0, YC2, 15.5, 7.5, "CBR×2\n64 ch, 128×128")
arr((45.0, YA1 + 4), (45.0, YC2 - 3.75))
box(38.0, YA2, 24.6, 11, "AHP-Fusion ↓2\n(spatial–channel gate)\n64 ch, 64×64", fc=C_AHP)
arr((47.5, YC2 + 3.75), (47.5, YA2 - 5.5))
txt(26.25, 2.3, "detail path", style="italic", color="#444444")
DX, DW = 65.2, 13
dec = {"D3": (58.2 + S, 6), "D2": (50.0 + S, 5.5), "D1": (38.75 + S - 0.25, 12.5), "U2": (YC2, 7), "U1": (YC1, 7)}
lab_ = {"D3": "D3: CBR×2\n256 ch", "D2": "D2: CBR×2\n128 ch", "D1": "D1: CBR×2\n64 ch", "U2": "U2: CBR×2\n48 ch", "U1": "U1: CBR×2\n32 ch"}
for k, (y, h) in dec.items(): box(DX, y, DW, h, lab_[k], fc=C_DEC)
line([(SR, 64.5 + S), (DX + DW / 2, 64.5 + S)]); arr((DX + DW / 2, 64.5 + S), (DX + DW / 2, 61.2 + S))
txt(DX + DW / 2 + 0.8, 63.0 + S, "↑×2", ha="left")
arr((SR, 57.5 + S), (DX, 57.5 + S)); arr((SR, 50.5 + S), (DX, 50.5 + S)); arr((SR, 43.5 + S), (DX, 43.5 + S))
arr((62.6, YA2), (DX, YA2)); arr((51.5, YC2), (DX, YC2)); arr((34.0, YC1 - 1), (DX, YC1 - 1))
for (a, b) in [("D3", "D2"), ("D2", "D1"), ("D1", "U2"), ("U2", "U1")]:
    ya, ha_ = dec[a]; yb, hb = dec[b]
    arr((DX + DW - 2.2, ya - ha_ / 2), (DX + DW - 2.2, yb + hb / 2))
    txt(DX + DW + 0.4, (ya - ha_ / 2 + yb + hb / 2) / 2, "↑×2", ha="left")
txt(DX + DW / 2, 2.3, "decoder", style="italic", color="#444444")
box(79.4, YC1, 10.2, 11, "1×1 conv\n+ sigmoid\n→ prob.")
arr((DX + DW, YC1), (79.4, YC1))
box(90.6, YC1, 9.2, 11, "threshold\n0.5\n→ mask")
arr((89.6, YC1), (90.6, YC1))
box(84.3, 25.0, 15.5, 11, "APP (optional,\nnot part of\neU-Net-PT)", ls="--", ec="#555555")
arr((86.5, YC1 + 5.5), (86.5, 19.5), ls="--"); arr((96.5, 19.5), (96.5, YC1 + 5.5), ls="--")
txt(0.3, YTOP - 0.7, "CBR×2 = (3×3 Conv–BN–ReLU)×2\n↑×2 = bilinear upsampling\nconverging arrows =\nchannel concatenation", ha="left", va="top", linespacing=1.3, color="#333333")
txt(99.7, YTOP - 0.7, "eU-Net-PT", ha="right", va="top", fontsize=9, fontweight="bold")
print("box-box overlaps:", [(a[0], b[0]) for i, a in enumerate(PATCHES) for b in PATCHES[i + 1:] if a[1] < b[3] and b[1] < a[3] and a[2] < b[4] and b[2] < a[4]])
save2(fig, "fig_architecture_pt.png", TW); plt.close(fig)


# ======================================================================= Fig. 3 fig_modules.png
# Shows: Module diagrams: (a) MLALF, (b) per-channel AHP-Fusion used in eU-Net, (c) AHP-Fusion with spatial-channel gate used in eU-Net-PT (and M3', M7').
# Methods: fig_modules.png
# 1. Schematics of the classes MLALF (default thresholds and gains), AHPFusion (mode 'free', residual=False, as used in the lightweight U-Net) and AHPFusion2 in eunet_revision.py.
# 2. Drawn with matplotlib patches in point coordinates; no data.
BOXES.clear(); PATCHES = []
def box(ax, x0, x1, y, h, t_, fc=C_W, ls="-", ec="#333333"):
    p = FancyBboxPatch((x0, y - h / 2), x1 - x0, h, boxstyle="round,pad=0,rounding_size=3", fc=fc, ec=ec, lw=0.8, ls=ls, zorder=2); ax.add_patch(p)
    tt = ax.text((x0 + x1) / 2, y, t_, ha="center", va="center", fontsize=8, zorder=3, linespacing=1.15)
    BOXES.append((p, tt)); PATCHES.append((ax, t_.split("\n")[0], x0, y - h / 2, x1, y + h / 2))
def arr(ax, p0, p1, ls="-"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=7, lw=0.8, color="#333333", ls=ls, zorder=1, shrinkA=0, shrinkB=0))
def line(ax, pts, ls="-"):
    xs, ys = zip(*pts); ax.plot(xs, ys, color="#333333", lw=0.8, ls=ls, zorder=1, solid_capstyle="butt")
def txt(ax, x, y, s_, **k):
    k.setdefault("fontsize", 8); k.setdefault("ha", "center"); k.setdefault("va", "center"); return ax.text(x, y, s_, **k)
WPT = TW * 72; Ha, Hb, Hc, Gp = 170, 128, 146, 8; HT = Ha + Hb + Hc + 2 * Gp; FH = HT / 72
fig = plt.figure(figsize=(TW, FH))
axA = fig.add_axes([0, (Hb + Hc + 2 * Gp) / HT, 1, Ha / HT]); axB = fig.add_axes([0, (Hc + Gp) / HT, 1, Hb / HT]); axC = fig.add_axes([0, 0, 1, Hc / HT])
for a_, h_ in [(axA, Ha), (axB, Hb), (axC, Hc)]: a_.set_xlim(0, WPT); a_.set_ylim(0, h_); a_.axis("off")
# ---- (a) MLALF (unchanged)
ax = axA
txt(ax, 1, Ha - 1, "a", fontsize=9, fontweight="bold", ha="left", va="top"); txt(ax, 14, Ha - 1, "MLALF", fontsize=9, ha="left", va="top")
YT, YM, YD = 136, 92, 42
box(ax, 0, 40, YT, 26, "B =\nmean(I)"); box(ax, 0, 40, YM, 22, "Input I"); arr(ax, (20, YM + 11), (20, YT - 13))
box(ax, 48, 146, YT, 36, "G = 1.5 if B < 0.40\nG = 0.7 if B > 0.70\nG = 1 otherwise", fc=C_ML); arr(ax, (40, YT), (48, YT))
box(ax, 72, 122, YM, 18, "clip(I·G)"); arr(ax, (97, YT - 18), (97, YM + 9)); arr(ax, (40, YM), (72, YM))
box(ax, 130, 190, YM, 36, "2 × (3×3\nconv–ReLU),\n16 ch"); arr(ax, (122, YM), (130, YM))
br = [(YT, 36, "Global: GAP →\nFC–ReLU → FC–sigmoid\n→ A₁ (scalar)"), (YM, 36, "Local: 3×3 conv–ReLU\n→ 1×1 conv–sigmoid\n→ A₂ (map)"),
      (YD, 46, "Detail: dilated 3×3\nconv (d = 2)–ReLU →\n1×1 conv–sigmoid\n→ A₃ (map)")]
SPx, BR0, BR1, BUS, O0, O1 = 196, 203, 309, 315, 322, 380
line(ax, [(190, YM), (SPx, YM)]); line(ax, [(SPx, YD), (SPx, YT)])
for k, (y, h, t_) in enumerate(br):
    box(ax, BR0, BR1, y, h, t_, fc=C_ML); arr(ax, (SPx, y), (BR0, y))
    box(ax, O0, O1, y, 30, f"O{'₁₂₃'[k]} = I ⊙ A{'₁₂₃'[k]}\n+ I")
    arr(ax, (BR1, y - 5), (O0, y - 5)); arr(ax, (BUS, y + 5), (O0, y + 5), ls=":")
YB = 4
line(ax, [(20, YM - 11), (20, YB), (BUS, YB), (BUS, YT + 5)], ls=":")
txt(ax, 118, YB + 2.5, "original input I (not the gain-corrected image)", color="#444444", va="bottom")
line(ax, [(O1, YT), (386, YT), (386, YD), (O1, YD)]); line(ax, [(O1, YM), (386, YM)])
box(ax, 392, WPT - 0.6, YM, 50, "mean of\nO₁, O₂, O₃,\nclip to\n[0, 1]"); arr(ax, (386, YM), (392, YM))
# ---- (b) AHP-Fusion with per-channel weights (eU-Net)
ax = axB
txt(ax, 1, Hb - 1, "b", fontsize=9, fontweight="bold", ha="left", va="top"); txt(ax, 14, Hb - 1, "AHP-Fusion with per-channel weights (eU-Net)", fontsize=9, ha="left", va="top")
YU, YMb, YL, YTL, YBL = 80, 52, 24, 104, 3
box(ax, 0, 44, YMb, 28, "Feature X\n(C ch)")
box(ax, 50, 96, YU, 34, "P_max =\nMaxPool\n2×2(X)", fc=C_AHP); box(ax, 50, 96, YL, 34, "P_avg =\nAvgPool\n2×2(X)", fc=C_AHP)
line(ax, [(20, YMb + 13), (20, YU)]); arr(ax, (20, YU), (50, YU)); line(ax, [(20, YMb - 13), (20, YL)]); arr(ax, (20, YL), (50, YL))
box(ax, 106, 172, YMb, 40, "[GAP(P_max) ‖\nGAP(P_avg)],\n2C values")
arr(ax, (96, YU - 8), (106, YMb + 12)); arr(ax, (96, YL + 8), (106, YMb - 12))
box(ax, 180, 272, YMb, 52, "FC (2C → C/4)\n–ReLU–\nFC (C/4 → 2C)\n→ sigmoid → α, β")
arr(ax, (172, YMb), (180, YMb))
F0, F1 = 280, 364
box(ax, F0, F1, YMb, 40, "F = α ⊙ P_max\n+ β ⊙ P_avg\n(α, β per channel)", fc=C_AHP)
arr(ax, (272, YMb), (F0, YMb))
FX = (F0 + F1) / 2
line(ax, [(73, YU + 17), (73, YTL), (FX, YTL)], ls=":"); arr(ax, (FX, YTL), (FX, YMb + 20), ls=":")
line(ax, [(73, YL - 17), (73, YBL), (FX, YBL)], ls=":"); arr(ax, (FX, YBL), (FX, YMb - 20), ls=":")
txt(ax, 229, YTL + 2.5, "P_max", color="#444444", va="bottom"); txt(ax, 229, YBL + 2.5, "P_avg", color="#444444", va="bottom")
box(ax, 372, WPT - 0.6, YMb, 80, "1×1 conv\n(C → C/4)\n→ 3×3 conv\n(C/4 → C)\n→ BN → ReLU\n→ output Y")
arr(ax, (F1, YMb), (372, YMb))
# ---- (c) AHP-Fusion with spatial-channel gate (eU-Net-PT; M3', M7')
ax = axC
txt(ax, 1, Hc - 1, "c", fontsize=9, fontweight="bold", ha="left", va="top"); txt(ax, 14, Hc - 1, "AHP-Fusion with spatial–channel gate (eU-Net-PT)", fontsize=9, ha="left", va="top")
YU, YMb, YL, YTL, YBL = 96, 64, 32, 123, 4
box(ax, 0, 40, YMb, 26, "Feature\nX")
box(ax, 52, 98, YU, 36, "P_max =\nMaxPool\n2×2(X)", fc=C_AHP); box(ax, 52, 98, YL, 36, "P_avg =\nAvgPool\n2×2(X)", fc=C_AHP)
line(ax, [(20, YMb + 13), (20, YU)]); arr(ax, (20, YU), (52, YU)); line(ax, [(20, YMb - 13), (20, YL)]); arr(ax, (20, YL), (52, YL))
L0, L1 = 110, 212
box(ax, L0, L1, YU, 46, "channel logit z_c =\nFC(ReLU(FC(\n[GAP(P_max) ‖\nGAP(P_avg)])))")
box(ax, L0, L1, YL, 46, "spatial logit m =\nConv3×3(ReLU(\nConv1×1(\n[P_max ‖ P_avg])))")
arr(ax, (98, YU), (L0, YU)); arr(ax, (98, YL), (L0, YL)); arr(ax, (98, YU - 10), (L0, YL + 14)); arr(ax, (98, YL + 10), (L0, YU - 14))
G0, G1 = 224, 286
box(ax, G0, G1, YMb, 48, "gate s =\nσ(z_c + m),\nper channel\n& pixel")
arr(ax, (L1, YU - 10), (G0 + 8, YMb + 24)); arr(ax, (L1, YL + 10), (G0 + 8, YMb - 24))
F0, F1 = 298, 368
box(ax, F0, F1, YMb, 36, "F = s ⊙ P_max\n+ (1 − s)\n⊙ P_avg", fc=C_AHP); arr(ax, (G1, YMb), (F0, YMb))
FX = (F0 + F1) / 2
line(ax, [(75, YU + 18), (75, YTL), (FX, YTL)], ls=":"); arr(ax, (FX, YTL), (FX, YMb + 18), ls=":")
line(ax, [(75, YL - 18), (75, YBL), (FX, YBL)], ls=":"); arr(ax, (FX, YBL), (FX, YMb - 18), ls=":")
txt(ax, 255, YTL + 2.5, "P_max", color="#444444", va="bottom"); txt(ax, 255, YBL + 2.5, "P_avg", color="#444444", va="bottom")
box(ax, 378, WPT - 0.6, YMb, 84, "Y = ReLU(\nF + R(F)),\nR = Conv3×3\n–BN–ReLU\n–Conv3×3–BN\n(last BN\ninit. at zero)")
arr(ax, (F1, YMb), (378, YMb))
print("box-box overlaps:", [(a[1], b[1]) for i, a in enumerate(PATCHES) for b in PATCHES[i + 1:] if a[0] is b[0] and a[2] < b[4] and b[2] < a[4] and a[3] < b[5] and b[3] < a[5]])
save2(fig, "fig_modules.png", TW); plt.close(fig)


# ======================================================================= Fig. 4 fig_comparison_sota.png
SCRATCH = ["M1", "M7", "UNETPP"]
PRETR = (["UNETPPI"] if has("UNETPPI", "FSD") else []) + ["DLV3", "SEGF", "PT0", "PT"]
COMP = SCRATCH + PRETR
PP.to_csv(O + "pixel_pooled_per_split.csv", index=False); PPS.to_csv(O + "pixel_pooled_summary.csv", index=False)
print(PPS[PPS.key.isin(COMP)].pivot(index="model", columns="dataset", values="dice_mean").round(4).loc[[LAB(k) for k in COMP], DS4].to_string())
def dotpanel(ax, ds, keys, metric="dice", ticks=False, sep=None):
    for i, k in enumerate(keys):
        s = PPS[(PPS.dataset == ds) & (PPS.key == k)]
        if s.empty:
            ax.text(i, 0.5, "n.d.", transform=ax.get_xaxis_transform(), ha="center", va="center", fontsize=8, color="#6B6B6B"); continue
        s = s.iloc[0]; pts = PP[(PP.dataset == ds) & (PP.key == k)].sort_values("split")[metric].to_numpy()
        ax.scatter(i + np.array([-0.2, 0, 0.2])[:len(pts)], pts, s=7, color="#9A9A9A", zorder=2, linewidths=0)
        ax.errorbar(i, s[metric + "_mean"], yerr=s[metric + "_sd"], fmt="none", ecolor=EDGE, elinewidth=0.8, capsize=2, capthick=0.8, zorder=3)
        ax.scatter(i, s[metric + "_mean"], zorder=4, **mstyle(k))
    if sep is not None: ax.axvline(sep, color="#AAAAAA", lw=0.8, ls=":")
    ax.set_xticks(range(len(keys)))
    if ticks: ax.set_xticklabels([LAB(k) for k in keys])
    else: ax.set_xticklabels([]); ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, len(keys) - 0.4); ax.margins(y=0.08)
    ax.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5, 10]))
# Shows: Comparison: dot plot of pixel-pooled Dice per model on FSD, Pratheepan, TDSD and external HGR1. eU-Net-PT and its variant are highest everywhere; eU-Net (M7) is above U-Net (M1) on all four sets.
# Methods: fig_comparison_sota.png
# 1. Per-image TP, FP, FN (results_per_image_sd4_tta.csv; HGR1: external_HGR1_sd4.csv, 899 images never used in training) summed per model and split.
# 2. Pixel-pooled Dice = 2TP/(2TP+FP+FN) per split, for each of the 3 random 70/15/15 splits (one trained model per split).
# 3. Large marker = mean over the 3 splits, error bar = SD over the 3 splits, grey dots = the 3 per-split values.
# 4. Dotted line separates networks trained from scratch from networks with an ImageNet-pretrained encoder; UNet++ (ImageNet) is drawn only when its results are in the data files.
fig, axs = plt.subplots(1, 4, figsize=(TW, 2.9), layout="constrained")
for ax, ds in zip(axs, DS4):
    dotpanel(ax, ds, COMP, sep=len(SCRATCH) - 0.5); ax.set_title("HGR1 (external)" if ds == "HGR1" else ds, loc="left")
axs[0].set_ylabel("Pixel-pooled Dice")
fig.legend(handles=[handle(k) for k in SCRATCH], loc="outside lower left", ncol=2, columnspacing=1.2, title="Trained from scratch", alignment="left", handletextpad=0.3)
fig.legend(handles=[handle(k) for k in PRETR], loc="outside lower right", ncol=2, title="ImageNet-pretrained encoder", alignment="left", handletextpad=0.3, columnspacing=1.2)
for a, l in zip(axs, "abcd"): letter2(a, l)
save2(fig, "fig_comparison_sota.png", TW); plt.close(fig)


# ======================================================================= Fig. 5 tests behind fig_paired_differences.png
TESTS = {"a": ("M7", ["M1", "UNETPP"] + (["UNETPPI"] if has("UNETPPI", "FSD") else []) + ["DLV3", "SEGF"], DS4),
         "b": (None, [("M2", "M1"), ("M3", "M1"), ("M7", "M1"), ("M8", "M7"), ("M7p", "M7")], DS3),
         "c": ("PT", ["SEGF", "DLV3", "UNETPP"] + (["UNETPPI"] if has("UNETPPI", "FSD") else []) + ["PT0"], DS4)}
FOREST = {}
for pan, (a0, comps, dss) in TESTS.items():
    rows = []
    for ds in dss:
        for c in comps:
            a, b = (a0, c) if a0 else c
            if not (has(a, ds) and has(b, ds)): continue
            mine = paired(a, b, ds); f = from_file(a, b, ds) if ds != "HGR1" else None
            r = dict(f) if f is not None else {k: mine[k] for k in ["n", "mean_diff", "ci_lo", "ci_hi", "wilcoxon_p"]}
            r.update(panel=pan, dataset=ds, a=a, b=b, comparison=f"{LAB(a)} - {LAB(b)}",
                     source="paired_tests_sd4_tta.csv" if f is not None else ("computed from external_HGR1_sd4.csv" if ds == "HGR1" else "computed from results_per_image_sd4_tta.csv"),
                     wilcoxon_p_unrounded=mine["wilcoxon_p"])
            r["significant"] = sig(r); rows.append(r)
    FOREST[pan] = pd.DataFrame(rows)[["panel", "dataset", "comparison", "a", "b", "n", "mean_diff", "ci_lo", "ci_hi", "wilcoxon_p", "wilcoxon_p_unrounded", "significant", "source"]]
FOREST["a"].to_csv(O + "forest_eunet_vs_baselines.csv", index=False)
FOREST["b"].to_csv(O + "forest_light_ladder.csv", index=False)
FOREST["c"].to_csv(O + "forest_eunet_pt_vs_baselines.csv", index=False)


# ======================================================================= Fig. 5 fig_paired_differences.png
from matplotlib.ticker import FuncFormatter
ROWLAB = {"a": lambda r: LAB(r.b), "c": lambda r: LAB(r.b).replace("eU-Net-PT w/o MLALF & AHP-Fusion", "w/o MLALF & AHP-F."),
          "b": lambda r: {("M2", "M1"): "M2 − M1 (+MLALF)", ("M3", "M1"): "M3 − M1 (+AHP-F.)", ("M7", "M1"): "M7 − M1 (eU-Net)",
                          ("M8", "M7"): "M8 − M7 (+APP)", ("M7p", "M7"): "M7′ − M7 (gate)"}[(r.a, r.b)]}
ROWCOL = {"a": lambda r: COLR(r.b), "c": lambda r: COLR(r.b), "b": lambda r: {"M8": "#555555"}.get(r.a, COLR(r.a))}
FMT = FuncFormatter(lambda v, p: "0" if abs(v) < 1e-12 else f"{v:.2f}".replace("-", "−"))
def forest(ax, T, pan):
    y = 0; yt, yl, heads = [], [], []
    for ds in [d for d in DS4 if d in set(T.dataset)]:
        sub = T[T.dataset == ds]
        heads.append(ax.text(0.0, y, f"{ds} (n = {int(sub.n.iloc[0])})", transform=ax.get_yaxis_transform(), ha="left", va="center", fontweight="bold", fontsize=8))
        y += 1
        for _, r in sub.iterrows():
            c = ROWCOL[pan](r); fill = bool(r.significant)
            ax.plot([r.ci_lo, r.ci_hi], [y, y], color=c, lw=1.4, solid_capstyle="butt", zorder=2)
            ax.scatter(r.mean_diff, y, marker="o", s=22, facecolor=c if fill else "white", edgecolor=EDGE if fill else c, linewidths=EDGE_LW if fill else 1.1, zorder=3)
            yt.append(y); yl.append(ROWLAB[pan](r)); y += 1
        y += 0.3
    ax.axvline(0, color="#444444", lw=0.8, zorder=1)
    ax.set_yticks(yt); ax.set_yticklabels(yl); ax.set_ylim(y - 0.3 - 0.4, -0.6)
    ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    lo, hi = min(T.ci_lo.min(), 0), max(T.ci_hi.max(), 0); pad = (hi - lo) * 0.06; ax.set_xlim(lo - pad, hi + pad)
    ax.xaxis.set_major_locator(MaxNLocator(3, steps=[1, 2, 5, 10])); ax.xaxis.set_major_formatter(FMT)
    return heads, y - 0.7 + 0.6
# Shows: Paired differences: forest plot of per-image Dice differences with 95% CIs; (a) eU-Net vs baselines, (b) lightweight steps, (c) eU-Net-PT vs baselines, per dataset. eU-Net beats U-Net (M1) on all four sets; eU-Net-PT beats all baselines except SegFormer-B2 on TDSD and its own variant w/o modules.
# Methods: fig_paired_differences.png
# 1. Per-image Dice differences paired by dataset, split and image, pooled over the 3 splits (n = image-split pairs).
# 2. FSD, Pratheepan, TDSD: mean, 95% bootstrap CI and two-sided Wilcoxon p taken from paired_tests_sd4_tta.csv; HGR1: computed here from external_HGR1_sd4.csv per image with the same method (5000 resamples of the mean, seed 0, percentile CI).
# 3. Filled marker = significant (CI excludes 0 AND Wilcoxon p < 0.05); open marker = not significant.
# 4. Every plotted test is in forest_eunet_vs_baselines.csv (a), forest_light_ladder.csv (b) and forest_eunet_pt_vs_baselines.csv (c).
PITCH, TOPM, XLAB, MID = 0.125, 0.30, 0.64, 0.22
FH = TOPM + PITCH * max(SP_ for SP_ in [21.2]) + XLAB + MID + PITCH * 18.6 + XLAB
fig = plt.figure(figsize=(TW, FH))
axs = {p: fig.add_axes([0.1, 0.1, 0.3, 0.3]) for p in "abc"}
H_, SP = {}, {}
for pan in "abc": H_[pan], SP[pan] = forest(axs[pan], FOREST[pan], pan)
FH = TOPM + PITCH * max(SP["a"], SP["c"]) + XLAB + MID + PITCH * SP["b"] + XLAB; fig.set_size_inches(TW, FH)
axs["a"].set_xlabel("Δ Dice per image\n(eU-Net − comparator)"); axs["b"].set_xlabel("Δ Dice per image\n(model − reference)"); axs["c"].set_xlabel("Δ Dice per image\n(eU-Net-PT − comparator)")
fig.canvas.draw(); rr = fig.canvas.get_renderer(); ipt = 1 / fig.dpi
wt = {p: max(max(t.get_window_extent(rr).width for t in axs[p].get_yticklabels()), max(h.get_window_extent(rr).width for h in H_[p])) * ipt for p in "abc"}
gap, lm, rm = 0.30, 0.02, 0.10
colw = (TW - lm - rm - gap) / 2
place = {"a": (lm, TOPM), "c": (lm + colw + gap, TOPM), "b": (lm, TOPM + PITCH * max(SP["a"], SP["c"]) + XLAB + MID)}
title = {"a": "eU-Net vs comparators", "b": "Lightweight steps", "c": "eU-Net-PT vs comparators"}
for p in "abc":
    x, ytop = place[p]; w = wt[p]; x0 = x + w + 4 / 72; wd = colw - w - 4 / 72; h = PITCH * SP[p]
    axs[p].set_position([x0 / TW, (FH - ytop - h) / FH, wd / TW, h / FH])
    for t in H_[p]: t.set_x(-(w + 4 / 72) / wd)
    fig.text(x / TW, 1 - (ytop - 0.28) / FH, p, fontsize=PL, fontweight="bold", va="top")
    fig.text((x + 0.16) / TW, 1 - (ytop - 0.28) / FH, title[p], fontsize=9, va="top")
sig_h = [Line2D([], [], ls="none", marker="o", markerfacecolor="#666666", markeredgecolor=EDGE, markeredgewidth=EDGE_LW, label="significant: 95% CI excludes 0\nand Wilcoxon p < 0.05"),
         Line2D([], [], ls="none", marker="o", markerfacecolor="white", markeredgecolor="#666666", markeredgewidth=1.1, label="not significant")]
xb, yb = place["b"]
fig.legend(handles=sig_h, loc="upper left", bbox_to_anchor=((lm + colw + gap) / TW, 1 - (yb + 0.05) / FH), ncol=1, handletextpad=0.4, labelspacing=0.8, borderaxespad=0)
save2(fig, "fig_paired_differences.png", TW); plt.close(fig)


# ======================================================================= Fig. 6 fig_efficiency.png
EKEYS = ["M1", "M2", "M3", "M7", "M3p", "M7p", "UNETPP", "UNETPPI", "DLV3", "SEGF", "PT0", "PT"]
rows = []
for k in EKEYS:
    e = EFF[EFF.net == MODEL[k][6]]
    acc = PPS[(PPS.key == k) & PPS.dataset.isin(DS3)]
    if e.empty or len(acc) < 3: continue
    e = e.iloc[0]
    rows.append(dict(key=k, model=LAB(k), net=MODEL[k][6], params_M=e.params_M, gflops=e.gflops, latency_ms_b1=e.latency_ms_b1,
                     images_per_s_b16=e.images_per_s_b16, device=e.device, **{f"dice_{d}": acc[acc.dataset == d].dice_mean.iloc[0] for d in DS3},
                     dice_mean3=acc.dice_mean.mean()))
ET = pd.DataFrame(rows); ET.to_csv(O + "efficiency_table.csv", index=False)
print(ET.drop(columns=["key", "device"]).round(4).to_string())
# Shows: Efficiency: scatter of mean Dice (FSD, Pratheepan, TDSD) against parameters, GFLOPs and T4 latency for 11 networks. eU-Net (M7): 0.9064 at 8.162 M, 7.9 ms; eU-Net-PT: 0.9328 at 27.76 M, 21.5 ms; UNet++: 0.9093 at 39.35 M.
# Methods: fig_efficiency.png
# 1. y = mean over FSD, Pratheepan and TDSD of the pixel-pooled test Dice (each the mean over the 3 splits; results_per_image_sd4_tta.csv).
# 2. x = parameters (M), GFLOPs at 256 x 256 and batch-1 latency (ms) on a Tesla T4, all from efficiency_v24.csv (same routine for every network).
# 3. M3 is drawn on top of eU-Net (M7), which it nearly coincides with in a and b. Networks without test results (UNet++ with ImageNet encoder so far) are left out; log-scaled x axes.
fig, axs = plt.subplots(1, 3, figsize=(TW, 3.15), sharey=True, layout="constrained")
for _, r in ET.iterrows():
    for ax, xc in zip(axs, ["params_M", "gflops", "latency_ms_b1"]):
        ax.scatter(r[xc], r.dice_mean3, zorder={"M7": 4, "M3": 5}.get(r.key, 3), **mstyle(r.key))  # M3 drawn over the larger eU-Net marker it nearly coincides with
def logticks(ax, vals):
    lo, hi = min(vals), max(vals); cand = [1, 2, 5, 10, 20, 30, 50, 100, 200, 500]
    t = [c for c in cand if lo / 1.4 <= c <= hi * 1.4]
    ax.set_xscale("log"); ax.set_xlim(lo / 1.35, hi * 1.35)
    ax.xaxis.set_major_locator(FixedLocator(t)); ax.xaxis.set_major_formatter(FixedFormatter([str(v) for v in t])); ax.xaxis.set_minor_locator(NullLocator())
for ax, xc, xl in zip(axs, ["params_M", "gflops", "latency_ms_b1"], ["Parameters (M)", "GFLOPs (256 × 256 input)", "Latency, batch 1, T4 (ms)"]):
    logticks(ax, ET[xc]); ax.set_xlabel(xl)
axs[0].set_ylabel("Mean pixel-pooled Dice\n(FSD, Pratheepan, TDSD)"); axs[0].margins(y=0.08)
fig.legend(handles=[handle(k) for k in ET.key], loc="outside lower center", ncol=4, handletextpad=0.3, columnspacing=1.0)
letter2(axs[0], "a")
for a, l in zip(axs[1:], "bc"): letter2(a, l, dx_pt=-12)
save2(fig, "fig_efficiency.png", TW); plt.close(fig)


# ======================================================================= Fig. 7 fig_failure_cases.png
# chosen cases: (dataset, image); position in the mosaic follows from the rank of the image among the 12 worst (column-major, 6 rows x 2 columns)
CHOSEN = [("a", "FSD", "original_images/0278.jpeg", "face with sunglasses entirely missed"),
          ("b", "FSD", "original_images/0245.jpeg", "skin under a water splash missed"),
          ("c", "Pratheepan", "Pratheepan_Dataset/FacePhoto/obama_family.jpg", "group photograph, many small skin regions"),
          ("d", "Pratheepan", "Pratheepan_Dataset/FacePhoto/one-family.jpg", "group scene, small arms and faces; skin-coloured wood at lower right"),
          ("e", "TDSD", "ibtd/0465.jpg", "face of a large skin-coloured doll predicted as skin"),
          ("f", "TDSD", "ibtd/0104.jpg", "coarse, blocky ground truth leaves facial skin unannotated")]
w12 = FC[(FC.net == "mlalf_ahp") & (FC.split == 0)]
rows = []
for L, ds, img, note in CHOSEN:
    g = w12[w12.dataset == ds].sort_values("dice").reset_index(drop=True); i = int(g.index[g.image == img][0]); r = g.iloc[i]
    rows.append(dict(panel=L, dataset=ds, image=img, dice=r.dice, fp_share=r.fp_share, fn_share=r.fn_share, brightness=r.brightness,
                     rank_among_12_worst=i + 1, mosaic=f"failures_{ds}_M7.jpg", mosaic_row=i % 6, mosaic_col=i // 6, note=note))
CH = pd.DataFrame(rows); CH.to_csv(O + "failure_cases_chosen.csv", index=False)
print(CH.drop(columns=["note"]).round(4).to_string())
# Shows: Failure cases of eU-Net: six input / ground truth / prediction triplets, two per dataset (FSD, Pratheepan, TDSD), Dice 0.00 to 0.79 printed on each prediction.
# Methods: fig_failure_cases.png
# 1. Six eU-Net (M7) test images of split 0, two per dataset, chosen among each dataset's 12 lowest-Dice images (failure_cases_sd4.csv, net mlalf_ahp).
# 2. Tiles (256 x 256 px: input, ground truth, prediction) cropped unchanged from the provided mosaics failures_<dataset>_M7.jpg; the mosaic position follows from the image's rank (6 rows x 2 columns, column-major).
# 3. Prediction colours as rendered in the mosaics: white = true positive, red = false positive, blue = false negative, black = true negative.
# 4. The small Dice number burnt into each prediction tile (a black corner holding only that text) was blanked and re-typeset at 8 pt from failure_cases_sd4.csv, rounded to 2 decimals; no segmentation pixel was changed.
if all(os.path.exists(D + f"failures_{ds}_M7.jpg") for ds in DS3):   # mosaics from eunet.failure_cases() contain dataset images and are not redistributed
    mos = {ds: np.asarray(Image.open(D + f"failures_{ds}_M7.jpg").convert("RGB")) for ds in DS3}
    Lm, g_, Rm, top, bot = 0.24, 0.10, 0.02, 0.20, 0.30
    t = (TW - Lm - g_ - Rm) / 6; FH = top + 3 * t + bot
    fig = plt.figure(figsize=(TW, FH))
    heads = ["Input", "Ground truth", "Prediction"]
    for k, r in CH.iterrows():
        rr, cc = k // 2, k % 2
        for tt in range(3):
            x0 = Lm + cc * (3 * t + g_) + tt * t; y0 = bot + (2 - rr) * t
            ax = fig.add_axes([x0 / TW, y0 / FH, t * 0.985 / TW, t * 0.985 / FH])
            im = mos[r.dataset][r.mosaic_row * 256:(r.mosaic_row + 1) * 256, r.mosaic_col * 768 + tt * 256: r.mosaic_col * 768 + (tt + 1) * 256].copy()
            if tt == 2:
                reg = im[4:30, 3:60].astype(int)
                green = (reg[:, :, 1] > reg[:, :, 0] + 30) & (reg[:, :, 1] > reg[:, :, 2] + 30)
                assert ((reg.sum(2) > 90) & ~green).sum() == 0, f"corner of {r.image} holds more than the Dice text"
                im[4:30, 3:60] = 0
                ax.text(0.03, 0.97, f"{r.dice:.2f}", transform=ax.transAxes, ha="left", va="top", fontsize=8, color="#22DD22")
            ax.imshow(im, interpolation="none"); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values(): s.set_visible(True); s.set_linewidth(0.8); s.set_color("#666666")
            if rr == 0: ax.set_title(heads[tt], loc="center", fontsize=8, pad=3)
            if tt == 0:
                ax.text(0.03, 0.97, r.panel, transform=ax.transAxes, ha="left", va="top", fontsize=PL, fontweight="bold",
                        bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
                if cc == 0: ax.set_ylabel(r.dataset, fontsize=9, labelpad=4)
    h = [Patch(facecolor="white", edgecolor="#333333", lw=0.8, label="true positive (skin)"), Patch(facecolor=(1, 0, 0), label="false positive"),
         Patch(facecolor=(0, 0, 1), label="false negative"), Patch(facecolor="black", label="true negative")]
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0), handlelength=1.4, columnspacing=1.6, borderaxespad=0.2)
    save2(fig, "fig_failure_cases.png", TW); plt.close(fig)
else:
    print("fig_failure_cases.png skipped: run eunet.failure_cases() and copy results/failures_<dataset>_mlalf_ahp_sd4.jpg to data/failures_<dataset>_M7.jpg")


# ======================================================================= Fig. 8 fig_failure_stats.png
FNETS = [("M7", "mlalf_ahp", "eU-Net"), ("PT", "hyb_mlalf_ahp2", "eU-Net-PT"), ("SEGF", "segformer_b2", "SegFormer-B2")]
fc = FC[FC.split == 0].copy(); fc["fp_of_err"] = fc.fp_share / (fc.fp_share + fc.fn_share)
rows = []
for ds in DS3:
    for k, net, short in FNETS:
        x = fc[(fc.dataset == ds) & (fc.net == net)]
        rows.append(dict(dataset=ds, net=net, model=LAB(k), n_images=len(x), mean_fp_share=x.fp_share.mean(), mean_fn_share=x.fn_share.mean(),
                         n_fp_gt_fn=int((x.fp_share > x.fn_share).sum()), median_fp_of_error=x.fp_of_err.median(),
                         worst_dice=x.dice.min(), median_dice=x.dice.median(), median_brightness=x.brightness.median(), median_skin_share=x.skin_share.median()))
FS = pd.DataFrame(rows); FS.to_csv(O + "failure_stats.csv", index=False)
print(FS.round(4).to_string())
# Shows: Failure composition: stacked bars of mean FP and FN pixel share on the 12 worst test images per dataset for eU-Net, eU-Net-PT, SegFormer-B2. Mean FN exceeds FP on FSD for eU-Net and eU-Net-PT; FP exceeds FN on TDSD for all three.
# Methods: fig_failure_stats.png
# 1. For each dataset and network, its own 12 lowest-Dice test images of split 0 (failure_cases_sd4.csv; nets mlalf_ahp = eU-Net, hyb_mlalf_ahp2 = eU-Net-PT, segformer_b2).
# 2. Bar = mean over those 12 images of false-positive (lower part) and false-negative (upper part) pixels, as % of image pixels.
# 3. Pratheepan has only 12 test images in split 0, so all of them are shown.
fig, ax = plt.subplots(figsize=(SC, 2.7), layout="constrained"); xs, xl = [], []; x = 0
for ds in DS3:
    for k, net, short in FNETS:
        r = FS[(FS.dataset == ds) & (FS.net == net)].iloc[0]
        ax.bar(x, 100 * r.mean_fp_share, color=(1, 0, 0), width=0.75, edgecolor="none")
        ax.bar(x, 100 * r.mean_fn_share, bottom=100 * r.mean_fp_share, color=(0, 0, 1), width=0.75, edgecolor="none")
        xs.append(x); xl.append(short.replace("SegFormer-B2", "SegF.-B2")); x += 1
    x += 0.6
ax.set_xticks(xs); ax.set_xticklabels(xl, rotation=50, ha="right", rotation_mode="anchor")
for kk, ds in enumerate(DS3):
    ax.annotate(ds, xy=(xs[3 * kk + 1], 1), xycoords=("data", "axes fraction"), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontweight="bold", fontsize=8)
ax.set_ylabel("Error pixels (% of image),\nmean of 12 worst images")
fig.legend(handles=[Patch(color=(0, 0, 1), label="false negative"), Patch(color=(1, 0, 0), label="false positive")], loc="outside upper center", ncol=2, columnspacing=1.2, handlelength=1.2)
save2(fig, "fig_failure_stats.png", SC); plt.close(fig)


# ======================================================================= Fig. 9 fig_ablation_M1_M8.png
ABL = ["M1", "M2", "M3", "M7", "M4", "M5", "M6", "M8"]
def dotpanel_abl(ax, ds, keys, metric, ticks):
    for i, k in enumerate(keys):
        s = PPS[(PPS.dataset == ds) & (PPS.key == k)].iloc[0]; pts = PP[(PP.dataset == ds) & (PP.key == k)].sort_values("split")[metric].to_numpy()
        ax.scatter(i + np.array([-0.18, 0, 0.18])[:len(pts)], pts, s=7, color="#9A9A9A", zorder=2, linewidths=0)
        ax.errorbar(i, s[metric + "_mean"], yerr=s[metric + "_sd"], fmt="none", ecolor=EDGE, elinewidth=0.8, capsize=2, capthick=0.8, zorder=3)
        ax.scatter(i, s[metric + "_mean"], zorder=4, **mstyle(k))
    ax.set_xticks(range(len(keys)))
    if ticks: ax.set_xticklabels(keys)
    else: ax.set_xticklabels([]); ax.tick_params(axis="x", length=3)
    ax.set_xlim(-0.6, len(keys) - 0.4); ax.margins(y=0.08); ax.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5, 10]))
# Shows: Lightweight ablation: dot plots of pixel-pooled Dice (top) and IoU (bottom) for M1-M8 on FSD, Pratheepan, TDSD. M7 (eU-Net) and M3 are highest without APP; APP (M4-M8) never raises the mean on FSD or TDSD.
# Methods: fig_ablation_M1_M8.png
# 1. Per-image TP, FP, FN of the test images of each split (results_per_image_sd4_tta.csv) summed per model and split.
# 2. Pixel-pooled Dice = 2TP/(2TP+FP+FN) and IoU = TP/(TP+FP+FN) per split (3 random 70/15/15 splits).
# 3. Marker = mean over the 3 splits, error bar = SD over the 3 splits; grey dots = the 3 per-split values.
# 4. Filled markers = networks without APP (M1, M2, M3, M7 = eU-Net); open markers = the same networks with APP (M4, M5, M6, M8).
ttl = {"FSD": "FSD (n = 581–582)", "Pratheepan": "Pratheepan (n = 12)", "TDSD": "TDSD (n = 83)"}
fig, axs = plt.subplots(2, 3, figsize=(TW, 3.2), layout="constrained")
for r_, metric in enumerate(["dice", "iou"]):
    for c_, ds in enumerate(DS3):
        ax = axs[r_, c_]; dotpanel_abl(ax, ds, ABL, metric, ticks=(r_ == 1)); ax.axvline(3.5, color="#AAAAAA", lw=0.8, ls=":")
        if r_ == 0: ax.set_title(ttl[ds], loc="left")
        if c_ == 0: ax.set_ylabel("Pixel-pooled Dice" if metric == "dice" else "Pixel-pooled IoU")
fig.supxlabel("Model (left of dotted line: without APP; right of it: with APP)", fontsize=9)
for a, l in zip(axs.flat, "abcdef"): letter2(a, l)
save2(fig, "fig_ablation_M1_M8.png", TW); plt.close(fig)
print(PPS[PPS.key.isin(ABL) & PPS.dataset.isin(DS3)].pivot(index="key", columns="dataset", values="dice_mean").loc[ABL].round(4).to_string())

# ======================================================================= Fig. 10 fig_app_effect.png (relabelled to the new names)
APAIRS = [("M1", "M4", "M1 → M4"), ("M2", "M5", "M2 → M5"), ("M3", "M6", "M3 → M6"), ("M7", "M8", "M7 → M8 (eU-Net)"),
          ("UNETPP", "unetpp+APP", "UNet++"), ("DLV3", "deeplabv3plus+APP", "DeepLabV3+"), ("SEGF", "segformer_b2+APP", "SegFormer-B2"),
          ("PT0", "hyb_max+APP", "eU-Net-PT w/o MLALF & AHP-F."), ("PT", "hyb_mlalf_ahp2+APP", "eU-Net-PT")]
rows = []
for ds in DS3:
    for k, app_model, lab_ in APAIRS:
        base = per_image(k, ds); appm = MODEL[app_model][4] if app_model in MODEL else app_model
        w = R[(R.model == appm) & (R.dataset == ds)].set_index(["split", "image"]).dice
        j = pd.concat([w.rename("a"), base.rename("b")], axis=1, join="inner").dropna().sort_index(); d = (j.a - j.b).to_numpy()
        rng = np.random.RandomState(0); bm = np.array([d[rng.randint(0, len(d), len(d))].mean() for _ in range(5000)])
        r = dict(dataset=ds, key=k, model=lab_, n=len(d), mean_diff=d.mean(), ci_lo=np.percentile(bm, 2.5), ci_hi=np.percentile(bm, 97.5), wilcoxon_p=wilcoxon(d).pvalue)
        r["significant"] = sig(r); rows.append(r)
AE = pd.DataFrame(rows); AE.to_csv(O + "app_effect.csv", index=False)
print(AE.pivot(index="model", columns="dataset", values="significant").to_string())
# Shows: APP effect: forest plot of per-image Dice change from APP for nine networks on FSD, Pratheepan, TDSD. APP lowers Dice significantly for most networks on FSD and TDSD; no change is significant on Pratheepan.
# Methods: fig_app_effect.png
# 1. Per-image Dice with and without APP paired by dataset, split and image (results_per_image_sd4_tta.csv), pooled over the 3 splits.
# 2. Point = mean paired difference (with APP − without APP); line = 95% bootstrap CI (5000 resamples of the mean, seed 0).
# 3. Filled = significant (CI excludes 0 AND two-sided Wilcoxon signed-rank p < 0.05); open = not significant. Table in app_effect.csv.
fig, axs = plt.subplots(1, 3, figsize=(TW, 2.8), sharey=True, layout="constrained")
for ax, ds in zip(axs, DS3):
    ax.axvline(0, color="#444444", lw=0.8, zorder=1); sub = AE[AE.dataset == ds].reset_index(drop=True)
    for i, r in sub.iterrows():
        c = COLR(r.key)
        ax.plot([r.ci_lo, r.ci_hi], [i, i], color=c, lw=1.4, solid_capstyle="butt", zorder=2)
        ax.scatter(r.mean_diff, i, s=26, marker=MRK(r.key), facecolor=c if r.significant else "white", edgecolor=EDGE if r.significant else c, linewidths=EDGE_LW if r.significant else 1.1, zorder=3)
    ax.set_title(f"{ds} (n = {int(sub.n.iloc[0])})", loc="left"); ax.margins(x=0.08); ax.axhline(3.5, color="#CCCCCC", lw=0.8)
    ax.xaxis.set_major_locator(MaxNLocator(3, steps=[1, 2, 5, 10]))
axs[0].set_yticks(range(len(APAIRS))); axs[0].set_yticklabels([a[2] for a in APAIRS]); axs[0].set_ylim(len(APAIRS) - 0.5, -0.6)
for ax in axs: ax.tick_params(axis="y", length=0)
axs[1].set_xlabel("Δ Dice per image (with APP − without APP)")
sig_h = [Line2D([], [], ls="none", marker="o", markerfacecolor="#666666", markeredgecolor=EDGE, markeredgewidth=EDGE_LW, label="significant (CI excludes 0 and p < 0.05)"),
         Line2D([], [], ls="none", marker="o", markerfacecolor="white", markeredgecolor="#666666", markeredgewidth=1.1, label="not significant")]
fig.legend(handles=sig_h, loc="outside lower center", ncol=2, columnspacing=2, handletextpad=0.3)
letter2(axs[0], "a"); letter2(axs[1], "b", dx_pt=-12); letter2(axs[2], "c", dx_pt=-12)
save2(fig, "fig_app_effect.png", TW); plt.close(fig)

print("all figures written to", O)
