"""Build an IEEE-style 2-page two-column PDF (and matching LaTeX source) directly from verified cluster data.

Reads raw CSVs and JSONs from results_from_master/ to generate crisp inline vector SVG figures
(Fig. 1 workflow architecture + Fig. 2 four-panel results banner), embeds them in a strict
IEEE-two-column HTML layout, and compiles to PDF via headless Chrome.
"""

import csv
import glob
import json
import math
import os
import statistics
import subprocess

ROOT = r"C:\Users\Parth\OneDrive\Desktop\HPC"
RES = os.path.join(ROOT, "results_from_master")
OUT_DIR = os.path.join(ROOT, "paper")
os.makedirs(OUT_DIR, exist_ok=True)

LEARNERS = ["RF", "ET", "GBRT", "DUMMY"]
COLORS = {"RF": "#1f77b4", "ET": "#2ca02c", "GBRT": "#e67e22", "DUMMY": "#6c757d"}


def load_data():
    with open(os.path.join(RES, "phase1_amg", "confirm_all", "cross_domain_summary.json")) as f:
        cross = json.load(f)
    with open(os.path.join(RES, "phase1_amg", "confirmation_summary.json")) as f:
        amg_quiet = json.load(f)
    with open(os.path.join(RES, "phase2_ml", "ml_confirmation_summary.json")) as f:
        ml_conf = json.load(f)
    with open(os.path.join(RES, "phase2_ml", "results.csv")) as f:
        tradeoff_rows = [r for r in csv.DictReader(f) if int(r["valid"]) == 1]

    ml_curves = {}
    for lrn in LEARNERS:
        csvs = sorted(glob.glob(os.path.join(RES, "phase2_ml", "learners", lrn.lower(), "seed_*", "results.csv")))
        seed_curves = []
        for p in csvs:
            with open(p) as f:
                rows = list(csv.DictReader(f))
            best = 1.0
            c = []
            for r in rows:
                v = float(r["VAL_ERROR"]) if int(r["valid"]) == 1 else 1.0
                best = min(best, v)
                c.append(best * 100.0)
            seed_curves.append(c)
        n = min(len(c) for c in seed_curves)
        means = [statistics.mean(c[i] for c in seed_curves) for i in range(n)]
        stds = [statistics.stdev(c[i] for c in seed_curves) for i in range(n)]
        ml_curves[lrn] = (means, stds)

    return cross, amg_quiet, ml_conf, tradeoff_rows, ml_curves


def build_fig1_svg() -> str:
    """Crisp IEEE-style vector architecture diagram (Page 2 top full width)."""
    return """<svg viewBox="0 0 740 112" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family: 'Times New Roman', Georgia, serif;">
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#222"/>
    </marker>
    <marker id="arrb" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#1f77b4"/>
    </marker>
    <marker id="arro" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#c0392b"/>
    </marker>
  </defs>

  <!-- Left Panel: Phase 1 HPC AMG -->
  <rect x="4" y="2" width="356" height="106" rx="4" fill="#f8fafc" stroke="#94a3b8" stroke-width="0.9"/>
  <text x="182" y="13.5" text-anchor="middle" font-size="8.4" font-weight="bold" fill="#0f172a">(a) Phase 1: HPC AMG 1.2 Pipeline (1 node, 20 Xeon cores, mpiicc 18.0.2)</text>

  <rect x="14" y="20" width="76" height="43" rx="3" fill="#e0f2fe" stroke="#1f77b4" stroke-width="1"/>
  <text x="52" y="32.5" text-anchor="middle" font-size="7.7" font-weight="bold">ytopt-libe</text>
  <text x="52" y="42" text-anchor="middle" font-size="6.7">RF / ET / GBRT /</text>
  <text x="52" y="51" text-anchor="middle" font-size="6.7">DUMMY + LCB</text>
  <text x="52" y="59.5" text-anchor="middle" font-size="6.2" fill="#334155">ConfigSpace 0.7.1</text>

  <rect x="108" y="20" width="74" height="43" rx="3" fill="#fff" stroke="#334155" stroke-width="0.9"/>
  <text x="145" y="32.5" text-anchor="middle" font-size="7.5" font-weight="bold">Code Mold</text>
  <text x="145" y="42" text-anchor="middle" font-size="6.6">mmp.c (#P0-#P6)</text>
  <text x="145" y="51" text-anchor="middle" font-size="6.6">mpiicc -qopenmp</text>
  <text x="145" y="59.5" text-anchor="middle" font-size="6.2" fill="#475569">/tmp binary (~1.9s)</text>

  <rect x="200" y="20" width="80" height="43" rx="3" fill="#fef3c7" stroke="#d97706" stroke-width="0.9"/>
  <text x="240" y="32" text-anchor="middle" font-size="7.5" font-weight="bold">Pre-Launch Env</text>
  <text x="240" y="41.5" text-anchor="middle" font-size="6.4">OMP_NUM_THREADS</text>
  <text x="240" y="50" text-anchor="middle" font-size="6.4">PLACES / PROC_BIND</text>
  <text x="240" y="59" text-anchor="middle" font-size="6.4">mpirun -n 1 (x3 med)</text>

  <rect x="296" y="20" width="56" height="43" rx="3" fill="#dcfce7" stroke="#16a34a" stroke-width="0.9"/>
  <text x="324" y="33.5" text-anchor="middle" font-size="7.5" font-weight="bold">Verify</text>
  <text x="324" y="43" text-anchor="middle" font-size="6.6">Residual</text>
  <text x="324" y="52" text-anchor="middle" font-size="6.6">&lt; 1e-6</text>
  <text x="324" y="60" text-anchor="middle" font-size="6.1" fill="#166534">160/160 OK</text>

  <line x1="90" y1="41.5" x2="106" y2="41.5" stroke="#222" stroke-width="1" marker-end="url(#arr)"/>
  <line x1="182" y1="41.5" x2="198" y2="41.5" stroke="#222" stroke-width="1" marker-end="url(#arr)"/>
  <line x1="280" y1="41.5" x2="294" y2="41.5" stroke="#222" stroke-width="1" marker-end="url(#arr)"/>

  <path d="M 324 63 L 324 79 L 52 79 L 52 65" fill="none" stroke="#1f77b4" stroke-width="1" stroke-dasharray="3,2" marker-end="url(#arrb)"/>
  <text x="188" y="76" text-anchor="middle" font-size="6.7" fill="#1f77b4" font-style="italic">tell(config, median_runtime)  [nworkers=2: 1 gen + 1 worker, zero core contention]</text>

  <rect x="14" y="86" width="338" height="16" rx="2" fill="#eef2ff" stroke="#818cf8" stroke-width="0.6"/>
  <text x="183" y="96.5" text-anchor="middle" font-size="6.7" fill="#1e1b4b">Final validation: 5 interleaved rounds across Baseline (20t, 10t) + all 4 winners (quiet &amp; contended load)</text>

  <!-- Right Panel: Phase 2 ML -->
  <rect x="372" y="2" width="364" height="106" rx="4" fill="#fffaf5" stroke="#cbd5e1" stroke-width="0.9"/>
  <text x="554" y="13.5" text-anchor="middle" font-size="8.4" font-weight="bold" fill="#0f172a">(b) Phase 2: CPU ML HPO &amp; Tradeoff Pipeline (Fashion-MNIST, glibc 2.17 safe)</text>

  <rect x="382" y="20" width="72" height="43" rx="3" fill="#ffedd5" stroke="#ea580c" stroke-width="1"/>
  <text x="418" y="32" text-anchor="middle" font-size="7.7" font-weight="bold">ytopt-libe</text>
  <text x="418" y="41.5" text-anchor="middle" font-size="6.6">4 Learners x</text>
  <text x="418" y="50.5" text-anchor="middle" font-size="6.6">3 Seeds x 35</text>
  <text x="418" y="59.5" text-anchor="middle" font-size="6.2" fill="#7c2d12">420 HPO trials</text>

  <rect x="470" y="20" width="84" height="43" rx="3" fill="#fff" stroke="#334155" stroke-width="0.9"/>
  <text x="512" y="32" text-anchor="middle" font-size="7.4" font-weight="bold">Subprocess MLP</text>
  <text x="512" y="41.5" text-anchor="middle" font-size="6.4">lr, bs, hidden, alpha,</text>
  <text x="512" y="50" text-anchor="middle" font-size="6.4">act (+frac, threads)</text>
  <text x="512" y="59" text-anchor="middle" font-size="6.2" fill="#475569">OPENBLAS=OMP=1</text>

  <rect x="570" y="20" width="74" height="43" rx="3" fill="#e0f2fe" stroke="#0284c7" stroke-width="0.9"/>
  <text x="607" y="32" text-anchor="middle" font-size="7.4" font-weight="bold">Fixed Splits</text>
  <text x="607" y="41.5" text-anchor="middle" font-size="6.5">50k Train (std)</text>
  <text x="607" y="50.5" text-anchor="middle" font-size="6.5">10k Val Quiz</text>
  <text x="607" y="59.5" text-anchor="middle" font-size="6.2" fill="#0369a1">seed=42, no leak</text>

  <rect x="658" y="20" width="70" height="43" rx="3" fill="#fee2e2" stroke="#dc2626" stroke-width="0.9"/>
  <text x="693" y="32" text-anchor="middle" font-size="7.4" font-weight="bold" fill="#991b1b">Sealed Test</text>
  <text x="693" y="41.5" text-anchor="middle" font-size="6.5">10k Official</text>
  <text x="693" y="50.5" text-anchor="middle" font-size="6.5">5 Fresh Seeds</text>
  <text x="693" y="59.5" text-anchor="middle" font-size="6.1" fill="#991b1b">Confirm ONLY</text>

  <line x1="454" y1="41.5" x2="468" y2="41.5" stroke="#222" stroke-width="1" marker-end="url(#arr)"/>
  <line x1="554" y1="41.5" x2="568" y2="41.5" stroke="#222" stroke-width="1" marker-end="url(#arr)"/>
  <line x1="644" y1="41.5" x2="656" y2="41.5" stroke="#c0392b" stroke-width="1" stroke-dasharray="2,2" marker-end="url(#arro)"/>

  <path d="M 607 63 L 607 79 L 418 79 L 418 65" fill="none" stroke="#ea580c" stroke-width="1" stroke-dasharray="3,2" marker-end="url(#arr)"/>
  <text x="512" y="76" text-anchor="middle" font-size="6.7" fill="#c2410c" font-style="italic">tell(config, val_error)  [authoritative libEnsemble H-array CSV]</text>

  <rect x="382" y="86" width="346" height="16" rx="2" fill="#fef2f2" stroke="#fca5a5" stroke-width="0.6"/>
  <text x="555" y="96.5" text-anchor="middle" font-size="6.7" fill="#7f1d1d">Zero test-set leakage: sealed 10k test set opened only in confirm_ml.py (5 seeds: 1001–1005)</text>
</svg>"""


def build_fig2_svg(cross, tradeoff_rows, ml_curves) -> str:
    """Four-panel vector SVG results figure (Page 2 bottom full width, IEEE style)."""
    parts = [
        '<svg viewBox="0 0 740 150" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family: \'Times New Roman\', Georgia, serif;">'
    ]

    # ---------- Panel (a): Phase 1 AMG Post-Init Exploitation & Master Hits ----------
    ax_x, ax_y, ax_w, ax_h = 30, 10, 145, 104
    parts.append(f'<rect x="{ax_x}" y="{ax_y}" width="{ax_w}" height="{ax_h}" fill="#fff" stroke="#333" stroke-width="0.8"/>')
    ymax_a = 5.3
    for yv in [0, 1, 2, 3, 4, 5]:
        py = ax_y + ax_h - (yv / ymax_a) * ax_h
        parts.append(f'<line x1="{ax_x}" y1="{py:.1f}" x2="{ax_x+ax_w}" y2="{py:.1f}" stroke="#e5e7eb" stroke-width="0.6"/>')
        parts.append(f'<text x="{ax_x-3}" y="{py+2.5:.1f}" text-anchor="end" font-size="7">{yv}</text>')

    amg_s = cross["phase1_amg_4learners"]
    bw = 23
    gap = 10
    for i, lrn in enumerate(LEARNERS):
        val = amg_s[lrn]["post_init_mean_s"]
        hits = amg_s[lrn]["master_bind_hits_post_init"]
        bx = ax_x + 11 + i * (bw + gap)
        bh = (val / ymax_a) * ax_h
        by = ax_y + ax_h - bh
        parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" fill="{COLORS[lrn]}" opacity="0.88"/>')
        parts.append(f'<text x="{bx+bw/2:.1f}" y="{by-9:.1f}" text-anchor="middle" font-size="6.4" font-weight="bold">{val:.2f}s</text>')
        parts.append(f'<text x="{bx+bw/2:.1f}" y="{by-2:.1f}" text-anchor="middle" font-size="6.0" fill="#333">({hits}m)</text>')
        parts.append(f'<text x="{bx+bw/2:.1f}" y="{ax_y+ax_h+9}" text-anchor="middle" font-size="7">{lrn}</text>')

    parts.append(f'<text x="{ax_x-20}" y="{ax_y+ax_h/2}" text-anchor="middle" font-size="7.3" transform="rotate(-90 {ax_x-20} {ax_y+ax_h/2})">Post-init mean (s)</text>')
    parts.append(f'<text x="{ax_x+ax_w/2}" y="{ax_y+ax_h+20}" text-anchor="middle" font-size="7.4" font-weight="bold">(a) AMG evals 9–40 (#master hits)</text>')

    # ---------- Panel (b): Phase 2B ML 4-Learner Convergence (3 seeds mean +/- std) ----------
    bx_x, bx_y, bx_w, bx_h = 212, 10, 152, 104
    parts.append(f'<rect x="{bx_x}" y="{bx_y}" width="{bx_w}" height="{bx_h}" fill="#fff" stroke="#333" stroke-width="0.8"/>')
    ymin_b, ymax_b = 9.65, 10.70

    def map_bx(e):
        return bx_x + ((e - 1) / 34.0) * bx_w

    def map_by(v):
        return bx_y + bx_h - ((v - ymin_b) / (ymax_b - ymin_b)) * bx_h

    for yv in [9.8, 10.0, 10.2, 10.4, 10.6]:
        py = map_by(yv)
        parts.append(f'<line x1="{bx_x}" y1="{py:.1f}" x2="{bx_x+bx_w}" y2="{py:.1f}" stroke="#e5e7eb" stroke-width="0.6"/>')
        parts.append(f'<text x="{bx_x-3}" y="{py+2.5:.1f}" text-anchor="end" font-size="6.8">{yv:.1f}</text>')
    for xv in [1, 10, 20, 30, 35]:
        px = map_bx(xv)
        parts.append(f'<line x1="{px:.1f}" y1="{bx_y}" x2="{px:.1f}" y2="{bx_y+bx_h}" stroke="#f1f5f9" stroke-width="0.5"/>')
        parts.append(f'<text x="{px:.1f}" y="{bx_y+bx_h+9}" text-anchor="middle" font-size="6.8">{xv}</text>')

    by_base = map_by(10.65)
    parts.append(f'<line x1="{bx_x}" y1="{by_base:.1f}" x2="{bx_x+bx_w}" y2="{by_base:.1f}" stroke="#d62728" stroke-width="1" stroke-dasharray="3,2"/>')

    for lrn in ["GBRT", "DUMMY", "ET", "RF"]:
        means, stds = ml_curves[lrn]
        top_pts = [f"{map_bx(i+1):.1f},{map_by(min(ymax_b, means[i]+stds[i])):.1f}" for i in range(len(means))]
        bot_pts = [f"{map_bx(i+1):.1f},{map_by(max(ymin_b, means[i]-stds[i])):.1f}" for i in reversed(range(len(means)))]
        poly = " ".join(top_pts + bot_pts)
        parts.append(f'<polygon points="{poly}" fill="{COLORS[lrn]}" opacity="0.14"/>')
    for lrn in ["GBRT", "DUMMY", "ET", "RF"]:
        means, _ = ml_curves[lrn]
        pts = " ".join(f"{map_bx(i+1):.1f},{map_by(means[i]):.1f}" for i in range(len(means)))
        w = 1.7 if lrn == "RF" else 1.2
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{COLORS[lrn]}" stroke-width="{w}"/>')

    lx, ly = bx_x + 86, bx_y + 6
    parts.append(f'<rect x="{lx-2}" y="{ly-3}" width="64" height="42" fill="#fff" fill-opacity="0.92" stroke="#cbd5e1" stroke-width="0.5"/>')
    for idx, (lrn, lbl) in enumerate([("RF", "RF 9.75%"), ("DUMMY", "DUM 9.88%"), ("ET", "ET 9.95%"), ("GBRT", "GBRT 10.01%")]):
        yy = ly + 4.5 + idx * 9.0
        parts.append(f'<line x1="{lx+1}" y1="{yy-2}" x2="{lx+11}" y2="{yy-2}" stroke="{COLORS[lrn]}" stroke-width="1.5"/>')
        parts.append(f'<text x="{lx+14}" y="{yy+0.5}" font-size="6.1">{lbl}</text>')

    parts.append(f'<text x="{bx_x-24}" y="{bx_y+bx_h/2}" text-anchor="middle" font-size="7.3" transform="rotate(-90 {bx_x-24} {bx_y+bx_h/2})">Best Val Error (%)</text>')
    parts.append(f'<text x="{bx_x+bx_w/2}" y="{bx_y+bx_h+20}" text-anchor="middle" font-size="7.4" font-weight="bold">(b) ML convergence (3 seeds)</text>')

    # ---------- Panel (c): Phase 2A Pareto Accuracy vs Training Time ----------
    cx_x, cx_y, cx_w, cx_h = 402, 10, 146, 104
    parts.append(f'<rect x="{cx_x}" y="{cx_y}" width="{cx_w}" height="{cx_h}" fill="#fff" stroke="#333" stroke-width="0.8"/>')
    xmin_c, xmax_c = 0.0, 100.0
    ymin_c, ymax_c = 84.0, 90.6

    def map_cx(t):
        return cx_x + ((t - xmin_c) / (xmax_c - xmin_c)) * cx_w

    def map_cy(a):
        return cx_y + cx_h - ((a - ymin_c) / (ymax_c - ymin_c)) * cx_h

    for yv in [85, 86, 87, 88, 89, 90]:
        py = map_cy(yv)
        parts.append(f'<line x1="{cx_x}" y1="{py:.1f}" x2="{cx_x+cx_w}" y2="{py:.1f}" stroke="#e5e7eb" stroke-width="0.6"/>')
        parts.append(f'<text x="{cx_x-3}" y="{py+2.5:.1f}" text-anchor="end" font-size="6.8">{yv}</text>')
    for xv in [0, 20, 40, 60, 80, 100]:
        px = map_cx(xv)
        parts.append(f'<text x="{px:.1f}" y="{cx_y+cx_h+9}" text-anchor="middle" font-size="6.8">{xv}</text>')

    frac_colors = {0.25: "#440154", 0.50: "#3b528b", 0.75: "#21918c", 1.00: "#eab308"}
    pts_c = [(float(r["train_time_s"]), float(r["val_acc"]) * 100.0, float(r["p5"])) for r in tradeoff_rows]
    pts_sorted = sorted(pts_c, key=lambda t: t[0])
    front = []
    best_a = -1.0
    for t, a, fr in pts_sorted:
        if a > best_a:
            front.append((t, a))
            best_a = a
    fstr = " ".join(f"{map_cx(t):.1f},{map_cy(a):.1f}" for t, a in front)
    parts.append(f'<polyline points="{fstr}" fill="none" stroke="#d62728" stroke-width="1.3" stroke-dasharray="3,2"/>')
    for t, a, fr in pts_c:
        col = frac_colors.get(round(fr, 2), "#eab308")
        parts.append(f'<circle cx="{map_cx(t):.1f}" cy="{map_cy(a):.1f}" r="2.6" fill="{col}" stroke="#111" stroke-width="0.45"/>')

    lx, ly = cx_x + 86, cx_y + 56
    parts.append(f'<rect x="{lx-2}" y="{ly-2}" width="58" height="44" fill="#fff" fill-opacity="0.92" stroke="#cbd5e1" stroke-width="0.5"/>')
    parts.append(f'<line x1="{lx+1}" y1="{ly+5}" x2="{lx+11}" y2="{ly+5}" stroke="#d62728" stroke-width="1.2" stroke-dasharray="2,1"/>')
    parts.append(f'<text x="{lx+14}" y="{ly+7.5}" font-size="6.0">Pareto</text>')
    for idx, (fr, lbl) in enumerate([(1.0, "100% data"), (0.75, "75% data"), (0.5, "50% data"), (0.25, "25% data")]):
        yy = ly + 15 + idx * 7.8
        parts.append(f'<circle cx="{lx+6}" cy="{yy-2}" r="2.2" fill="{frac_colors[fr]}" stroke="#111" stroke-width="0.4"/>')
        parts.append(f'<text x="{lx+14}" y="{yy+0.3}" font-size="5.9">{lbl}</text>')

    parts.append(f'<text x="{cx_x-20}" y="{cx_y+cx_h/2}" text-anchor="middle" font-size="7.3" transform="rotate(-90 {cx_x-20} {cx_y+cx_h/2})">Val Accuracy (%)</text>')
    parts.append(f'<text x="{cx_x+cx_w/2}" y="{cx_y+cx_h+20}" text-anchor="middle" font-size="7.4" font-weight="bold">(c) Pareto: Acc vs. Time (s)</text>')

    # ---------- Panel (d): Cross-Domain Dominant Knobs (Top 3 HPC + Top 3 ML) ----------
    dx_x, dx_y, dx_w, dx_h = 616, 10, 118, 104
    parts.append(f'<rect x="{dx_x}" y="{dx_y}" width="{dx_w}" height="{dx_h}" fill="#fff" stroke="#333" stroke-width="0.8"/>')
    xmax_d = 95.0
    for xv in [0, 20, 40, 60, 80]:
        px = dx_x + (xv / xmax_d) * dx_w
        parts.append(f'<line x1="{px:.1f}" y1="{dx_y}" x2="{px:.1f}" y2="{dx_y+dx_h}" stroke="#e5e7eb" stroke-width="0.5"/>')
        parts.append(f'<text x="{px:.1f}" y="{dx_y+dx_h+9}" text-anchor="middle" font-size="6.8">{xv}</text>')

    amg_i = cross["phase1_amg_importance"]["rf_perm_importance"]
    ml_i = cross["phase2_ml_importance"]["rf_perm_importance"]
    items_d = [
        ("PROC_BIND", amg_i["OMP_PROC_BIND"] * 100, "#1f77b4"),
        ("OMP_PLACES", amg_i["OMP_PLACES"] * 100, "#1f77b4"),
        ("THREADS", amg_i["OMP_NUM_THREADS"] * 100, "#1f77b4"),
        ("Pragmas(x4)", (amg_i["unroll(3)"] + amg_i["unroll(6)"] + amg_i["omp parallel for"] + amg_i["OMP_SCHEDULE"]) * 100, "#93c5fd"),
        ("log(lr)", ml_i["learning_rate (log)"] * 100, "#ea580c"),
        ("model_size", ml_i["model_size"] * 100, "#ea580c"),
        ("batch_size", ml_i["batch_size"] * 100, "#ea580c"),
        ("act + alpha", (ml_i["activation"] + ml_i["alpha (log)"]) * 100, "#fdba74"),
    ]
    div_y = dx_y + 52
    parts.append(f'<line x1="{dx_x}" y1="{div_y}" x2="{dx_x+dx_w}" y2="{div_y}" stroke="#94a3b8" stroke-width="0.7" stroke-dasharray="2,2"/>')
    bh_d = 9.2
    for idx, (lbl, val, col) in enumerate(items_d):
        by = dx_y + 3 + idx * 12.4 + (2 if idx >= 4 else 0)
        bw_d = (val / xmax_d) * dx_w
        parts.append(f'<rect x="{dx_x}" y="{by:.1f}" width="{max(1.0, bw_d):.1f}" height="{bh_d}" fill="{col}" opacity="0.9"/>')
        parts.append(f'<text x="{dx_x-3}" y="{by+7:.1f}" text-anchor="end" font-size="6.3">{lbl}</text>')
        parts.append(f'<text x="{dx_x+bw_d+2.5:.1f}" y="{by+7:.1f}" font-size="6.0" font-weight="bold">{val:.1f}%</text>')

    parts.append(f'<text x="{dx_x+dx_w-3}" y="{dx_y+48}" text-anchor="end" font-size="6.1" fill="#1f77b4" font-weight="bold">HPC AMG</text>')
    parts.append(f'<text x="{dx_x+dx_w-3}" y="{dx_y+100}" text-anchor="end" font-size="6.1" fill="#ea580c" font-weight="bold">ML Fashion</text>')
    parts.append(f'<text x="{dx_x+dx_w/2}" y="{dx_y+dx_h+20}" text-anchor="middle" font-size="7.4" font-weight="bold">(d) Knob importance (%)</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def build_html(cross, amg_quiet, ml_conf, tradeoff_rows, ml_curves) -> str:
    fig1 = build_fig1_svg()
    fig2 = build_fig2_svg(cross, tradeoff_rows, ml_curves)

    tpl = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Cross-Domain Autotuning with ytopt — Parth Kapoor (BT2024121)</title>
<style>
  @page {
    size: letter portrait;
    margin: 0.36in 0.46in 0.36in 0.46in;
  }
  * { box-sizing: border-box; }
  body {
    font-family: "Times New Roman", "Liberation Serif", Georgia, serif;
    font-size: 8.15pt;
    line-height: 1.135;
    color: #111;
    margin: 0;
    padding: 0;
  }
  .page {
    width: 100%;
    height: 10.18in;
    position: relative;
    display: block;
  }
  .page-break {
    page-break-before: always;
    break-before: page;
  }
  .header {
    text-align: center;
    margin-bottom: 5.5pt;
  }
  .title {
    font-size: 16.5pt;
    font-weight: normal;
    line-height: 1.14;
    margin: 0 0 3.5pt 0;
  }
  .author {
    font-size: 10pt;
    margin: 0 0 1pt 0;
  }
  .affil {
    font-size: 8.8pt;
    font-style: italic;
    margin: 0;
  }
  .email {
    font-size: 8.2pt;
    font-family: "Courier New", monospace;
    margin: 0.5pt 0 0 0;
  }
  .cols {
    display: grid;
    grid-template-columns: 1fr 1fr;
    column-gap: 0.20in;
    align-items: start;
  }
  .col {
    text-align: justify;
    hyphens: auto;
  }
  p {
    margin: 0 0 3.2pt 0;
    text-indent: 1em;
  }
  p.noindent, .abstract p {
    text-indent: 0;
  }
  .abstract {
    font-weight: bold;
    font-size: 7.85pt;
    line-height: 1.125;
    margin-bottom: 4.5pt;
  }
  .abstract .abs-label {
    font-style: italic;
  }
  h2 {
    font-size: 8.7pt;
    font-weight: normal;
    font-variant: small-caps;
    text-align: center;
    letter-spacing: 0.35pt;
    margin: 4.8pt 0 2.5pt 0;
  }
  .leadin {
    font-weight: bold;
  }
  code {
    font-family: "Consolas", "Courier New", monospace;
    font-size: 7.4pt;
  }
  a {
    color: #111;
    text-decoration: none;
  }
  .footnote {
    position: absolute;
    bottom: 0.17in;
    left: 0;
    width: calc(50% - 0.10in);
    border-top: 0.5pt solid #444;
    padding-top: 2.2pt;
    font-size: 7.2pt;
    line-height: 1.12;
    text-indent: 0;
    text-align: left;
  }
  .fig-block {
    width: 100%;
    margin: 0 0 5pt 0;
  }
  .fig-block-bottom {
    position: absolute;
    bottom: 0.22in;
    left: 0;
    right: 0;
    width: 100%;
  }
  .caption {
    font-size: 7.4pt;
    line-height: 1.13;
    text-align: justify;
    margin-top: 2pt;
    text-indent: 0;
  }
  .tbl-title {
    font-size: 7.35pt;
    text-align: center;
    font-variant: small-caps;
    margin: 4pt 0 2pt 0;
    line-height: 1.13;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 7.05pt;
    line-height: 1.13;
    margin-bottom: 4.5pt;
  }
  th {
    border-top: 0.9pt solid #111;
    border-bottom: 0.5pt solid #111;
    padding: 1.8pt 2pt;
    text-align: center;
    font-weight: bold;
  }
  th:first-child, td:first-child {
    text-align: left;
    padding-left: 1.5pt;
    white-space: nowrap;
  }
  td {
    padding: 1.6pt 2pt;
    text-align: center;
  }
  tr:last-child td {
    border-bottom: 0.9pt solid #111;
  }
  .b { font-weight: bold; }
  .refs {
    font-size: 7.05pt;
    line-height: 1.13;
    text-align: left;
  }
  .refs p {
    text-indent: -1.35em;
    padding-left: 1.35em;
    margin-bottom: 1.8pt;
  }
  .pnum {
    position: absolute;
    bottom: 0;
    left: 0;
    right: 0;
    text-align: center;
    font-size: 7.8pt;
    color: #333;
  }
</style>
</head>
<body>

<!-- ==================== PAGE 1 ==================== -->
<div class="page page-1">
  <div class="header">
    <div class="title">Cross-Domain Bayesian Autotuning with <i>ytopt</i>: From OpenMP<br/>AMG 1.2 to Machine Learning Hyperparameter Optimization</div>
    <div class="author">Parth Kapoor<sup>*</sup></div>
    <div class="affil">International Institute of Information Technology Bangalore, India</div>
    <div class="email">parth.kapoor@iiitb.ac.in</div>
  </div>

  <div class="cols">
    <!-- PAGE 1 LEFT COLUMN -->
    <div class="col">
      <div class="abstract">
        <p><span class="abs-label">Abstract</span>—Bayesian optimization autotuners such as <i>ytopt</i> navigate large configuration spaces using a surrogate model, yet prior studies evaluate Random Forests (RF) mainly on large-scale HPC proxy applications without testing whether the same surrogate generalizes to machine learning (ML) training or how alternative learners behave under performance cliffs. We conduct a controlled, two-phase cross-domain evaluation of <i>ytopt-libe</i> on a 20-core dual-socket Xeon node across 610 verified trials: (1) a scaled single-node reproduction of the ECP proxy solver AMG 1.2 (160 trials across 4 learners), and (2) an extension to CPU Fashion-MNIST neural-network tuning (30 tradeoff trials + 420 multi-seed learner trials). On AMG, RF and Extra Trees (ET) avoid catastrophic <code>OMP_PROC_BIND=master</code> slowdowns (2–3 post-init hits vs. 13 for random search) and independently find an identical 16-thread <code>spread</code> configuration that cuts quiet-node variance by 3.3&times; and beats the 20-thread baseline by 26–28% under shared-node contention, whereas Gradient Boosted Trees (GBRT) suffers an LCB variance cliff trap (20/32 hits). On Fashion-MNIST, RF achieves the highest mean validation accuracy (90.25&plusmn;0.06%), reaches &ge;90% on 3/3 seeds (median 13 evals vs. 20–22 for random search), and gains +0.49 pp on a sealed 10k test set (88.60&plusmn;0.20%). Parameter-importance analysis reveals that 2–3 dominant knobs explain &gt;93% of objective sensitivity in both domains.</p>
      </div>

      <h2>I. Introduction</h2>
      <p>Modern high-performance computing (HPC) kernels and machine learning (ML) training pipelines expose large, mixed discrete–continuous parameter spaces whose interactions depend strongly on hardware topology. Exhaustive search is intractable, while vendor defaults frequently leave performance or accuracy on the table. Wu et al. introduced <i>ytopt</i> [1], an open-source Bayesian optimization framework that uses a Random Forest (RF) surrogate and Lower Confidence Bound (LCB) acquisition to autotune four Exascale Computing Project (ECP) proxy applications—including Algebraic Multigrid (AMG)—on Theta and Summit, achieving up to 22.54% speedup on 4,096-node AMG and up to 91.59% on SW4lite.</p>

      <p><span class="leadin">Limitation of the state of the art.</span> The original study [1] fixes RF as the sole surrogate on large-scale HPC codes and uses the older Ray-based driver, leaving open (i) how faithfully single-node commodity clusters reproduce the tuning behavior, (ii) how <i>ytopt</i>'s supported surrogates compare head-to-head on sharp HPC performance cliffs versus smooth ML loss landscapes, and (iii) which knobs actually govern performance across both domains.</p>

      <p><span class="leadin">Approach and questions.</span> Using the current libEnsemble-backed <i>ytopt-libe</i> stack [2], we perform a rigorous two-phase study on a shared 20-core CentOS 7 node and ask: <b>(Q1)</b> On a mathematically verified single-node AMG 1.2 reproduction, how do RF, Extra Trees (ET), GBRT, and built-in random search (DUMMY) compare on convergence, cliff avoidance, and quiet vs. contended baselines? <b>(Q2)</b> When extended to CPU ML training (Fashion-MNIST MLP), what accuracy–runtime Pareto tradeoffs emerge across CPU threads and data fractions, and which search learner generalizes best to an untouched test set? <b>(Q3)</b> What structural property explains learner behavior across both domains? All code, pinned commits, raw logs, and AI prompts are public at <code>https://github.com/Park-bot71/ytopt-amg-ml-autotuning</code>.</p>

      <p><span class="leadin">Limitations.</span> Our hardware is a single dual-socket Xeon node without Theta's KNL/MCDRAM, multi-node MPI scaling, or privileged MSR counters for GEOPM energy measurement; thus Phase 1 is an explicitly scoped single-node performance reproduction. Phase 2 evaluates one CPU neural-network benchmark (Fashion-MNIST MLP) rather than GPU deep learning.</p>

      <h2>II. Design and Methodology</h2>
      <p class="noindent">Auditing upstream repositories and our CentOS 7.4 (<code>glibc 2.17</code>) node uncovered five engineering constraints that shaped our implementation (Fig. 1).</p>

      <p><span class="leadin">(a) Isolated <code>glibc 2.17</code> software stack.</span> ReadTheDocs is frozen at Python 3.6 (2018), while modern Ray (&gt;2.9.3) and PyTorch wheels require <code>glibc &ge; 2.28</code>; moreover, <code>student4</code> is shared across ~30 users. We installed Miniforge3 (<code>conda-forge</code>, <code>glibc 2.17</code>) inside <code>~/BT2024121/proj/miniforge3</code> without editing <code>~/.bashrc</code>, with Python 3.10.22, <code>scikit-learn 1.2.2</code>, <code>libensemble 1.6.1</code>, and pinned <code>ConfigSpace==0.7.1</code> (<code>get_hyperparameter_names()</code> was removed in 1.x). All three upstream commits are logged in <code>env/git_commits.txt</code>.</p>
    </div>

    <!-- PAGE 1 RIGHT COLUMN -->
    <div class="col">
      <p class="noindent"><span class="leadin">(b) Phase 1: Verified AMG 1.2 wrapper (Fig. 1a).</span> We adapted the paper's AMG 1.2 3D Laplace benchmark (<code>-laplace -n 100 100 100 -P 1 1 1</code>, 1M grid points) compiled with Intel <code>mpiicc 18.0.2 -qopenmp -O3</code>, which natively executes <code>#pragma unroll(3)</code> and <code>#pragma unroll(6)</code> (unlike GCC 4.8.5). Inspecting upstream <code>mmp.c</code> and <code>exe.pl</code> revealed two silent bugs: OpenMP affinity variables were set via <code>setenv()</code> <i>inside</i> <code>main()</code> (which OpenMP runtimes can ignore post-startup), and failed runs defaulted to <code>1.0 s</code> without verifying solver convergence. Our <code>amg_eval.py</code> exports <code>OMP_NUM_THREADS</code>, <code>OMP_PLACES</code>, <code>OMP_PROC_BIND</code>, and <code>OMP_SCHEDULE</code> <i>before</i> <code>mpirun -n 1</code>, compiles temporary variants in <code>/tmp</code> (~1.93 s), runs 3 repeats per trial (taking the median to suppress shared-node jitter), and enforces exit code 0 plus <code>Final Relative Residual Norm &lt; 1e-6</code>. The 7-parameter space (3,888 configs) spans threads <code>{2,4,6,8,10,12,16,20}</code>, 3 places, 3 bindings, 3 schedules, and 3 loop/OpenMP pragmas.</p>

      <p><span class="leadin">(c) Phase 2: Sealed-test Fashion-MNIST MLP (Fig. 1b).</span> Upstream <code>ytopt-libe/deeplearning/pytorch</code> requires <code>glibc &ge; 2.28</code>, fixes <code>lr=1.0</code>, and leaks test accuracy into search. We instead train a CPU <code>MLPClassifier</code> (Adam, 20 epochs) on Fashion-MNIST [6] using fixed stratified splits (50k train / 10k validation / 10k untouched official test, <code>seed=42</code>; standardized on train only). Each trial runs in a fresh subprocess with explicit <code>OMP</code>/<code>OPENBLAS</code>/<code>MKL</code> thread limits to prevent oversubscription. Phase 2A tunes 7 knobs including <code>data_fraction</code> (&isin;<code>{0.25..1.0}</code>) and <code>cpu_threads</code> (&isin;<code>{1..20}</code>) against validation error (preventing runtime cheating). Observing 180 s OpenBLAS subnormal-float slowdowns at diverging <code>lr &approx; 0.0089</code> and optima near <code>lr=1e-4</code>, we refined Phase 2B's 5-knob space to <code>lr &isin; [5e-5, 5e-3]</code> (log), <code>batch_size &isin; {64..512}</code>, <code>model_size &isin; {64, 128, 256, 128_64, 256_128}</code>, <code>alpha &isin; [1e-5, 2e-2]</code> (log), and <code>activation &isin; {relu, tanh}</code>.</p>

      <p><span class="leadin">(d) Controlled 4-learner protocol &amp; GP finding.</span> Auditing <code>skopt/optimizer/optimizer.py</code> (lines 302–303) confirmed that Gaussian Process (<code>GP</code>) raises <code>RuntimeError("GP estimator is not available with ConfigSpace!")</code>. We therefore compare all four natively supported <code>ConfigSpace</code> learners—<b>RF</b>, <b>ET</b>, <b>GBRT</b>, and <b>DUMMY</b> (random search via <code>n_init=inf</code>)—under identical LCB (<code>&kappa;=1.96</code>, <code>n_init=8</code>) budgets: 40 sequential evals/learner on AMG (<code>nworkers=2</code>), and 3 seeds &times; 35 evals (420 trials) on Fashion-MNIST at 1 core/learner (4/20 cores used). A pilot also caught <code>libEnsemble</code> dropping the final evaluation in incremental generator CSVs; we fixed this by saving libEnsemble's authoritative history array <code>H[H['sim_ended']]</code>.</p>

      <h2>III. Evaluation</h2>
      <p class="noindent"><span class="leadin">Testbed.</span> Single cluster node <code>master</code>: 2&times; Intel Xeon E5-2630 v4 (20 physical cores, 2 NUMA sockets &times; 10, no SMT), 220 GiB RAM, CentOS 7.4, Intel MPI 2018u2, <code>mpiicc 18.0.2</code>. Every baseline and winning config is verified via 5 repeated confirmation runs.</p>

      <div class="tbl-title">TABLE I<br/>PHASE 1 AMG 1.2: 4-LEARNER SEARCH (40 EVALS) &amp; 5-RUN CONFIRMATION</div>
      <table>
        <thead>
          <tr><th>Method</th><th>Post-Init (s)</th><th>Master Hits</th><th>Quiet Confirm (s)</th><th>Contended (s)</th></tr>
        </thead>
        <tbody>
          <tr><td>Base 20t</td><td>—</td><td>—</td><td>1.552 &plusmn; 0.057</td><td>2.174 &plusmn; 0.120</td></tr>
          <tr><td>Base 10t</td><td>—</td><td>—</td><td>1.537 &plusmn; 0.030</td><td>1.689 &plusmn; 0.050</td></tr>
          <tr><td class="b">RF (paper)</td><td>2.193</td><td>3 / 32</td><td class="b">1.525 &plusmn; 0.017</td><td>1.606 &plusmn; 0.042</td></tr>
          <tr><td class="b">ET</td><td class="b">2.029</td><td class="b">2 / 32</td><td><i>same cfg</i></td><td class="b">1.560 &plusmn; 0.057</td></tr>
          <tr><td>GBRT</td><td>4.329</td><td>20 / 32</td><td>—</td><td>1.571 &plusmn; 0.061</td></tr>
          <tr><td>DUMMY</td><td>3.024</td><td>13 / 32</td><td>—</td><td>1.643 &plusmn; 0.059</td></tr>
        </tbody>
      </table>
    </div>
  </div>
  <div class="footnote">
    <sup>*</sup>Student Author, B.Tech CSE (Roll No. BT2024121), High Performance Computing Course Project, IIIT Bangalore.
  </div>
  <div class="pnum">1</div>
</div>

<!-- ==================== PAGE 2 ==================== -->
<div class="page page-break">
  <div class="fig-block">
    __FIG1__
    <div class="caption"><b>Fig. 1.</b> End-to-end <i>ytopt-libe</i> cross-domain evaluation pipelines. (a) Phase 1 AMG 1.2 fixes upstream <code>setenv()</code>-in-<code>main()</code> and unverified-failure bugs by exporting OpenMP affinity variables pre-launch and checking solver residuals (&lt;10<sup>&minus;6</sup>). (b) Phase 2 Fashion-MNIST trains isolated 1-core MLP subprocesses on fixed 50k/10k splits while keeping the 10k official test set strictly sealed until final 5-seed confirmation.</div>
  </div>

  <div class="cols">
    <!-- PAGE 2 LEFT COLUMN -->
    <div class="col">
      <p class="noindent"><span class="leadin">Q1: AMG reproduction, baselines &amp; GBRT cliff trap (Table I, Fig. 2a).</span> All 160 AMG trials passed residual verification (4.63&ndash;7.56&times;10<sup>&minus;7</sup>), with low per-trial overhead (compile 1.93 s, surrogate 2.07 s for RF/ET vs. 0.96 s for DUMMY). Two insights stand out. First, <i>baseline regime matters</i>: on a quiet node (load ~2–3), single-node AMG is memory-bandwidth-saturated under <code>mpiicc -O3</code>, so RF's winner (<code>16t, threads, spread, static, #pragma unroll</code>) improves mean runtime modestly (+1.7%, mirroring single-node Theta's ~1.5% [1]) while cutting variance <b>3.3&times;</b> (0.017 vs. 0.057 s). Under real multi-user contention (load ~11, 8 users), however, the unbound 20-thread baseline degrades +40% to 2.174 s, whereas the identical 16-thread <code>spread</code> configuration independently discovered by <i>both</i> RF and ET stays fast (1.560–1.606 s, <b>26–28% faster than 20t</b> and 5–8% faster than 10t) by leaving 4 cores of OS headroom. Second, <i>surrogates diverge sharply near cliffs</i>: <code>OMP_PROC_BIND=master</code> pins threads to one place, causing 3.6&ndash;5.9&times; slowdowns (mean 5.86 s vs. 1.64 s, reproducing Theta AMG slowdowns [1]). RF (3/32 hits) and ET (2/32) quickly avoid it, while DUMMY wastes 13/32 trials (3.02 s mean) and misses the 16t optimum. Strikingly, <b>GBRT falls into an LCB variance trap</b>: its quantile boosted-tree estimator inflates &sigma;(<i>x</i>) around extreme outliers, causing <code>&mu;&minus;1.96&sigma;</code> to re-sample <code>master</code> on <b>20/32 (62.5%)</b> post-init evals (4.33 s mean—worse than random search).</p>

      <div class="tbl-title">TABLE II<br/>PHASE 2B FASHION-MNIST: 3-SEED SEARCH (420 TRIALS) &amp; 5-SEED SEALED TEST</div>
      <table>
        <thead>
          <tr><th>Method</th><th>Val Best (3 Seeds)</th><th>Evals &ge;90%</th><th>Test Acc (5 Seeds)</th><th>Time (s)</th></tr>
        </thead>
        <tbody>
          <tr><td>Baseline</td><td>89.35%</td><td>0 / 3</td><td>88.11 &plusmn; 0.22%</td><td>14.61</td></tr>
          <tr><td class="b">RF</td><td class="b">90.25 &plusmn; 0.06%</td><td class="b">3/3 (med 13)</td><td class="b">88.60 &plusmn; 0.20%</td><td>19.75</td></tr>
          <tr><td>ET</td><td>90.05 &plusmn; 0.04%</td><td>3/3 (med 14)</td><td>88.21 &plusmn; 0.14%</td><td class="b">10.89</td></tr>
          <tr><td>GBRT</td><td>89.99 &plusmn; 0.26%</td><td>2/3 (4–6)</td><td>88.60 &plusmn; 0.33%</td><td>19.75</td></tr>
          <tr><td>DUMMY</td><td>90.12 &plusmn; 0.15%</td><td>2/3 (20–22)</td><td>88.50 &plusmn; 0.16%</td><td>19.02</td></tr>
        </tbody>
      </table>

      <p><span class="leadin">Q2a: ML thread scaling &amp; Pareto frontier (Fig. 2c).</span> Baseline thread scaling revealed a classic CPU systems insight: <b>1 thread was fastest and 100% deterministic</b> (14.76 s, 89.35% val acc), whereas 2–20 threads ran slower (14.99–16.13 s) due to OpenBLAS sync overhead on small 128&times;784 GEMMs. Data-fraction sweeps showed strong diminishing returns: 75% data reached 89.11% in 10.92 s (99.7% of full accuracy, 25% faster). In Phase 2A's 30-trial tradeoff search, RF reached <b>90.09%</b> (52.9 s) and traced a crisp Pareto frontier with a practical knee at <b>89.86% in 23.86 s</b> (<code>bs=256</code>).</p>
    </div>

    <!-- PAGE 2 RIGHT COLUMN -->
    <div class="col">
      <p class="noindent"><span class="leadin">Q2b: Multi-seed learner race &amp; sealed test (Table II, Fig. 2b).</span> In Phase 2B (419/420 valid trials), <b>RF led across all metrics</b>: highest 3-seed validation mean (<b>90.25&plusmn;0.06%</b>), reaching &ge;90% on <b>3/3 seeds</b> (median 13 evals vs. 20–22 and only 2/3 seeds for DUMMY), and +0.49 pp confirmed on the sealed 10k test set (<b>88.60&plusmn;0.20%</b>, beating baseline 5/5 seeds) with lower test variance than GBRT (&plusmn;0.33%). ET discovered a compact 128-unit winner running <b>25.5% faster</b> than baseline (10.89 vs. 14.61 s). Surrogate overhead remained small (~1.7–1.8 s vs. 0.75 s for DUMMY).</p>

      <p><span class="leadin">Q3: Cross-domain parameter importance (Fig. 2d).</span> Fitting RF permutation importance (and one-way &eta;<sup>2</sup>) across all 160 AMG and 419 ML trials exposes a shared structural principle: <b>low effective dimensionality</b>. In HPC AMG, <code>OMP_PROC_BIND</code> (67.8%, &eta;<sup>2</sup>=0.50), <code>OMP_PLACES</code> (24.7%), and <code>OMP_NUM_THREADS</code> (7.0%) drive <b>99.5%</b> of variance while all code pragmas and schedules sum to &lt;0.6%. In Fashion-MNIST, <code>log(lr)</code> (57.3%), <code>model_size</code> (18.3%), and <code>batch_size</code> (17.8%) drive <b>93.4%</b>. Axis-aligned tree ensembles (RF, ET) isolate these 2–3 dominant splits rapidly without suffering GBRT's outlier-variance blowup.</p>

      <h2>IV. Conclusion and Future Work</h2>
      <p>We validated <i>ytopt-libe</i> across HPC and ML domains on a commodity cluster node: RF and ET consistently deliver the strongest convergence and cliff avoidance on AMG (26–28% speedup under contention; 3.3&times; lower quiet-node variance) and RF achieves the most reliable gains on Fashion-MNIST (+0.49 pp sealed test accuracy, 3/3 seeds &ge;90%). We also uncovered a concrete GBRT+LCB failure mode on steep HPC cliffs and verified low effective dimensionality (&gt;93% variance in 3 knobs) in both domains. Future work will extend this study to multi-node MPI AMG via PBS, GPU deep-learning workloads, explicit multi-objective Pareto acquisition, and outlier-capped uncertainty for GBRT.</p>

      <h2>Acknowledgment</h2>
      <p class="noindent" style="font-size: 7.35pt;">An AI assistant (Google Antigravity / Gemini) assisted with script authoring, debugging, plotting, and drafting (all prompts logged in <code>AI_PROMPTS_LOG.md</code>); all 610+ cluster experiments were executed on <code>master</code> by the author, and every metric is derived directly from those logs.</p>

      <h2>References</h2>
      <div class="refs">
        <p>[1] X. Wu et al., “ytopt: Autotuning Scientific Applications for Energy Efficiency at Large Scales,” <i>Proc. CUG</i>, 2023 (arXiv:2303.16245); ext. <i>Concurrency Comput. Pract. Exper.</i>, vol. 37(1), 2025.</p>
        <p>[2] ytopt Team, “ytopt &amp; ytopt-libe,” GitHub, <code>github.com/ytopt-team/ytopt</code> (commit <code>75c45a9e</code>), 2026.</p>
        <p>[3] S. Hudson et al., “libEnsemble: A library to coordinate the concurrent evaluation of dynamic ensembles,” <i>IEEE TPDS</i>, vol. 33(4), 2022.</p>
        <p>[4] M. Lindauer et al., “ConfigSpace: A configuration space package,” <i>JMLR</i>, 2019 (v0.7.1).</p>
        <p>[5] LLNL, “AMG2013 / AMG 1.2 ECP Proxy Application,” <code>github.com/LLNL/AMG</code>.</p>
        <p>[6] H. Xiao, K. Rasul, and R. Vollgraf, “Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms,” arXiv:1708.07747, 2017.</p>
      </div>
    </div>
  </div>

  <div class="fig-block-bottom">
    __FIG2__
    <div class="caption"><b>Fig. 2.</b> Cross-domain experimental results plotted directly from cluster logs. (a) Phase 1 AMG post-init mean runtime (evals 9–40) and count of catastrophic <code>OMP_PROC_BIND=master</code> hits, exposing GBRT's LCB cliff trap (20 hits). (b) Phase 2B Fashion-MNIST best-so-far validation error (3-seed mean &plusmn; std; dashed red = 10.65% baseline). (c) Phase 2A accuracy vs. training time Pareto frontier colored by data fraction. (d) Normalized RF permutation importance across 160 AMG and 419 ML trials showing &gt;93% dominance by 3 knobs in both domains.</div>
  </div>
  <div class="pnum">2</div>
</div>

</body>
</html>
"""
    return tpl.replace("__FIG1__", fig1).replace("__FIG2__", fig2)


def main():
    cross, amg_quiet, ml_conf, tradeoff_rows, ml_curves = load_data()
    html = build_html(cross, amg_quiet, ml_conf, tradeoff_rows, ml_curves)
    html_path = os.path.join(OUT_DIR, "Parth_Kapoor_BT2024121_ytopt_2page.html")
    pdf_path = os.path.join(OUT_DIR, "Parth_Kapoor_BT2024121_ytopt_2page.pdf")

    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)
    print("Wrote HTML:", html_path)

    chrome = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
    if not os.path.exists(chrome):
        chrome = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

    url = "file:///" + html_path.replace("\\", "/")
    cmd = [
        chrome,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        url,
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60)
    print("Chrome rc:", res.returncode, "PDF exists:", os.path.exists(pdf_path), "bytes:", os.path.getsize(pdf_path) if os.path.exists(pdf_path) else 0)
    if res.stderr:
        print("stderr:", res.stderr[:300])


if __name__ == "__main__":
    main()
