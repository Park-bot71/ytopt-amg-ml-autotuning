"""Build an 8-slide 16:9 widescreen presentation deck (HTML + PDF) for the 5-minute video.

Embeds actual verified PNG figures from results_from_master/figures/ as base64 data URIs
so the HTML works standalone on any machine and prints cleanly to a 16:9 PDF via Chrome.
"""

import base64
import os
import subprocess

ROOT = r"C:\Users\Parth\OneDrive\Desktop\HPC"
FIG_DIR = os.path.join(ROOT, "results_from_master", "figures")
OUT_DIR = os.path.join(ROOT, "video")
os.makedirs(OUT_DIR, exist_ok=True)


def img_uri(filename: str) -> str:
    path = os.path.join(FIG_DIR, filename)
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_html() -> str:
    f_amg_conv = img_uri("phase1_amg_convergence.png")
    f_amg_over = img_uri("phase1_amg_overhead_and_confirm.png")
    f_amg_4l = img_uri("phase1_amg_4learners.png")
    f_ml_pareto = img_uri("phase2_pareto_and_threads.png")
    f_ml_conv = img_uri("phase2_learner_convergence.png")
    f_ml_test = img_uri("phase2_test_confirmation.png")
    f_cross = img_uri("cross_domain_importance.png")

    html = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Cross-Domain Bayesian Autotuning with ytopt — 5-Minute Video Slides</title>
<style>
  @page {
    size: 13.333in 7.5in;
    margin: 0;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    background: #0f172a;
    color: #0f172a;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }
  .slide {
    width: 13.333in;
    height: 7.5in;
    background: #ffffff;
    position: relative;
    overflow: hidden;
    page-break-after: always;
    break-after: page;
    display: flex;
    flex-direction: column;
  }
  .slide:last-child {
    page-break-after: auto;
    break-after: auto;
  }

  /* Cover slide theme */
  .slide-cover {
    background: linear-gradient(135deg, #0b162c 0%, #14284b 58%, #1d3a6b 100%);
    color: #f8fafc;
    padding: 0.65in 0.80in 0.55in 0.80in;
    justify-content: space-between;
  }
  .pill {
    display: inline-block;
    background: rgba(56, 189, 248, 0.16);
    border: 1px solid rgba(56, 189, 248, 0.45);
    color: #7dd3fc;
    font-size: 13px;
    font-weight: 600;
    letter-spacing: 0.8px;
    text-transform: uppercase;
    padding: 6px 14px;
    border-radius: 999px;
  }
  .cover-title {
    font-size: 40px;
    font-weight: 800;
    line-height: 1.15;
    margin-top: 22px;
    max-width: 11.4in;
    letter-spacing: -0.5px;
  }
  .cover-title span { color: #38bdf8; }
  .cover-sub {
    font-size: 19px;
    color: #cbd5e1;
    margin-top: 14px;
    max-width: 10.6in;
    line-height: 1.4;
  }
  .kpi-row {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 20px;
    margin-top: 28px;
  }
  .kpi {
    background: rgba(255, 255, 255, 0.07);
    border: 1px solid rgba(255, 255, 255, 0.16);
    border-top: 3px solid #38bdf8;
    border-radius: 10px;
    padding: 18px 20px;
  }
  .kpi.green { border-top-color: #4ade80; }
  .kpi.amber { border-top-color: #fbbf24; }
  .kpi-val {
    font-size: 32px;
    font-weight: 800;
    color: #ffffff;
  }
  .kpi-lbl {
    font-size: 13.5px;
    color: #cbd5e1;
    margin-top: 4px;
    line-height: 1.3;
  }
  .cover-footer {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    border-top: 1px solid rgba(255, 255, 255, 0.18);
    padding-top: 16px;
    font-size: 14.5px;
    color: #e2e8f0;
  }
  .cover-footer .repo {
    font-family: "Consolas", monospace;
    font-size: 13.5px;
    color: #7dd3fc;
    background: rgba(15, 23, 42, 0.55);
    padding: 6px 12px;
    border-radius: 6px;
    border: 1px solid rgba(125, 211, 252, 0.3);
  }

  /* Standard content slides */
  .topbar {
    background: #0f1f3d;
    color: #ffffff;
    padding: 16px 42px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 4px solid #0284c7;
  }
  .topbar h1 {
    font-size: 24px;
    font-weight: 700;
    letter-spacing: -0.2px;
  }
  .topbar .tag {
    font-size: 12.5px;
    font-weight: 600;
    background: rgba(56, 189, 248, 0.18);
    color: #7dd3fc;
    border: 1px solid rgba(125, 211, 252, 0.35);
    padding: 4px 12px;
    border-radius: 999px;
  }
  .content {
    flex: 1;
    padding: 22px 42px 16px 42px;
    display: flex;
    flex-direction: column;
    gap: 14px;
    background: #f8fafc;
  }
  .footer {
    height: 32px;
    padding: 0 42px;
    background: #ffffff;
    border-top: 1px solid #e2e8f0;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 11.5px;
    color: #64748b;
  }

  /* Grids & Cards */
  .grid-2 {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 20px;
    flex: 1;
    min-height: 0;
  }
  .grid-2-wide {
    display: grid;
    grid-template-columns: 1.38fr 1fr;
    gap: 20px;
    flex: 1;
    min-height: 0;
  }
  .grid-3 {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 16px;
    flex: 1;
    min-height: 0;
  }
  .card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 16px 18px;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
    display: flex;
    flex-direction: column;
    min-height: 0;
  }
  .card-title {
    font-size: 15.5px;
    font-weight: 700;
    color: #0f1f3d;
    margin-bottom: 10px;
    padding-bottom: 6px;
    border-bottom: 2px solid #e2e8f0;
  }
  .card-title.blue { border-bottom-color: #0284c7; color: #0369a1; }
  .card-title.orange { border-bottom-color: #ea580c; color: #c2410c; }
  .card-title.green { border-bottom-color: #16a34a; color: #15803d; }

  ul.clean {
    list-style: none;
    display: flex;
    flex-direction: column;
    gap: 9px;
    font-size: 14.2px;
    line-height: 1.42;
    color: #1e293b;
  }
  ul.clean li {
    padding-left: 16px;
    position: relative;
  }
  ul.clean li::before {
    content: "▸";
    position: absolute;
    left: 0;
    color: #0284c7;
    font-weight: bold;
  }

  .callout {
    background: #eff6ff;
    border-left: 4px solid #0284c7;
    padding: 10px 14px;
    border-radius: 6px;
    font-size: 13.8px;
    line-height: 1.38;
    color: #0f172a;
  }
  .callout.warn {
    background: #fff7ed;
    border-left-color: #ea580c;
  }
  .callout.ok {
    background: #f0fdf4;
    border-left-color: #16a34a;
  }

  /* Code blocks */
  .codebox {
    background: #0f172a;
    color: #e2e8f0;
    font-family: "Consolas", "Courier New", monospace;
    font-size: 11.4px;
    line-height: 1.42;
    padding: 12px 14px;
    border-radius: 8px;
    white-space: pre;
    overflow: hidden;
    flex: 1;
  }
  .kw { color: #38bdf8; font-weight: bold; }
  .cm { color: #94a3b8; font-style: italic; }
  .st { color: #86efac; }
  .fn { color: #fcd34d; }

  /* Figures */
  .fig-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 10px 12px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    min-height: 0;
    overflow: hidden;
  }
  .fig-card img {
    max-width: 100%;
    max-height: 100%;
    object-fit: contain;
    display: block;
  }
  .fig-cap {
    font-size: 11.5px;
    color: #475569;
    margin-top: 6px;
    text-align: center;
    font-weight: 600;
  }

  /* Tables */
  table.clean {
    width: 100%;
    border-collapse: collapse;
    font-size: 12.8px;
  }
  table.clean th {
    background: #0f1f3d;
    color: #ffffff;
    padding: 7px 8px;
    text-align: left;
    font-weight: 600;
  }
  table.clean td {
    padding: 6.5px 8px;
    border-bottom: 1px solid #e2e8f0;
    color: #1e293b;
    vertical-align: top;
  }
  table.clean tr:nth-child(even) td { background: #f8fafc; }
  table.clean tr.hl td { background: #eff6ff; font-weight: 700; color: #0f172a; }
  table.clean tr.bad td { background: #fef2f2; color: #991b1b; }
  code.ic {
    font-family: "Consolas", monospace;
    font-size: 12px;
    background: #e2e8f0;
    color: #0f172a;
    padding: 1px 5px;
    border-radius: 4px;
  }
  .badge {
    display: inline-block;
    padding: 2px 7px;
    border-radius: 4px;
    font-size: 11px;
    font-weight: 700;
  }
  .badge-b { background: #dbeafe; color: #1d4ed8; }
  .badge-g { background: #dcfce7; color: #15803d; }
  .badge-r { background: #fee2e2; color: #b91c1c; }
  .badge-o { background: #ffedd5; color: #c2410c; }
</style>
</head>
<body>

<!-- ==================== SLIDE 1: COVER ==================== -->
<section class="slide slide-cover">
  <div>
    <span class="pill">High Performance Computing Course Project &bull; IIIT Bangalore</span>
    <div class="cover-title">Cross-Domain Bayesian Autotuning with <span>ytopt</span>:<br/>From OpenMP AMG 1.2 to Machine Learning HPO</div>
    <div class="cover-sub">A verified two-phase cluster study reproducing Wu et al. (arXiv:2303.16245) on a 20-core Xeon node and extending <b>ytopt-libe</b> to CPU neural-network tuning across four search learners.</div>
    <div class="kpi-row">
      <div class="kpi">
        <div class="kpi-val">610 Trials</div>
        <div class="kpi-lbl">160 AMG 1.2 + 450 Fashion-MNIST trials<br/>all mathematically verified &amp; logged</div>
      </div>
      <div class="kpi green">
        <div class="kpi-val">26–28% Faster</div>
        <div class="kpi-lbl">RF &amp; ET 16-thread spread config beats<br/>20-thread AMG baseline under contention</div>
      </div>
      <div class="kpi amber">
        <div class="kpi-val">+0.49 pp Test</div>
        <div class="kpi-lbl">RF hits &ge;90% val on 3/3 seeds &amp; beats<br/>baseline on 5/5 sealed 10k test seeds</div>
      </div>
    </div>
  </div>
  <div class="cover-footer">
    <div>
      <div style="font-size: 18px; font-weight: 700; color: #ffffff;">Parth Kapoor &nbsp;|&nbsp; Roll No. BT2024121</div>
      <div style="color: #94a3b8; margin-top: 2px;">B.Tech CSE, IIIT Bangalore &nbsp;&bull;&nbsp; parth.kapoor@iiitb.ac.in</div>
    </div>
    <div class="repo">github.com/Park-bot71/ytopt-amg-ml-autotuning</div>
  </div>
</section>

<!-- ==================== SLIDE 2: PAPER & 2-PHASE DESIGN ==================== -->
<section class="slide">
  <div class="topbar">
    <h1>1. Motivation, Paper Foundation &amp; Research Questions</h1>
    <span class="tag">0:25 – 0:55</span>
  </div>
  <div class="content">
    <div class="grid-2">
      <div class="card">
        <div class="card-title blue">What ytopt Does (Wu et al., arXiv:2303.16245)</div>
        <ul class="clean">
          <li><b>Problem:</b> Exhaustively testing thousands of HPC compiler/OpenMP knobs or ML hyperparameters is intractable; defaults leave performance on the table.</li>
          <li><b>Surrogate-guided search:</b> <i>ytopt</i> fits a <b>Random Forest (RF)</b> surrogate to past trials and uses <b>Lower Confidence Bound</b> (<code class="ic">&mu; &minus; 1.96&sigma;</code>) to pick the next point.</li>
          <li><b>Three layers kept distinct:</b>
            <br/>&nbsp;&nbsp;1) <i>System knobs</i> (OpenMP threads, NUMA binding, pragmas)
            <br/>&nbsp;&nbsp;2) <i>ML hyperparams</i> (learning rate, batch size, model width, L2)
            <br/>&nbsp;&nbsp;3) <i>Search learner</i> (RF, ET, GBRT, or DUMMY random search)</li>
          <li><b>Gap in original paper:</b> Fixes RF as the only surrogate on large-scale HPC apps (Theta/Summit) using the older Ray driver.</li>
        </ul>
      </div>
      <div class="card">
        <div class="card-title orange">Our Two-Phase Study on Cluster Node <code class="ic">master</code></div>
        <ul class="clean">
          <li><b>Hardware:</b> 2&times; Intel Xeon E5-2630 v4 (20 cores, 2 NUMA sockets &times; 10), 220 GiB RAM, CentOS 7.4 (<code class="ic">glibc 2.17</code>), Intel <code class="ic">mpiicc 18.0.2</code>.</li>
          <li><b>Phase 1 (Scoped Paper Reproduction):</b> Single-node ECP <b>AMG 1.2</b> (3D Laplace <code class="ic">100&sup3;</code>), 7 knobs (3,888 configs), 4 learners &times; 40 evals = <b>160 trials</b>.</li>
          <li><b>Phase 2 (ML Extension):</b> CPU <b>Fashion-MNIST MLP</b> (50k/10k/10k sealed split), thread &amp; data-fraction Pareto study (30 trials) + 4 learners &times; 3 seeds &times; 35 evals = <b>420 trials</b>.</li>
          <li><b>Three Research Questions:</b>
            <br/><b>Q1:</b> How do RF, ET, GBRT &amp; DUMMY handle HPC baselines &amp; cliffs?
            <br/><b>Q2:</b> What ML tradeoffs emerge &amp; which learner generalizes best?
            <br/><b>Q3:</b> What structural property explains learner behavior across domains?</li>
        </ul>
      </div>
    </div>
    <div class="callout">
      <b>Honest Scope:</b> Phase 1 is explicitly a <i>scaled single-node performance reproduction</i> (no Theta KNL/MCDRAM, multi-node MPI, or root MSR energy counters); every number comes directly from verified runs on <code class="ic">master</code>.
    </div>
  </div>
  <div class="footer">
    <span>Parth Kapoor (BT2024121) &bull; IIIT Bangalore</span>
    <span>Slide 2 / 8</span>
  </div>
</section>

<!-- ==================== SLIDE 3: CODE HIGHLIGHTS ==================== -->
<section class="slide">
  <div class="topbar">
    <h1>2. Code Architecture &amp; Critical Implementation Fixes</h1>
    <span class="tag">0:55 – 1:40 &bull; Code Walkthrough</span>
  </div>
  <div class="content">
    <div class="grid-3">
      <div class="card">
        <div class="card-title blue">phase1_amg/amg_eval.py</div>
        <div class="codebox"><span class="cm"># 1. Fix upstream setenv()-in-main() bug:</span>
<span class="cm">#    export OpenMP vars BEFORE mpirun</span>
env = os.environ.copy()
env[<span class="st">"OMP_NUM_THREADS"</span>] = <span class="fn">str</span>(cfg[<span class="st">"p0"</span>])
env[<span class="st">"OMP_PLACES"</span>]      = <span class="fn">str</span>(cfg[<span class="st">"p1"</span>])
env[<span class="st">"OMP_PROC_BIND"</span>]   = <span class="fn">str</span>(cfg[<span class="st">"p5"</span>])
env[<span class="st">"OMP_SCHEDULE"</span>]    = <span class="fn">str</span>(cfg[<span class="st">"p6"</span>])

<span class="cm"># 2. Compile in /tmp (~1.9s) &amp; run x3 med</span>
<span class="kw">for</span> _ <span class="kw">in</span> <span class="fn">range</span>(repeats):
  rc, out = <span class="fn">run_mpirun</span>(exe, env)
  res = <span class="fn">parse_residual</span>(out)
  <span class="cm"># 3. Reject silent failures (no fake 1.0s)</span>
  <span class="kw">if</span> rc != 0 <span class="kw">or</span> res &gt;= 1e-6:
    <span class="kw">return</span> PENALTY_SEC, <span class="kw">False</span>
<span class="kw">return</span> <span class="fn">median</span>(times), <span class="kw">True</span></div>
        <div class="fig-cap">160/160 trials verified: residual &lt; 10<sup>&minus;6</sup></div>
      </div>

      <div class="card">
        <div class="card-title orange">phase1_amg/ytopt_asktell.py</div>
        <div class="codebox"><span class="cm"># 1. Unpack Optimizer.ask() generator</span>
points = <span class="fn">list</span>(
  ytoptimizer.<span class="fn">ask</span>(n_points=batch)
)[0]

<span class="cm"># 2. Exact LCB (kappa=1.96, ni=8)</span>
<span class="cm">#    across RF, ET, GBRT, and DUMMY</span>
opt = <span class="fn">Optimizer</span>(
  num_workers=1, space=cs,
  learner=learner, acq_func=<span class="st">"LCB"</span>,
  kappa=1.96, random_state=seed,
  n_initial_points=ni)

<span class="cm"># 3. Fix libEnsemble final-row drop:</span>
<span class="cm">#    save authoritative H array!</span>
done = H[H[<span class="st">"sim_ended"</span>]]
<span class="fn">write_results_csv</span>(done, out_csv)</div>
        <div class="fig-cap">Zero dropped trials across all 610 runs</div>
      </div>

      <div class="card">
        <div class="card-title green">phase2_ml/train_mlp_worker.py</div>
        <div class="codebox"><span class="cm"># 1. Isolate BLAS/OpenMP per subprocess</span>
<span class="kw">for</span> v <span class="kw">in</span> (<span class="st">"OMP_NUM_THREADS"</span>,
          <span class="st">"OPENBLAS_NUM_THREADS"</span>,
          <span class="st">"MKL_NUM_THREADS"</span>):
  os.environ[v] = <span class="fn">str</span>(cpu_threads)

<span class="cm"># 2. Fixed stratified split (seed=42)</span>
<span class="cm">#    Official 10k test NEVER loaded here!</span>
clf = <span class="fn">MLPClassifier</span>(
  hidden_layer_sizes=layers,
  learning_rate_init=lr,
  batch_size=bs, alpha=alpha,
  activation=act, max_iter=20,
  early_stopping=<span class="kw">False</span>)
clf.<span class="fn">fit</span>(X_tr, y_tr)
val_err = 1.0 - clf.<span class="fn">score</span>(X_val, y_val)</div>
        <div class="fig-cap">Zero test-set leakage; 180s timeout guard</div>
      </div>
    </div>
    <div class="callout ok">
      <b>Reproducibility Stack:</b> Isolated Miniforge3 (<code class="ic">conda-forge</code>, Python 3.10.22) inside <code class="ic">~/BT2024121/proj/miniforge3</code> without touching shared <code class="ic">~/.bashrc</code>; pinned <code class="ic">ConfigSpace==0.7.1</code>, <code class="ic">libensemble 1.6.1</code>, <code class="ic">scikit-learn 1.2.2</code>, and all 3 git SHAs in <code class="ic">env/git_commits.txt</code>.
    </div>
  </div>
  <div class="footer">
    <span>Parth Kapoor (BT2024121) &bull; github.com/Park-bot71/ytopt-amg-ml-autotuning</span>
    <span>Slide 3 / 8</span>
  </div>
</section>

<!-- ==================== SLIDE 4: PHASE 1 AMG BASELINES & CONVERGENCE ==================== -->
<section class="slide">
  <div class="topbar">
    <h1>3. Phase 1 Experiments: AMG 1.2 Baselines &amp; Quiet vs. Contended Load</h1>
    <span class="tag">1:40 – 2:20 &bull; Phase 1 HPC</span>
  </div>
  <div class="content">
    <div class="grid-2" style="flex: 1.25;">
      <div class="fig-card">
        <img src="__F_AMG_CONV__" alt="Phase 1 AMG RF Convergence"/>
        <div class="fig-cap">Phase 1 RF search trajectory (40 evals &times; 3 repeats; 100% residual &lt; 10<sup>&minus;6</sup>)</div>
      </div>
      <div class="fig-card">
        <img src="__F_AMG_OVER__" alt="Phase 1 Overhead & Quiet Confirmation"/>
        <div class="fig-cap">Per-trial overhead (~1.9s compile + ~2.1s RF) &amp; quiet-node 5-run confirmation</div>
      </div>
    </div>
    <div class="grid-2" style="flex: 0.48;">
      <div class="callout">
        <b>Quiet Node (load ~2–3):</b> Single-node AMG under Intel <code class="ic">mpiicc -O3</code> is memory-bandwidth-saturated. RF's winner (<code class="ic">16t, threads, spread, static, #pragma unroll</code>) improves mean by <b>+1.7%</b> (matching single-node Theta's ~1.5%) while cutting variance <b>3.3&times;</b> (<code class="ic">&plusmn;0.017s</code> vs. <code class="ic">&plusmn;0.057s</code>).
      </div>
      <div class="callout ok">
        <b>Contended Node (load ~11, 8 users):</b> Default unbound 20-thread baseline degrades <b>+40%</b> to <b>2.174 s</b>! Meanwhile the exact same <b>16-thread spread</b> winner found independently by RF &amp; ET stays at <b>1.560–1.606 s</b> (<b>26–28% faster</b>) by leaving 4 cores of OS headroom.
      </div>
    </div>
  </div>
  <div class="footer">
    <span>Parth Kapoor (BT2024121) &bull; Phase 1 AMG 1.2 Verified Reproduction</span>
    <span>Slide 4 / 8</span>
  </div>
</section>

<!-- ==================== SLIDE 5: PHASE 1 4-LEARNER ANALYSIS & GBRT TRAP ==================== -->
<section class="slide">
  <div class="topbar">
    <h1>4. Phase 1 Analysis: 4-Learner Race &amp; GBRT's LCB Variance Cliff Trap</h1>
    <span class="tag">2:20 – 2:55 &bull; Key Discovery</span>
  </div>
  <div class="content">
    <div class="grid-2-wide">
      <div class="fig-card">
        <img src="__F_AMG_4L__" alt="Phase 1 AMG 4-Learner Comparison"/>
        <div class="fig-cap">Phase 1 AMG 1.2 (160 verified trials): convergence, post-init exploitation &amp; contended 5-round confirmation</div>
      </div>
      <div class="card" style="justify-content: space-between;">
        <div>
          <div class="card-title orange">4-Learner Quantitative Summary (Evals 9–40)</div>
          <table class="clean">
            <thead>
              <tr><th>Learner</th><th>Post-Init Mean</th><th><code class="ic" style="background:#334155;color:#fff;">master</code> Hits</th><th>Contended Confirm</th></tr>
            </thead>
            <tbody>
              <tr class="hl"><td>RF (paper)</td><td>2.193 s</td><td>3 / 32 (9%)</td><td>1.606 &plusmn; 0.042 s</td></tr>
              <tr class="hl"><td>ET</td><td><b>2.029 s</b></td><td><b>2 / 32 (6%)</b></td><td><b>1.560 &plusmn; 0.057 s</b></td></tr>
              <tr class="bad"><td>GBRT</td><td><b>4.329 s</b></td><td><b>20 / 32 (62.5%)</b></td><td>1.571 &plusmn; 0.061 s</td></tr>
              <tr><td>DUMMY</td><td>3.024 s</td><td>13 / 32 (41%)</td><td>1.643 &plusmn; 0.059 s</td></tr>
              <tr><td>Base 20t</td><td>—</td><td>—</td><td>2.174 &plusmn; 0.120 s</td></tr>
            </tbody>
          </table>
        </div>
        <div class="callout warn">
          <b>Why did GBRT perform worse than random search?</b><br/>
          <code class="ic">OMP_PROC_BIND=master</code> pins all threads to one place, creating a sharp <b>3.6–5.9&times; slowdown cliff</b> (5.86s vs. 1.64s). GBRT's quantile trees inflate uncertainty <code class="ic">&sigma;(x)</code> near extreme outliers—so LCB (<code class="ic">&mu; &minus; 1.96&sigma;</code>) mistakenly scores the cliff as "promising" and re-samples it <b>20 out of 32 times!</b>
        </div>
        <div class="callout ok">
          <b>Takeaway:</b> Bagged axis-aligned trees (<b>RF &amp; ET</b>) stay immune to outlier-variance blowup and independently converge to the <b>exact same 7-parameter winner</b>.
        </div>
      </div>
    </div>
  </div>
  <div class="footer">
    <span>Parth Kapoor (BT2024121) &bull; Novel Surrogate Failure Mode Discovery</span>
    <span>Slide 5 / 8</span>
  </div>
</section>

<!-- ==================== SLIDE 6: PHASE 2 ML EXPERIMENTS ==================== -->
<section class="slide">
  <div class="topbar">
    <h1>5. Phase 2 Extension: Fashion-MNIST Thread Scaling, Pareto &amp; 420-Trial Race</h1>
    <span class="tag">2:55 – 3:35 &bull; Phase 2 ML</span>
  </div>
  <div class="content">
    <div class="grid-2" style="flex: 1.28;">
      <div class="fig-card">
        <img src="__F_ML_PARETO__" alt="Phase 2 Pareto and Thread Scaling"/>
        <div class="fig-cap">Phase 2A: CPU thread scaling (1t fastest), data-fraction diminishing returns &amp; 30-trial Pareto frontier</div>
      </div>
      <div class="fig-card">
        <img src="__F_ML_CONV__" alt="Phase 2B 4-Learner Convergence"/>
        <div class="fig-cap">Phase 2B: 4 learners &times; 3 seeds &times; 35 evals = 420 trials (419/420 valid; refined bounds)</div>
      </div>
    </div>
    <div class="grid-3" style="flex: 0.42;">
      <div class="callout">
        <b>CPU Thread Surprise:</b> <b>1 thread</b> was fastest &amp; 100% deterministic (<b>14.76 s</b>); 2–20 threads slowed down (15.0–16.1 s) due to OpenBLAS sync overhead on small <code class="ic">128&times;784</code> GEMMs.
      </div>
      <div class="callout ok">
        <b>Pareto Tradeoff (Phase 2A):</b> 75% data captures 99.7% of accuracy 25% faster; RF reached <b>90.09%</b> (52.9 s) with a crisp knee at <b>89.86% in 23.86 s</b> (<code class="ic">bs=256</code>).
      </div>
      <div class="callout warn">
        <b>Multi-Seed Race (Phase 2B):</b> <b>RF led every metric</b>—<b>90.25&plusmn;0.06%</b> val mean, hitting &ge;90% on <b>3/3 seeds (median 13 evals)</b> vs. only 2/3 seeds (20–22 evals) for DUMMY.
      </div>
    </div>
  </div>
  <div class="footer">
    <span>Parth Kapoor (BT2024121) &bull; Phase 2 Fashion-MNIST ML Extension</span>
    <span>Slide 6 / 8</span>
  </div>
</section>

<!-- ==================== SLIDE 7: SEALED TEST & CROSS-DOMAIN INSIGHT ==================== -->
<section class="slide">
  <div class="topbar">
    <h1>6. Sealed 10k Test Confirmation &amp; Cross-Domain Knob Importance</h1>
    <span class="tag">3:35 – 4:10 &bull; Cross-Domain Synthesis</span>
  </div>
  <div class="content">
    <div class="grid-2" style="flex: 1.25;">
      <div class="fig-card">
        <img src="__F_ML_TEST__" alt="Phase 2 Sealed Test Confirmation"/>
        <div class="fig-cap">Untouched official 10,000-sample Fashion-MNIST test set (5 fresh seeds: 1001–1005)</div>
      </div>
      <div class="fig-card">
        <img src="__F_CROSS__" alt="Cross-Domain Parameter Importance"/>
        <div class="fig-cap">Normalized RF permutation importance across all 160 AMG &amp; 419 ML trials</div>
      </div>
    </div>
    <div class="grid-2" style="flex: 0.46;">
      <div class="callout ok">
        <b>Sealed Test Confirmation (Zero Leakage):</b> <b>RF = 88.60 &plusmn; 0.20%</b> (+0.49 pp over 88.11% baseline; won 5/5 seeds) with lower variance than GBRT (&plusmn;0.33%). <b>ET</b> found a compact 128-unit winner running <b>25.5% faster</b> (10.89s vs. 14.61s).
      </div>
      <div class="callout">
        <b>Unifying Discovery — Low Effective Dimensionality:</b> Just <b>3 knobs explain 99.5%</b> of HPC AMG sensitivity (<code class="ic">OMP_PROC_BIND</code> 67.8%, <code class="ic">OMP_PLACES</code> 24.7%, <code class="ic">THREADS</code> 7.0%) and <b>93.4%</b> of ML sensitivity (<code class="ic">log(lr)</code> 57.3%, <code class="ic">model_size</code> 18.3%, <code class="ic">batch_size</code> 17.8%)—explaining why axis-aligned RF/ET excel in both domains!
      </div>
    </div>
  </div>
  <div class="footer">
    <span>Parth Kapoor (BT2024121) &bull; Cross-Domain Analysis (Q2 &amp; Q3)</span>
    <span>Slide 7 / 8</span>
  </div>
</section>

<!-- ==================== SLIDE 8: CHALLENGES OVERCOME & CONCLUSION ==================== -->
<section class="slide">
  <div class="topbar">
    <h1>7. Engineering Challenges Faced, Fixes Applied &amp; Future Paper Direction</h1>
    <span class="tag">4:10 – 4:45 &bull; Challenges &amp; Wrap-Up</span>
  </div>
  <div class="content">
    <div class="card" style="flex: 1.22;">
      <div class="card-title blue">Five Real Cluster Challenges &amp; How I Solved Each</div>
      <table class="clean" style="font-size: 13px;">
        <thead>
          <tr><th style="width: 24%;">Challenge Faced</th><th style="width: 34%;">Root Cause Diagnosed</th><th style="width: 42%;">Verified Fix Implemented</th></tr>
        </thead>
        <tbody>
          <tr>
            <td><span class="badge badge-r">1</span> <b>CentOS 7 / Shared Account</b></td>
            <td><code class="ic">glibc 2.17</code> breaks PyPI Ray &amp; PyTorch; <code class="ic">student4</code> shared by ~30 users; stale 2018 docs.</td>
            <td>Isolated Miniforge3 (<code class="ic">conda-forge</code>, Py 3.10.22) inside <code class="ic">~/BT2024121/proj</code> without editing <code class="ic">~/.bashrc</code>; pinned <code class="ic">ConfigSpace==0.7.1</code>.</td>
          </tr>
          <tr>
            <td><span class="badge badge-o">2</span> <b>Silent Upstream AMG Bugs</b></td>
            <td><code class="ic">mmp.c</code> called <code class="ic">setenv()</code> inside <code class="ic">main()</code>; <code class="ic">exe.pl</code> faked 1.0s on crashes with no residual check.</td>
            <td>Wrote <code class="ic">amg_eval.py</code> exporting OpenMP vars pre-launch, 3-repeat median, and enforcing exit 0 + residual &lt; 10<sup>&minus;6</sup>.</td>
          </tr>
          <tr>
            <td><span class="badge badge-b">3</span> <b>ytopt &amp; libEnsemble Quirks</b></td>
            <td><code class="ic">Optimizer.ask()</code> is a generator; <code class="ic">libEnsemble 1.6</code> dropped the last row; parallel runs collided.</td>
            <td>Unpacked <code class="ic">list(opt.ask(1))[0]</code>, exported authoritative <code class="ic">H[H['sim_ended']]</code>, isolated <code class="ic">/tmp</code> dirs per learner.</td>
          </tr>
          <tr>
            <td><span class="badge badge-b">4</span> <b>GP Unsupported in CS</b></td>
            <td>Source audit of <code class="ic">skopt/optimizer.py:302</code> showed <code class="ic">GP</code> raises <code class="ic">RuntimeError</code> with <code class="ic">ConfigSpace</code>.</td>
            <td>Documented the exact source line and ran a fair 4-learner comparison across all supported learners (RF, ET, GBRT, DUMMY).</td>
          </tr>
          <tr>
            <td><span class="badge badge-g">5</span> <b>180s Subnormal ML Stall</b></td>
            <td>Phase 2A <code class="ic">lr &approx; 0.0089</code> caused diverging weights &amp; Xeon OpenBLAS subnormal-float timeouts.</td>
            <td>Added subprocess timeout guards + refined Phase 2B bounds (<code class="ic">lr &isin; [5e-5, 5e-3]</code>), yielding <b>419/420 valid trials</b>.</td>
          </tr>
        </tbody>
      </table>
    </div>
    <div class="grid-2" style="flex: 0.42;">
      <div class="callout ok">
        <b>Conclusion:</b> <b>RF &amp; ET</b> are the most reliable surrogates across both HPC and ML (&gt;93% variance in 3 knobs; 26–28% contended AMG gain; +0.49 pp sealed ML test gain), while <b>GBRT+LCB</b> needs outlier-capped uncertainty near HPC cliffs.
      </div>
      <div class="callout">
        <b>Next Steps (Publication Track):</b> Multi-node MPI AMG via PBS, GPU deep-learning HPO, explicit multi-objective Pareto acquisition, and capped-<code class="ic">&sigma;</code> GBRT fix.<br/>
        <b>Code &amp; Paper:</b> <code class="ic">github.com/Park-bot71/ytopt-amg-ml-autotuning</code>
      </div>
    </div>
  </div>
  <div class="footer">
    <span>Parth Kapoor (BT2024121) &bull; IIIT Bangalore &bull; Thank You!</span>
    <span>Slide 8 / 8</span>
  </div>
</section>

</body>
</html>
"""
    html = (
        html.replace("__F_AMG_CONV__", f_amg_conv)
        .replace("__F_AMG_OVER__", f_amg_over)
        .replace("__F_AMG_4L__", f_amg_4l)
        .replace("__F_ML_PARETO__", f_ml_pareto)
        .replace("__F_ML_CONV__", f_ml_conv)
        .replace("__F_ML_TEST__", f_ml_test)
        .replace("__F_CROSS__", f_cross)
    )
    return html


def main():
    html_path = os.path.join(OUT_DIR, "Parth_Kapoor_5min_Video_Slides.html")
    pdf_path = os.path.join(OUT_DIR, "Parth_Kapoor_5min_Video_Slides.pdf")
    html = build_html()
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)
    print("Wrote HTML:", html_path, f"({os.path.getsize(html_path):,} bytes)")

    chrome = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
    cmd = [
        chrome,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        "file:///" + html_path.replace("\\", "/"),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    print("Chrome rc:", res.returncode, "PDF exists:", os.path.exists(pdf_path),
          "bytes:", os.path.getsize(pdf_path) if os.path.exists(pdf_path) else 0)


if __name__ == "__main__":
    main()
