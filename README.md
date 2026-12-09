# Autotuning HPC & Machine Learning Workloads with `ytopt`

Course project by **Parth Kapoor** (Roll No. `BT2024121`, B.Tech CSE, IIIT Bangalore) reproducing a scoped single-node HPC experiment from Wu et al. ([arXiv:2303.16245](https://arxiv.org/abs/2303.16245)) and extending `ytopt` (`ytopt-libe`) to CPU machine-learning hyperparameter tuning, accuracy-vs-time Pareto analysis, and a controlled cross-domain 4-learner comparison across **610 verified cluster trials**.

### Final Submission Deliverables
* **2-Page IEEE Paper (PDF):** [`paper/Parth_Kapoor_BT2024121_ytopt_2page.pdf`](paper/Parth_Kapoor_BT2024121_ytopt_2page.pdf) (plus Overleaf-ready [`IEEEtran` `.tex`](paper/Parth_Kapoor_BT2024121_ytopt_2page.tex))
* **5-Minute Video Slide Deck:** [`video/Parth_Kapoor_5min_Video_Slides.pdf`](video/Parth_Kapoor_5min_Video_Slides.pdf) / [`.html`](video/Parth_Kapoor_5min_Video_Slides.html)
* **5-Minute Timed Script & Checklist:** [`video/FIVE_MINUTE_VIDEO_SCRIPT.md`](video/FIVE_MINUTE_VIDEO_SCRIPT.md)
* **AI Transparency Log:** [`AI_PROMPTS_LOG.md`](AI_PROMPTS_LOG.md)

---

## 1. Environment & Pinned Provenance (`master`)

All experiments were executed on the cluster node `master.local` inside an isolated user directory (`~/BT2024121/proj`, no `sudo`, shared `~/.bashrc` untouched):

* **OS & libc:** CentOS Linux 7.4.1708 (Core), GNU libc (`glibc`) `2.17`
* **Hardware:** 2× Intel Xeon E5-2630 v4 @ 2.20 GHz (**20 physical cores**, 2 NUMA sockets × 10 cores, 1 thread/core), 220 GiB RAM
* **Compilers & MPI:** Intel C Compiler `icc 18.0.2` via `mpiicc -qopenmp -O3` (Intel MPI 2018 Update 2), GCC 4.8.5
* **Python stack:** Isolated Miniforge3 (`conda-forge`, `glibc >= 2.17`) → `ytune` env with Python `3.10.22`, `scikit-learn 1.2.2`, `scipy 1.10.1`, `numpy 1.26.4`, `ConfigSpace 0.7.1`, `libensemble 1.6.1`, `dh-scikit-optimize 0.9.5`, `autotune 0.0.1`, `ytopt 1.1.0`
* **Pinned Git Commits:**
  * [`ytopt-team/ytopt`](https://github.com/ytopt-team/ytopt) (`main`): `75c45a9e1c9d091e7abc1fdd975c32c4fa01b7b5`
  * [`ytopt-team/scikit-optimize`](https://github.com/ytopt-team/scikit-optimize) (`master`): `39da38871556192d7dafc64d962753110c739501`
  * [`ytopt-team/autotune`](https://github.com/ytopt-team/autotune) (`version1`): `a226d3cf585f8a936aa8e31419b37172b1d6481e`

### Source-Code Findings Verified Before Running
1. [`ytopt.readthedocs.io`](https://ytopt.readthedocs.io/en/latest/) is frozen at a 2018 revision (`392abed5`, Python 3.6); the current GitHub repo recommends **`ytopt-libe`** (libEnsemble) and **`ConfigSpace==0.7.1`** (`get_hyperparameter_names()` was removed in ConfigSpace 1.x).
2. In `ytopt-team/scikit-optimize/skopt/optimizer/optimizer.py` (lines 302–303), **Gaussian Process (`GP`) explicitly raises `RuntimeError("GP estimator is not available with ConfigSpace!")`**. Therefore, `RF`, `ET`, `GBRT`, and `DUMMY` (built-in random search via `n_initial_points = inf`) are the four natively supported learners on `ConfigSpace`.
3. In upstream `AMG/Summit/amg2013/autotuning/mmp.c` and `exe.pl`, OpenMP env vars were set via `setenv()` inside `main()` (which OpenMP runtimes may ignore after startup) and failures fell back to `1.0 s` without checking `Final Relative Residual Norm`. Our [amg_eval.py](phase1_amg/amg_eval.py) fixes both.

---

## 2. Repository Layout

```text
HPC/
├── README.md                       # This project & code documentation
├── AI_PROMPTS_LOG.md               # Exact AI prompts & plain-language summaries
├── PRESENTATION_OUTLINE.md         # 10th-grade-accessible final slide deck guide
├── paper/
│   ├── build_2page_paper.py        # Reproducible builder (reads results_from_master/ -> vector SVG + PDF)
│   ├── Parth_Kapoor_BT2024121_ytopt_2page.pdf   # Final 2-page IEEE two-column submission PDF
│   ├── Parth_Kapoor_BT2024121_ytopt_2page.tex   # Matching IEEEtran LaTeX source (Overleaf-ready)
│   └── Parth_Kapoor_BT2024121_ytopt_2page.html  # Standalone HTML/SVG paper source
├── video/
│   ├── build_video_slides.py       # Reproducible builder for 8-slide 16:9 presentation deck
│   ├── Parth_Kapoor_5min_Video_Slides.pdf       # 8-slide 16:9 presentation PDF for recording
│   ├── Parth_Kapoor_5min_Video_Slides.html      # Self-contained 16:9 HTML slides
│   └── FIVE_MINUTE_VIDEO_SCRIPT.md              # Strictly timed 644-word script (~4:35) + checklist
├── phase1_amg/
│   ├── amg_eval.py                 # Code-mold substitution, mpiicc compile, pre-launch OpenMP env, residual check
│   ├── ytopt_asktell.py            # libEnsemble 1.6 persistent generator wrapping ytopt Optimizer
│   ├── run_amg_ytopt.py            # Phase 1 driver (RF/ET/GBRT/DUMMY + LCB kappa=1.96, nworkers=2)
│   ├── run_phase1_learners.sh      # Sequential 4-learner AMG sweep (RF, ET, GBRT, DUMMY, 40 evals each)
│   ├── confirm_amg.py              # 5-repeat interleaved confirmation (quiet node, RF vs 20t & 10t baselines)
│   ├── confirm_amg_learners.py     # 5-repeat interleaved confirmation across all 4 AMG learners + baselines
│   ├── analyze_cross_domain.py     # Cross-domain HPC vs ML learner stats & parameter importance (RF perm + eta^2)
│   └── plot_amg.py                 # Generates Phase 1 convergence, overhead & confirmation figures
├── phase2_ml/
│   ├── prepare_fashion_mnist.py    # Downloads Fashion-MNIST once + saves fixed stratified 50k/10k/10k split
│   ├── train_mlp_worker.py         # Isolated subprocess MLPClassifier trainer with explicit BLAS/OMP threads
│   ├── run_ml_baseline_and_threads.py  # Thread scaling (1..20), data-fraction pilot, 4-learner ConfigSpace test
│   ├── run_ml_ytopt.py             # Phase 2 driver (--mode tradeoff and --mode hpo)
│   ├── run_phase2b_sweep.sh        # Resumable Option A runner (4 learners x 3 seeds x 35 evals = 420 trials)
│   ├── confirm_ml.py               # 5-seed confirmation on untouched 10k test set
│   └── plot_ml.py                  # Generates Phase 2 convergence, Pareto/thread & test-confirmation figures
└── results_from_master/            # Pulled figures, logs, and CSV/JSON summaries from master
```

---

## 3. Summary of Verified Experimental Results

### Phase 1 — Scaled Single-Node Reproduction of AMG 1.2 (`arXiv:2303.16245`)
* **Workload:** AMG 1.2 3D Laplace `-laplace -n 100 100 100 -P 1 1 1` (1,000,000 grid points, 1 MPI rank × OpenMP), compiled with `mpiicc -O3 -qopenmp` (supports `#pragma unroll(3)` / `#pragma unroll(6)`).
* **Search:** 40 evaluations (3-repeat median per eval), `RF` + `LCB` (`κ = 1.96`), 7 parameters (3,888 configs). **40/40 valid** (`Final Relative Residual Norm < 1e-6`), completed in `442.16 s`.
* **Best configuration found (Eval 23, `1.503 s` median):** `p0=16` threads, `p1=threads`, `p2='#pragma unroll'`, `p3=' '`, `p4='#pragma unroll'`, `p5=spread`, `p6=static`.
* **5-Run Interleaved Confirmation — Quiet Node (Dec 2, load ~2–3) vs. Contended Node (Dec 9, load ~11, 8 users):**

| Configuration | Quiet Node Mean ± Std (s) | Contended Node Mean ± Std (s) | Contended Median (s) | Max Residual |
| :--- | :---: | :---: | :---: | :---: |
| Baseline (20 threads, paper full-core rule) | 1.552 ± 0.057 | 2.174 ± 0.120 | 2.207 | 7.56e-07 |
| Baseline (10 threads, 1 NUMA socket) | 1.537 ± 0.030 | 1.689 ± 0.050 | 1.682 | 4.63e-07 |
| **`RF` Winner** (`16t, threads, spread, static, unroll`) | **1.525 ± 0.017** | **1.606 ± 0.042** *(−26.1% vs 20t)* | 1.592 | 6.49e-07 |
| **`ET` Winner** *(identical config to `RF`!)* | — | **1.560 ± 0.057** *(−28.2% vs 20t)* | **1.546** | 6.49e-07 |
| **`GBRT` Winner** (`16t, spread, +omp parallel for`) | — | **1.571 ± 0.061** *(−27.7% vs 20t)* | 1.560 | 6.49e-07 |
| `DUMMY` Winner (`10t, cores, spread, auto, unroll(6)`) | — | 1.643 ± 0.059 *(−24.4% vs 20t)* | 1.619 | 4.63e-07 |

* **Phase 1 AMG 4-Learner Exploitation Efficiency (40 Evals Each, 160/160 Valid, `ni=8`, `seed=1234`):**

| Learner | Best Search Median (s) | Best Eval # | Post-Init Mean / Median (Evals 9–40) | `OMP_PROC_BIND=master` Hits (Post-Init / Total) | Surrogate `gen_sec` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`RF`** | **1.503** | 23 | 2.193 s / **1.548 s** | 3 / 6 | 2.07 ± 0.29 s |
| **`ET`** | 1.559 | 31 | **2.029 s** / 1.794 s | **2 / 7** | 2.06 ± 0.30 s |
| `DUMMY` | 1.535 | 37 | 3.024 s / 2.013 s | 13 / 16 | **0.96 ± 0.13 s** |
| `GBRT` | 1.557 | 21 | 4.329 s / 2.293 s | **20 / 23** *(LCB cliff trap!)* | 2.25 ± 0.36 s |

* **Key HPC Findings:**
  1. **Two-regime baseline insight:** On a quiet node, single-node dual-socket Xeon AMG (`-n 100`) is memory-bandwidth-saturated under `mpiicc -O3` (+1.7% mean gain, **3.3× tighter variance** `±0.017 s` vs `±0.057 s`). Under realistic shared-node contention (load ~11), `baseline_20t` degrades by +40% (`2.174 s`), while the `16t + spread + unroll` config independently discovered by **both `RF` and `ET`** stays fast (**26%–28% faster than `baseline_20t`** and **5%–8% faster than `baseline_10t`**).
  2. **`GBRT` LCB failure mode on performance cliffs:** While `RF` (3 hits) and `ET` (2 hits) quickly learned to avoid `OMP_PROC_BIND=master` (which causes 3.6×–5.9× slowdowns), `GBRT`'s quantile uncertainty estimator inflated $\sigma(x)$ near extreme outliers, causing `LCB = μ - 1.96σ` to re-sample `master` on **20 of 32** post-init trials (worse post-init mean than random search!).
  3. **Cross-domain parameter importance (`analyze_cross_domain.py`):**
     * **HPC AMG (`n=160` trials):** `OMP_PROC_BIND` (**67.8%** RF permutation importance, $\eta^2=0.500$), `OMP_PLACES` (**24.7%**), and `OMP_NUM_THREADS` (**7.0%**) explain **99.5%** of sensitivity; all 3 code pragmas + `OMP_SCHEDULE` combined account for `<0.6%`.
     * **ML Fashion-MNIST (`n=419` trials):** `learning_rate` (**57.3%**, $\eta^2=0.195$), `model_size` (**18.3%**, $\eta^2=0.175$), and `batch_size` (**17.8%**) explain **93.4%** of sensitivity; `activation` (3.6%) and `alpha` (3.1%) are secondary.
     * Across both domains, **low effective dimensionality (2–3 dominant knobs)** explains why tree-ensemble surrogates (`RF`, `ET`) excel without needing dense sampling of all dimensions.

---

### Phase 2A — Fashion-MNIST MLP Baseline, Thread Scaling & Tradeoff Study
* **Dataset:** Fashion-MNIST, fixed stratified **50,000 train / 10,000 validation / 10,000 untouched test** (`seed=42`).
* **CPU thread scaling (default MLP, `bs=128, hidden=128`):** `1` thread was **fastest and 100% deterministic** (`14.76 s`, `89.35%` val acc), whereas `2–20` threads ran slower (`14.99–16.13 s`) due to OpenBLAS thread-sync overhead on small GEMMs.
* **Data-fraction pilot (`1` thread):** `25%` → `3.87 s / 86.83%`; `50%` → `7.52 s / 87.68%`; `75%` → `10.92 s / 89.11%`; `100%` → `14.50 s / 89.35%` (75% data captures 99.7% of accuracy in 25% less time).
* **Joint tradeoff run (`ytopt RF`, 30 evals):** Improved validation accuracy from `89.35%` → **`90.09%`** (`lr=1e-4, bs=64, 256_128, alpha=8.2e-3, relu`) and revealed a strong Pareto sweet spot at **`89.86%` in `23.86 s`** (`bs=256`). Also caught a real numerical systems issue: `lr ≈ 0.0089` caused diverging-float OpenBLAS slowdowns (`94–180 s`), motivating our empirically refined Phase 2B bounds (`lr ∈ [5e-5, 5e-3]`, `alpha ∈ [1e-5, 2e-2]`, `bs ∈ [64..512]`).

---

### Phase 2B — Controlled Search-Learner Comparison (`RF` vs `ET` vs `GBRT` vs `DUMMY`)
* **Protocol:** Same 5-parameter `ConfigSpace`, `data_fraction=1.0`, `cpu_threads=1`, `max_iter=20`, `acq_func='LCB'`, `κ=1.96`, `n_initial_points=8`, **35 evals × 3 search seeds (`101, 202, 303`) = 420 trials** (`419/420` valid).
* **Best Validation Accuracy Across 3 Search Seeds & 5-Seed Untouched Test Confirmation:**

| Method | Search Best Val Acc (3 Seeds Mean ± Std) | Untouched Test Acc (5 Seeds Mean ± Std) | Confirmed Train Time (s) |
| :--- | :---: | :---: | :---: |
| Default Baseline | 89.35% *(fixed)* | 88.11% ± 0.22% | 14.61 ± 0.16 |
| **`RF` (Random Forest — paper)** | **90.25% ± 0.06%** *(90.23, 90.32, 90.20)* | **88.60% ± 0.20%** *(+0.49 pp)* | 19.75 ± 0.05 |
| `GBRT` (Gradient Boosted Trees) | 89.99% ± 0.26% *(90.10, 89.69, 90.18)* | 88.60% ± 0.33% *(+0.49 pp)* | 19.75 ± 0.04 |
| `DUMMY` (Built-in Random Search) | 90.12% ± 0.15% *(90.24, 89.95, 90.16)* | 88.50% ± 0.16% *(+0.39 pp)* | 19.02 ± 0.06 |
| `ET` (Extra Trees) | 90.05% ± 0.04% *(90.10, 90.03, 90.02)* | 88.21% ± 0.14% *(+0.10 pp)* | **10.89 ± 0.04** |

* **Supported conclusion:** On this 5-parameter CPU Fashion-MNIST MLP space with a 35-evaluation budget, **`ytopt`'s default Random Forest (`RF`) achieved the highest mean validation accuracy (`90.25%`), lowest validation variance among top methods (`±0.06%`), and tied for the highest untouched test accuracy (`88.60% ± 0.20%`, +0.49 pp over baseline across 5/5 confirmation seeds)**. Random search (`DUMMY`) was surprisingly competitive on mean accuracy (`88.50%`), confirming that on moderate 5D spaces strong baselines are essential, while `RF` gave the most consistent search reliability across random seeds. `ET` discovered a compact 128-unit model that ran **25.5% faster** than baseline (`10.89 s` vs. `14.61 s`) while still slightly outperforming it.

---

## 4. References
1. X. Wu et al., *"ytopt: Autotuning Scientific Applications for Energy Efficiency at Large Scales,"* CUG'23 / [arXiv:2303.16245](https://arxiv.org/abs/2303.16245) (*Concurrency and Computation: Practice and Experience*, Vol. 37(1): e8322, 2025).
2. `ytopt` Repository: [https://github.com/ytopt-team/ytopt](https://github.com/ytopt-team/ytopt)
3. `ytopt-team/scikit-optimize`: [https://github.com/ytopt-team/scikit-optimize](https://github.com/ytopt-team/scikit-optimize)
4. `ytopt-team/autotune`: [https://github.com/ytopt-team/autotune](https://github.com/ytopt-team/autotune)
5. LLNL AMG Proxy Application: [https://github.com/LLNL/AMG](https://github.com/LLNL/AMG)
6. H. Xiao, K. Rasul, and R. Vollgraf, *"Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms,"* [arXiv:1708.07747](https://arxiv.org/abs/1708.07747), 2017.
