# AI-Generated Code & Prompts Log (Course Requirement)

This file records every AI-assisted script created for the project, the exact prompt/goal that produced it, and a plain-language summary suitable for presentation documentation.

---

## Entry 1 — Phase 1 AMG 1.2 `ytopt-libe` Evaluation, Search, Confirmation, and Plotting Scripts

* **Date:** 2026-12-02
* **Files Generated:**
  * `phase1_amg/amg_eval.py`
  * `phase1_amg/ytopt_asktell.py`
  * `phase1_amg/run_amg_ytopt.py`
  * `phase1_amg/confirm_amg.py`
  * `phase1_amg/plot_amg.py`
* **Exact User Prompt Context:**
  > Switched Phase 1 reproduction benchmark from XSBench to AMG 1.2 per professor feedback ("switch from xsbench to fft or AMG as well if possible and to get a correct and good baseline as if that is wrong the whole thing goes wrong"). Build clean, bug-fixed `ytopt-libe` scripts targeting `master` (CentOS 7, 20-core dual-socket Xeon E5-2630 v4, Intel `mpiicc` 18.0.2, Python 3.10 `ytune` env) with verified mathematical residual checking (`Final Relative Residual Norm < 1e-6`), pre-launch OpenMP environment export, 3-repeat median timing during search, 5-repeat interleaved confirmation against 20-thread and 10-thread baselines, and matplotlib plots.
* **Plain-Language Explanation (10th-Grade Presentation Level):**
  * **`amg_eval.py`** acts like the lab technician: it takes one knob combination suggested by `ytopt`, fills those settings into the AMG C template (`mmp.c`), compiles a temporary program, runs it 3 times with the exact OpenMP settings turned on, checks that the math answer is accurate (residual error below `1e-6`), and reports the middle (median) time.
  * **`ytopt_asktell.py`** is the messenger between `libEnsemble` (the coordinator) and `ytopt`'s Random Forest brain, recording every trial and how long the brain took to think (`gen_sec`).
  * **`run_amg_ytopt.py`** sets up the 7 tuning knobs (3,888 possible settings), starts `ytopt` with one worker at a time so runs don't fight over CPU cores, and saves all results to `results.csv`.
  * **`confirm_amg.py`** double-checks the winning setting in a fair head-to-head race against two unmodified baselines (20 threads and 10 threads), alternating runs 5 times so background cluster activity treats all three fairly.
  * **`plot_amg.py`** draws the charts showing how `ytopt` improved over time and how much overhead it added.

---

## Entry 2 — Phase 1 Final-Row CSV Fix

* **Date:** 2026-12-02
* **Files Edited:** `phase1_amg/ytopt_asktell.py`, `phase1_amg/run_amg_ytopt.py`
* **Why / Prompt Context:** The 6-eval AMG pilot showed all 6 trials executed, but `results.csv` had only 5 rows because `libEnsemble` stops the persistent generator right after `sim_max` finishes without sending the final `calc_in`. Fixed by storing `gen_sec` in `gen_specs['out']` and writing all completed evaluations directly from `libEnsemble`'s authoritative history array `H[H['sim_ended']]`.

---

## Entry 3 — Phase 2 Fashion-MNIST ML Hyperparameter Tuning, Pareto Tradeoff & Multi-Learner Comparison Suite

* **Date:** 2026-12-02
* **Files Generated:**
  * `phase2_ml/prepare_fashion_mnist.py`
  * `phase2_ml/train_mlp_worker.py`
  * `phase2_ml/run_ml_baseline_and_threads.py`
  * `phase2_ml/run_ml_ytopt.py`
  * `phase2_ml/confirm_ml.py`
  * `phase2_ml/plot_ml.py`
* **Exact User Prompt Context:**
  > Extend the `arXiv:2303.16245` `ytopt` workflow to a reproducible CPU machine-learning training workload (Fashion-MNIST `MLPClassifier` in `scikit-learn`, compatible with CentOS 7 `glibc 2.17`). Use a fixed stratified 50k/10k/10k train/validation/test split (test set never touched during tuning), prevent CPU thread oversubscription via `--nworkers 2` and explicit pre-launch `OMP/OPENBLAS/MKL` thread env vars, study the accuracy-vs-training-time tradeoff over `data_fraction` and `cpu_threads` (Phase 2A), and compare natively supported `ConfigSpace` learners `RF`, `ET`, `GBRT`, and built-in random search `DUMMY` across the same search space, 40-eval budget, and 3 random seeds with 5-seed untouched test-set confirmation (Phase 2B).
* **Plain-Language Explanation (10th-Grade Presentation Level):**
  * **`prepare_fashion_mnist.py`** downloads 70,000 small clothing images once and locks them into three fixed piles: 50,000 practice questions (train), 10,000 quiz questions (validation, used while tuning), and 10,000 sealed final-exam questions (test, kept locked until the very end).
  * **`train_mlp_worker.py`** trains one neural network with a chosen recipe (learning rate, batch size, network size, regularization, activation, data fraction, and CPU threads) in its own clean process so threads never collide.
  * **`run_ml_baseline_and_threads.py`** tests the default recipe across 1 to 20 CPU threads and different data fractions to establish a fair starting baseline and verify all 4 search brains work.
  * **`run_ml_ytopt.py`** runs `ytopt` either to map the accuracy-vs-speed tradeoff (`--mode tradeoff`) or to race the four search brains (`RF`, `ET`, `GBRT`, `DUMMY`) under identical rules (`--mode hpo`).
  * **`confirm_ml.py`** opens the sealed 10,000-image final exam and grades each method's winning recipe 5 times with fresh random seeds so we report honest mean ± standard deviation scores.
  * **`plot_ml.py`** draws the convergence curves, Pareto accuracy-vs-speed plot, thread scaling plot, and final test-accuracy comparison chart.

---

## Entry 4 — Phase 2B Data-Driven Search-Space Refinement & Resumable Multi-Learner Sweep Script

* **Date:** 2026-12-02
* **Files Edited / Generated:**
  * `phase2_ml/run_ml_ytopt.py` (refined `--mode hpo` bounds based on Phase 2A results)
  * `phase2_ml/confirm_ml.py` (default `--cpu-threads 1` matching verified fastest deterministic thread count)
  * `phase2_ml/run_phase2b_sweep.sh` (resumable runner for Option A: 4 learners × 3 seeds × 35 evals = 420 trials, followed by 5-seed untouched test confirmation and figure generation)
* **Exact User Prompt / Approval:** User approved (1) empirically refined search bounds (`lr ∈ [5e-5, 5e-3]`, `alpha ∈ [1e-5, 2e-2]`, `batch_size ∈ [64, 128, 256, 512]`, eliminating the 180 s OpenBLAS subnormal timeout observed at `lr ≈ 0.0089` in Phase 2A and adding headroom around the `90.09%` optimum) and (2) Option A (`4 learners × 3 seeds × 35 evals = 420 trials`).
* **Plain-Language Explanation (10th-Grade Presentation Level):**
  * After our first ML run showed that super-high learning rates (`~0.009`) caused numerical slowdowns and that the best models preferred smaller learning rates and stronger regularization, we tightened the search box cleanly and ran a fair race between all four search brains (`RF`, `ET`, `GBRT`, and random guessing `DUMMY`). Each brain gets 35 tries, repeated across 3 different random starting points (105 tries per brain, 420 total), running 1 CPU core per brain so they never interfere with each other. At the end, every brain's winning recipe is graded 5 times on the sealed 10,000-image test exam.

---

## Entry 5 — Project Documentation (`README.md`) & 10th-Grade Presentation Guide (`PRESENTATION_OUTLINE.md`)

* **Date:** 2026-12-02
* **Files Generated:**
  * `README.md`
  * `PRESENTATION_OUTLINE.md`
* **Exact User Prompt / Context:** Compiled all verified experimental results from Phase 1 (AMG 1.2, 40/40 valid trials + 5-run interleaved confirmation) and Phase 2 (Fashion-MNIST baseline, thread scaling, 30-trial tradeoff study, 420-trial 4-learner comparison across 3 seeds + 5-seed untouched test-set confirmation) into reproducible code documentation and an 11-slide final presentation outline accessible to a 10th-grade student.

---

## Entry 6 — Phase 1 AMG 4-Learner Comparison (`RF` vs `ET` vs `GBRT` vs `DUMMY`) & Cross-Domain Parameter Importance Analysis

* **Date:** 2026-12-09
* **Files Generated:**
  * `phase1_amg/run_phase1_learners.sh` (resumable sequential runner for `ET`, `GBRT`, `DUMMY` matching existing `RF` run: 40 evals, `ni=8`, `kappa=1.96`, `seed=1234`, `repeats=3`)
  * `phase1_amg/confirm_amg_learners.py` (5-round interleaved confirmation across Baseline 20t, Baseline 10t, and all 4 learner winners)
  * `phase1_amg/analyze_cross_domain.py` (computes post-exploration exploitation stats, `OMP_PROC_BIND=master` hit avoidance, RF permutation importance & one-way $\eta^2$ across 160 AMG trials and 419 ML trials, and generates `phase1_amg_4learners.png` + `cross_domain_importance.png`)
  * `.gitignore` (keeps standalone GitHub repository clean of unrelated `bakeshop_lab/` and Python bytecode caches)
* **Exact User Prompt Context:** Add the 4-learner comparison (`ET`, `GBRT`, `DUMMY` alongside existing `RF`) on Phase 1 AMG with identical 40-eval budget, `seed=1234`, `repeats=3`, pull CSVs and plots, and prepare a clean standalone GitHub repository via `gh` CLI.

---

## Entry 7 — Final Two-Page IEEE Paper (`PDF` + `IEEEtran` `.tex`) & 5-Minute Video Presentation Kit

* **Date:** 2026-12-10
* **Files Generated:**
  * `paper/build_2page_paper.py` (reads verified CSVs/JSONs from `results_from_master/` to build crisp inline vector SVG figures and compile the exact 2-page IEEE two-column PDF via headless Chrome)
  * `paper/Parth_Kapoor_BT2024121_ytopt_2page.pdf` & `paper/Parth_Kapoor_BT2024121_ytopt_2page.html`
  * `paper/Parth_Kapoor_BT2024121_ytopt_2page.tex` (matching Overleaf-ready `IEEEtran` LaTeX source for future workshop/SRS submission)
  * `video/build_video_slides.py` → `video/Parth_Kapoor_5min_Video_Slides.html` & `video/Parth_Kapoor_5min_Video_Slides.pdf` (8-slide 16:9 widescreen deck with all verified cluster figures embedded)
  * `video/FIVE_MINUTE_VIDEO_SCRIPT.md` (strictly timed 644-word word-for-word script ≈ 4:35 at 140 wpm covering code, experiments, analysis, challenges, and fixes, plus recording/Google Drive checklist)
* **Exact User Prompt Context:** Build the final course submission modeled cleanly on the instructor's IEEE two-column 2-page HiPC SRS sample PDF (author: Parth Kapoor, Roll No. `BT2024121`, B.Tech CSE, IIIT Bangalore, `parth.kapoor@iiitb.ac.in`) and prepare a complete 5-minute video presentation deck and word-for-word timed script covering code, experiments, analysis, challenges faced, and how they were overcome.
* **Plain-Language Explanation:** `build_2page_paper.py` pulls every single experimental number directly from the raw cluster CSV/JSON logs—zero manual transcription errors—and lays out a publication-ready 2-page IEEE paper with custom vector charts. `build_video_slides.py` turns the 7 cluster plots and key code fixes into an 8-slide widescreen deck paired with a word-count-checked 4:35 recording script so the final video stays strictly under the 5-minute limit.
