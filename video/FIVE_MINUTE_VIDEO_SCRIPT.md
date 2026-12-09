# 5-Minute Final Project Video Script & Recording Guide

**Presenter:** Parth Kapoor (Roll No. `BT2024121`, B.Tech CSE, IIIT Bangalore)  
**Target Duration:** **4:35 – 4:45** (strictly under the **5:00 hard cap** — ~655 spoken words at a calm ~140 words/min)  
**Slide Deck:** `video/Parth_Kapoor_5min_Video_Slides.pdf` (or open `video/Parth_Kapoor_5min_Video_Slides.html` full-screen in Chrome/Edge with `F11`)  
**Public Repo:** `https://github.com/Park-bot71/ytopt-amg-ml-autotuning`

> **Rubric Coverage Check:**  
> - **The Code:** `0:55 – 1:40` (Slide 3 + optional 10-second live switch to VS Code / GitHub)  
> - **The Experiments:** `1:40 – 2:20` (Slide 4: Phase 1 AMG) & `2:55 – 3:35` (Slide 6: Phase 2 Fashion-MNIST)  
> - **The Analysis:** `2:20 – 2:55` (Slide 5: 4-learner GBRT cliff trap) & `3:35 – 4:10` (Slide 7: sealed test + cross-domain knob importance)  
> - **Challenges Faced & How Overcome:** `4:10 – 4:45` (Slide 8: 5 concrete cluster challenges & verified fixes)

---

## Word-for-Word Timed Script

### `[0:00 – 0:23]` — Slide 1: Cover & Headline Results *(~52 words)*
**[SCREEN: Slide 1 full-screen]**

> Hi Professor, I'm Parth Kapoor, roll number BT2024121, presenting my HPC project on cross-domain Bayesian autotuning with **ytopt**. Across **610 verified trials** on our 20-core node `master`, I reproduced ECP AMG 1.2 and extended `ytopt-libe` to machine learning HPO—achieving **26–28% speedup** on contended AMG and **+0.49 percentage points** on a sealed ML test set.

---

### `[0:23 – 0:53]` — Slide 2: Paper Foundation & 2-Phase Design *(~72 words)*
**[SCREEN: Advance to Slide 2]**

> Our foundation is Wu et al.'s `ytopt` paper, which fits a Random Forest surrogate to past trials and uses Lower Confidence Bound to navigate large search spaces. Notice three separate layers: HPC system knobs, ML hyperparameters, and the search learner. Since the paper only tests Random Forest on HPC codes, I ask three questions: how do all four `ytopt` learners handle AMG baselines and cliffs, how do they extend to CPU Fashion-MNIST, and why?

---

### `[0:53 – 1:35]` — Slide 3: Code Walkthrough & Reproducibility *(~92 words)*
**[SCREEN: Advance to Slide 3 — optional: Alt-Tab for 6–8 seconds to show `phase1_amg/amg_eval.py` in VS Code or GitHub, then return to slides]**

> Here is the core code I wrote. On the left, `amg_eval.py` fixes two silent upstream bugs: it exports all four OpenMP affinity variables *before* `mpirun` instead of inside `main()`, compiles variants in `/tmp`, takes the median of three runs, and rejects any trial unless exit code is zero and residual is below `1e-6`. In the middle, `ytopt_asktell.py` unpacks `Optimizer.ask()`'s generator and exports `libEnsemble`'s authoritative `H` array so the last trial is never dropped. On the right, `train_mlp_worker.py` isolates single-core ML subprocesses while keeping the 10k test set sealed.

---

### `[1:35 – 2:12]` — Slide 4: Phase 1 AMG 1.2 Experiments & Baselines *(~84 words)*
**[SCREEN: Advance to Slide 4 — point cursor to left trajectory plot, then right confirmation bars]**

> In Phase 1, I ran 160 verified AMG 1.2 trials across 3,888 OpenMP and Intel `#pragma unroll` configs with `mpiicc 18.0.2`. Every trial passed residual verification. Establishing solid baselines proved crucial. On a quiet node, single-node AMG is bandwidth-saturated, so Random Forest's 16-thread `spread` winner improves mean time 1.7%—matching single-node Theta—while cutting variance **3.3×**. Under real eight-user contention, however, default 20-thread AMG slows 40% to 2.17 seconds, while the same 16-thread `spread` config stays at 1.56–1.61 seconds—**26 to 28% faster**—leaving four OS headroom cores.

---

### `[2:12 – 2:45]` — Slide 5: Phase 1 Analysis — 4-Learner Race & GBRT Cliff Trap *(~76 words)*
**[SCREEN: Advance to Slide 5 — point to orange GBRT bar in middle chart and summary table on right]**

> Comparing all four learners on AMG revealed our sharpest discovery. `OMP_PROC_BIND=master` pins threads to one place, creating a 3.6 to 5.9× slowdown cliff. Random Forest and Extra Trees rapidly avoid it—hitting `master` only 2 to 3 times post-init—and independently find the exact same 7-parameter winner. Random search hits it 13 times. Strikingly, **GBRT falls into an LCB variance trap**: quantile trees inflate uncertainty near outliers, causing `μ − 1.96σ` to re-sample `master` **20 of 32 times**—worse than random search.

---

### `[2:45 – 3:23]` — Slide 6: Phase 2 Fashion-MNIST Experiments *(~88 words)*
**[SCREEN: Advance to Slide 6 — point to left thread-scaling & Pareto plot, then right 3-seed convergence plot]**

> In Phase 2, I extended `ytopt-libe` to CPU Fashion-MNIST neural-network tuning on fixed 50k/10k/10k splits. Baseline thread scaling uncovered a classic CPU systems effect: **one thread** was fastest and 100% deterministic at 14.76 seconds, while 2–20 threads slowed from OpenBLAS sync overhead on small matrices. Using 75% data kept 99.7% accuracy 25% faster, and Phase 2A traced a Pareto knee at 89.86% in 23.9 seconds. Across 420 Phase 2B trials, **Random Forest** led every metric—reaching 90%+ on all three seeds in a median of 13 evals versus 20–22 for random search.

---

### `[3:23 – 3:58]` — Slide 7: Sealed Test Confirmation & Cross-Domain Discovery *(~78 words)*
**[SCREEN: Advance to Slide 7 — point to left test bars, then right cross-domain importance bars]**

> Evaluating on the untouched 10,000-sample test set across five fresh seeds confirmed real generalization: Random Forest reached **88.60 ± 0.20%**, beating the 88.11% baseline on five of five seeds with tighter variance than GBRT, while Extra Trees found a compact model **25.5% faster**. Finally, permutation importance across all 579 valid trials explains *why* Random Forest and Extra Trees win in both worlds: **low effective dimensionality**. Just three knobs drive **99.5%** of AMG variance and **93.4%** of ML variance.

---

### `[3:58 – 4:38]` — Slide 8: Challenges Overcome & Future Paper Roadmap *(~86 words)*
**[SCREEN: Advance to Slide 8]**

> Briefly, five real engineering challenges shaped this work. CentOS 7's `glibc 2.17` and our shared `student4` account broke modern wheels—solved via an isolated Miniforge3 stack and pinned `ConfigSpace 0.7.1`. I caught and fixed upstream AMG's `setenv()` and fake-1-second bugs, fixed `ytopt`'s generator API and `libEnsemble`'s dropped final row, verified in source that Gaussian Process raises a `RuntimeError` with `ConfigSpace`, and resolved 180-second OpenBLAS subnormal timeouts at high learning rates. All code, logs, and the two-page paper are on GitHub. Next, I plan to scale this to multi-node MPI AMG and outlier-capped GBRT for publication. Thank you!

---

## Pre-Recording & Submission Checklist

1. **Practice once with a stopwatch:** Read at your normal calm voice. Target **4:35 – 4:48**. If you cross **4:52**, trim 10 seconds by skipping the live VS Code switch (Slide 3 already displays clean syntax-highlighted code from all three files!).
2. **Display setup (1080p clean look):**
   - Open `video/Parth_Kapoor_5min_Video_Slides.pdf` in Chrome/Edge/Adobe Reader in **Full Screen (`F11` or `Ctrl+L`)**, OR open `video/Parth_Kapoor_5min_Video_Slides.html` and click through slides cleanly.
   - Close notifications (Windows Focus Assist / Do Not Disturb ON).
   - Use your mouse cursor as a subtle laser pointer when referencing the orange GBRT bar (Slide 5), the Pareto knee (Slide 6), and the top-3 importance bars (Slide 7).
3. **Recording settings (OBS Studio / Loom / Windows Clipchamp / PowerPoint):**
   - Resolution: **1920×1080 (16:9)**, 30 fps.
   - Audio: Record a 5-second test first and play it back to verify crisp voice volume and no fan hum.
   - Verify the final `.mp4` length is **strictly ≤ 5:00** (aim for **4:40–4:50**).
4. **Google Drive sharing check (Professor explicitly warned about this!):**
   - Upload `Parth_Kapoor_BT2024121_ytopt_5min_Video.mp4` to Google Drive.
   - Right-click → **Share** → **General access** → change *Restricted* to **"Anyone with the link"** with role **Viewer**.
   - Test the link in an **Incognito / Private browser window** before submitting to confirm it plays without asking for sign-in!
5. **Final submission files to send/upload:**
   - **2-Page PDF:** `paper/Parth_Kapoor_BT2024121_ytopt_2page.pdf`
   - **5-Minute Video (or verified public Google Drive link):** ≤ 5:00 `.mp4`
   - **Public GitHub Repo (cited on Page 1 of the PDF):** `https://github.com/Park-bot71/ytopt-amg-ml-autotuning`
