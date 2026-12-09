# Final Presentation Guide (Understandable to a 10th-Grade Student)

**Title:** *Teaching a Computer to Tune Itself: From Supercomputer Math Solvers to Machine Learning with `ytopt`*
**Target Audience:** 10th-grade clarity with real, verified cluster evidence for your professor.
**Estimated Length:** 8–10 minutes (11 clean slides).

---

## Slide 1 — The Everyday Problem: Too Many Knobs!
* **Visual:** Cartoon/diagram of a dashboard with 7 dials (speed, accuracy, threads, batch size) leading to thousands/millions of combinations.
* **Plain-English Script:**
  > "Imagine baking cookies with 7 different settings—oven temperature, baking time, sugar, butter, tray position. Even with just a few choices for each dial, there are thousands or millions of recipes. Supercomputer programs and AI models have the exact same problem: testing every setting by hand would take months. My project tests a tool called **`ytopt`** from Argonne National Lab that teaches the computer to find great settings automatically."

## Slide 2 — How `ytopt` Works (Smart Guessing vs. Blind Guessing)
* **Visual:** Simple 4-box loop: `Pick a setting → Run & Measure → Update "Mental Map" (Random Forest) → Pick a Smarter Setting`.
* **Plain-English Script:**
  > "Instead of trying settings blindly, `ytopt` uses **Bayesian optimization**. After trying a few settings, it builds a fast 'mental map'—a **Random Forest** (a team of decision trees)—that predicts which untried settings look promising *and* which areas it hasn't explored yet. Using a simple formula (`mean - 1.96 × uncertainty`), it balances refining its best recipe so far with exploring unknown territory."
* **Key Distinction (3 icons):**
  1. **System knobs** (how the computer runs the code: CPU cores, thread pinning) — changes **speed**.
  2. **AI training knobs** (how the model learns: learning rate, network size, batch size) — changes **accuracy and speed**.
  3. **Search brain** (Random Forest, Extra Trees, Boosted Trees, or Random Guessing) — decides **what to try next**.

## Slide 3 — The Paper Foundation (`arXiv:2303.16245`)
* **Visual:** Paper title + Fig. 1 (5-step loop) & Table III from `arXiv:2303.16245`.
* **Plain-English Script:**
  > "The paper by Wu et al. used `ytopt` with Random Forest to tune huge scientific simulations (like **AMG**, a 3D physics equation solver) on two of the world's largest supercomputers—Theta and Summit—across up to 4,096 nodes, achieving up to 22.5% speedup on AMG and up to 91.6% on SW4lite.
  > My project has two phases: **Phase 1** reproduces a scaled single-node version of **AMG** on our 20-core cluster node `master`, and **Phase 2** expands `ytopt` to **machine learning** and races `ytopt`'s built-in search brains head-to-head."

## Slide 4 — Engineering Reality Check (What We Audited First!)
* **Visual:** 4 crisp checkmark/warning callout boxes.
* **Plain-English Script:**
  > "Before running a single benchmark on our CentOS 7 node (`glibc 2.17`, 20 Xeon cores across 2 sockets), I audited the real code and caught four crucial issues:
  > 1. The old ReadTheDocs page was from 2018; we used the modern `ytopt-libe` (libEnsemble) stack inside an isolated Miniforge3 Python 3.10 environment (`ConfigSpace==0.7.1`).
  > 2. Upstream AMG called `setenv()` *inside* `main()`, which OpenMP can ignore—and didn't verify the math residual on failures! We fixed both so every trial exports OpenMP settings *before* launch and verifies math error `< 1e-6`.
  > 3. Modern PyTorch wheels need `glibc >= 2.28`, so for Phase 2 we chose a CentOS 7-native CPU neural network (`scikit-learn` `MLPClassifier`).
  > 4. Inspecting `ytopt-team/scikit-optimize` revealed Gaussian Process (`GP`) explicitly throws a `RuntimeError` with `ConfigSpace`—so we designed a fair 4-way race among the four learners that natively work: `RF`, `ET`, `GBRT`, and `DUMMY` (random search)."

## Slide 5 — Phase 1: Scaled AMG 1.2 Reproduction on `master`
* **Visual:** **`phase1_amg_convergence.png`**
* **Plain-English Script:**
  > "For Phase 1, we compiled AMG 1.2 with Intel's `mpiicc` compiler (which actually executes `#pragma unroll(3)` and `#pragma unroll(6)`) and ran 40 `ytopt` trials (median of 3 runs each, 40/40 mathematically valid).
  > Look at the spikes early on: when `ytopt` tried `OMP_PROC_BIND=master`, runtime exploded to **6–9 seconds** (nearly 6× slower)—reproducing the exact slowdown the paper reported on Theta! By trial 14, Random Forest learned to stay away from bad bindings and locked into the fast region around **16 threads + `spread` + `#pragma unroll` (`1.503 s`)**."

## Slide 6 — Phase 1: Honest 5-Run Confirmation & Why Baselines Matter
* **Visual:** **`phase1_amg_overhead_and_confirm.png`**
* **Plain-English Script:**
  > "My professor emphasized: *'if your baseline is wrong, the whole thing goes wrong.'* So we ran a fair 5-round interleaved race comparing unmodified AMG at **20 threads** (full node), unmodified AMG at **10 threads** (1 CPU socket), and **`ytopt`'s winner (16 threads)**:
  > * Baseline 20t: `1.552 ± 0.057 s`
  > * Baseline 10t: `1.537 ± 0.030 s`
  > * `ytopt` Best (16t): **`1.525 ± 0.017 s`**
  >
  > On one single node, AMG is already memory-bandwidth-limited under Intel `-O3`, so the average speedup is modest (+1.7%)—just like single-node Theta in the paper (~1.5%), unlike 4,096-node Summit. Still, `ytopt` used **4 fewer CPU cores**, avoided 6× slowdowns, and made runtimes **3.3× more consistent**."

## Slide 7 — Phase 2: Expanding `ytopt` to Machine Learning (Fashion-MNIST)
* **Visual:** Sample Fashion-MNIST clothing icons + 3-pile split diagram (`50,000 Practice / 10,000 Quiz / 10,000 Sealed Final Exam`).
* **Plain-English Script:**
  > "In Phase 2, I applied the exact same `ytopt-libe` loop to train a neural network to recognize 10 types of clothing (T-shirts, sneakers, coats) from 70,000 images (**Fashion-MNIST**).
  > To prevent 'cheating' (data leakage), we locked 10,000 images in a sealed **test exam** that `ytopt` never sees. During tuning, `ytopt` only sees the 10,000-image **validation quiz**."

## Slide 8 — Phase 2A Discovery: More CPU Cores Isn't Always Faster! + Pareto Tradeoff
* **Visual:** **`phase2_pareto_and_threads.png`**
* **Plain-English Script:**
  > "Before racing search algorithms, we tested two real systems tradeoffs:
  > * **Left chart (CPU threads):** Surprisingly, **1 CPU core (`14.8 s`) beat 20 CPU cores (`15.9 s`)**! For small neural network batches, coordinating 20 cores costs more time than doing the math on 1 core—a classic HPC lesson.
  > * **Right chart (Data fraction & speed vs. accuracy):** Using `ytopt` across 30 trials boosted quiz accuracy from `89.35%` to **`90.09%`** (`52.9 s`), and revealed a red **Pareto frontier** of 'best deals': for example, you can reach **`89.86%` in just `23.9 s`** (less than half the time!), and using 75% of the training data gets 99.7% of the baseline accuracy 25% faster. We also caught that extreme learning rates (`~0.009`) caused 180-second floating-point slowdowns, so we cleanly refined our search box for Phase 2B."

## Slide 9 — Phase 2B: Racing the Four Search Brains (`RF` vs `ET` vs `GBRT` vs `DUMMY`)
* **Visual:** **`phase2_learner_convergence.png`**
* **Plain-English Script:**
  > "Now for our new scientific question: *Is Random Forest actually the best search brain inside `ytopt` for ML?*
  > We raced **Random Forest (`RF`)**, **Extra Trees (`ET`)**, **Gradient Boosted Trees (`GBRT`)**, and **Random Guessing (`DUMMY`)** under identical rules: 35 tries each, repeated across **3 independent random seeds** (**420 total models trained**).
  > Look at the convergence curves: **`RF` achieved the highest average quiz accuracy (`90.25% ± 0.06%`) and stayed above `90.20%` on all 3 seeds**, while `GBRT` was much noisier (`±0.26%`) and random guessing was surprisingly competitive (`90.12%`) but less consistent across seeds."

## Slide 10 — Opening the Sealed Final Exam (5-Seed Untouched Test Results)
* **Visual:** **`phase2_test_confirmation.png`**
* **Plain-English Script:**
  > "Finally, we opened the sealed 10,000-image test exam and trained each method's winning recipe **5 fresh times**:
  > * **Default Baseline:** `88.11% ± 0.22%` (`14.6 s`)
  > * **`RF` (Paper's method):** **`88.60% ± 0.20%`** *(+0.49%, beat baseline 5/5 times!)*
  > * **`GBRT`:** `88.60% ± 0.33%` *(tied mean, wider spread)*
  > * **`DUMMY` (Random Search):** `88.50% ± 0.16%` *(+0.39%)*
  > * **`ET` (Extra Trees):** `88.21% ± 0.14%` *(+0.10%, and **25.5% faster** at `10.9 s`!)*
  >
  > Notice all test scores are honestly ~1.5% below quiz scores—proving we had zero test-set cheating and real generalization!"

## Slide 11 — Takeaways, Limitations & Future Extensions
* **Plain-English Summary Bullets:**
  1. **Phase 1 (AMG):** Reproducing HPC results honestly requires strong, verified baselines—single-node Xeon AMG is bandwidth-bound, so `ytopt`'s main win was variance reduction (3.3×) and avoiding 6× affinity traps.
  2. **Phase 2 (ML):** `ytopt` transfers smoothly from supercomputer C code to ML training, boosting Fashion-MNIST test accuracy by **+0.49%** while exposing real accuracy-vs-time Pareto choices.
  3. **Surrogate comparison:** `RF` earned its default spot—highest mean accuracy and best reliability across seeds—while random search (`DUMMY`) proved a tough baseline in 5D spaces.
  4. **Honest scope & next steps:** Results are scoped to one 20-core CPU node and one MLP dataset; next steps include multi-node `qsub` AMG runs (testing MPI communication tuning), larger GPU neural networks, and multi-objective Pareto optimization directly inside `ytopt`.
* **Transparency note:** All code, pinned commits, raw CSVs, and exact AI prompts are archived in `README.md` and `AI_PROMPTS_LOG.md`.
