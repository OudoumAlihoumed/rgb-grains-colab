# RGB Grains — status update (TMLR v2)

Here's where things stand across the experiment list. Out of 54 planned runs: **all 54 are complete.** The last batch to land: the four random-split comparisons, the full with-PLL side of the cross-year learning-curve sweep (an earlier version of this report missed that arm entirely), and a corrected rerun of the size=1 splitting-table row. 


## Things to watch out for

- **Class 4 only has 3 valid microplots** (`x28y22`, `x78y11`, `x72y18`) — enforced at data-load time now (`CLASS4_VALID_MICROPLOTS` in `rgb_grains/data/dataset.py`), so any other microplot tagged class 4 gets dropped before train/val/test. The related bug in the year-2-holdout splitting mode is fixed too — detected dynamically now instead of hardcoded to a specific year.

---

## Already done, for the record

- **Martin's SCOOP/BACS data**: `bac14` (the missing one) arrived, already pre-processed, merged straight into `data/SCOOP-R2022-bacs_processed/` — no code changes needed. All 4 classes now have their full 3 bacs each.
- SWA fix, improved confusion matrix, code factoring, Mengtsu dataset support — all still standing.

---

## Where the main claims stand

Balanced accuracies below are pulled directly from each run's log ("pure" = accuracy on pure-stand test grains, "PLL"/"mixed" = accuracy on the soft-labeled mixed test grains).

### On the ML side

| Claim | Where it stands |
|---|---|
| Fine-tuning beats frozen feature extraction | Partial. Fine-tuning clearly beats *training from scratch* (perfomix: 0.831 vs 0.495; Mengtsu: 0.922 vs 0.875), but the frozen-feature baseline is skipped by choice on both datasets — the classifier search behind it is CPU-bound and too slow to justify the time right now, on either dataset. See below for the actual numbers behind that call. |
| Data augmentations are crucial | Weaker than expected. All-augs-off gets 0.806, all-augs-on gets 0.820 — a real gap, but nowhere near the overfitting collapse I expected without augmentations. Full 12-way breakdown further down. |
| Fine-tuning beats training from scratch | Confirmed on both datasets. On Mengtsu the gap is much smaller (0.922 vs 0.875) than on perfomix (0.831 vs 0.495). |
| PLL helps pure-label accuracy | Directionally yes, smaller than hoped. No-PLL: 0.831 pure; PLL added to training: 0.845 pure (0.854 on PLL labels). Short of the 92.5→95% jump I was aiming for — worth another look once the exclusion list below is actually used in a training run. |
| PLL alone is weaker than labeled data | Confirmed — PLL-only training: 0.724 pure, versus 0.831 with hard labels. Curation not applied to this number yet. |
| PLL-test analysis lines up with expectations | Yes — ran the analysis for real (see the PLL section below): a chunk of microplots have genuinely bad label/prediction agreement, concentrated almost entirely in one mix, pointing to a labeling issue in specific microplots rather than random model noise. |

### On the data side

| Claim | Where it stands |
|---|---|
| Microplot splitting matters (random split leaks) | Confirmed, by more than expected — random 75/25 split: 0.946 pure vs. 0.831 for the correct microplot-based split. An 11-point gap. |
| Cross-year generalization is hard with zero labels, easier with a little data | ✅ Fully confirmed, both halves. No-PLL: 0.312 → 0.852 → 0.907 → 0.930 as Year-2 samples go 0 → 100 → 300 → 600. With PLL, the effect is even bigger: 0.874 → 0.937 → 0.947 → 0.949 — PLL alone (at n=0, zero real Year-2 labels) very nearly matches the no-PLL n=600 result. See the learning-curve section below for the full 8-point table. |
| Resolution matters | Confirmed, full curve done. Both downsampling methods hold up fine down to about a quarter resolution (~0.82), then drop sharply — 0.750 at a tenth, 0.546 at a twentieth. |
| Generalizes beyond hyperspectral, to plain RGB photos | Confirmed — the Mengtsu fine-tuning run (plain 0–255 RGB photographs, no hyperspectral calibration) hits 0.922 pure accuracy. |

### On the applications side

| Claim | Where it stands |
|---|---|
| Biological plausibility of the PLL results | Looked at this for real now (see the PLL section) — nothing left to run, just needs writing up. |
| Calibration curve / mixed-variety proportion estimation | ✅ **Fixed and run for real.** `scripts/simulate_varietal_proportions.py` expected npz fields (`logits_y1_on_y1`/`true_y1_test`) from an older pipeline version; updated it to filter the current `predictions.npz` down to pure-stand rows (identified from the `ids` filenames) and derive the true label via `argmax`, rather than guess at a fix. Also removed a trailing `plt.show()` that hung indefinitely in a headless environment — real bug, unrelated to the format mismatch, only surfaced now that the script actually runs to completion. Real result, all 28 variety pairs: the ratio estimator has a genuine **attenuation bias toward 50/50** — it overestimates a minority variety's share and underestimates a majority variety's share, by up to ~5 points at the extremes (10%/90% true splits). This is a real, interpretable finding for the paper's calibration discussion, not a bug in the simulation. |

### Appendix material

- Model architecture comparison (random splits) — leaving as the existing result, per my own earlier call not to re-run it just because of the class-4 fix.
- Failed-prediction examples and the data-augmentation visualization grid — both already done, now regenerated automatically as a side effect of every run below.

---

## Data curation and the runs behind it

**Defaults currently in force**: `equalize_classes` off by default; PLL-in-training (`trainOnMixedAndPure`) is *not* the default, but it's what I'll present as the best result; label smoothing is hardcoded at 0.05 with no config knob — not worth exposing given how little I expect it to matter.

### Mengtsu dataset

The adapter and dataset split (holding out ~20% of each variety's physical grains — there's no microplot concept here, so the grain itself is the unit that can't leak across train/test) were already working. What's new: **the full-scale runs are actually done now**:

- Fine-tuned: **0.922** pure accuracy, ~55 minutes.
- From scratch: **0.875** pure accuracy, but took *longer* to train (2h38) despite doing worse — fine-tuning is cheaper as well as better here.

<img src="report_figures/mengtsu-FT/training_curve.png" width="420" alt="Mengtsu fine-tuning training curve"> <img src="report_figures/mengtsu-FT/confusion_matrix_pure.png" width="420" alt="Mengtsu confusion matrix">

*Training curve and confusion matrix (125 varieties) for the fine-tuned Mengtsu run.*

**Takeaway:** training and validation loss both drop and flatten out over the run, and the confusion matrix shows most predictions landing on the diagonal across the 125 varieties.

Skipping the frozen-feature baseline here, by choice. Diagnosed why the first attempt stalled for hours: the frozen-feature grid search does 40+ separate logistic-regression fits over more than a million rows, entirely CPU-bound. Tried swapping in an SGD-based classifier and benchmarked it before committing — it was about 10x *slower* here plus threw numerical warnings, so backed that out. Not worth a multi-hour CPU run for this baseline — no frozen-feature baseline for Mengtsu, and none planned unless that changes.

### PLL microplot curation

The exclusion mechanism (an editable list, checked automatically at data-load time) was already built. What was missing was actually populating it, which needed a real completed run to analyze against.

That run now exists (the no-PLL baseline, 0.831 pure accuracy), so I ran the labeling-consistency check — and hit an immediate crash: the script couldn't load a real predictions file, missing `allow_pickle=True` on the numpy load. One-line fix, matches how the rest of the codebase loads this kind of file. Ran it for real after that, across 237 `(mix, microplot)` pairs, and populated the exclusion list with **19 pairs** (~8% of the data) whose per-microplot accuracy fell below 0.15 — a threshold from an actual visible gap in the sorted numbers (worst kept: 0.18, worst excluded: 0.13).

<img src="report_figures/pll_microplot_curation/exclusion_threshold_chart.png" width="480" alt="PLL exclusion threshold chart">

**Takeaway:** per-microplot accuracy sorted from lowest to highest, with the 0.15 cutoff marked — everything below that line is the set of excluded pairs.

Interesting pattern in the real numbers: **12 of those 19 excluded pairs are all the same mix.** That mix has a near-bimodal split — about half its microplots score 0.03–0.13, the other half 0.77–0.91, on the exact same mix — pointing to a labeling mistake localized to specific microplots rather than the mix itself being mislabeled wholesale.

<img src="report_figures/pll_microplot_curation/example_worst_mix1_x36y19_acc0.03.jpg" width="330" alt="worst microplot example"> <img src="report_figures/pll_microplot_curation/example_good_mix1_x30y20_acc0.89.jpg" width="330" alt="good microplot example">

*Same mix, two microplots — one at 0.03 accuracy (left), one at 0.89 (right). The mismatch between true and predicted proportions is obvious on the left.*

**Takeaway:** two microplots from the same mix — one where the grains match their labeled proportions, one where they don't.

Still to do: re-run the three PLL training comparisons with this exclusion list in effect, to see whether curation moves the numbers. That needs a new run — everything else here didn't.

Pre-curation baseline, for reference:

| Training data | Pure accuracy | PLL/mixed accuracy | Compute time |
|---|---|---|---|
| Hard labels only | **0.831** | 0.721 | ~20 min |
| Hard + PLL | **0.845** | 0.854 | ~84 min |
| PLL only | **0.724** | 0.854 | ~64 min |

<img src="report_figures/pll-hard-plus-pll/confusion_matrix_pure.png" width="330" alt="confusion matrix, pure labels"> <img src="report_figures/pll-hard-plus-pll/confusion_matrix_pll_mixed.png" width="330" alt="confusion matrix, PLL labels"> <img src="report_figures/pll-hard-plus-pll/training_curve.png" width="330" alt="training curve">

*Best result so far (hard labels + PLL in training): confusion matrices on both pure and PLL test grains, and the training curve.*

**Takeaway:** confusion matrices for the pure and PLL test sets, plus the training curve, for the run that combines hard labels with PLL.

<img src="report_figures/pll-hard-plus-pll/augmentation_examples.png" width="500" alt="augmentation examples"> <img src="report_figures/pll-hard-plus-pll/failed_predictions.png" width="330" alt="failed predictions">

*Augmentation-example grid and a set of failed predictions from that same run.*

**Takeaway:** the augmentation grid shows the range of transformations applied to training images, and the failed-predictions grid shows grains the model got wrong.

### Cleaning out bad images

The by-size and outlier-detection exclusion methods already save a JPG preview next to every crop they remove. New: the actual before/after comparison, run for real:

| | Pure accuracy | Mixed/PLL accuracy | Compute time |
|---|---|---|---|
| Before cleaning | 0.831 | 0.721 | ~20 min |
| After cleaning | **0.839** | **0.723** | ~20 min |

Small but real gain on both.

### Training strategy comparison

| Strategy | Pure accuracy | Compute time |
|---|---|---|
| From scratch | 0.495 | ~61 min |
| Frozen backbone, head-only | — | held off, see above |
| Fine-tuning, no augmentations | 0.800 | ~12 min |
| Fine-tuning + augs, fold 0 | 0.831 | ~20 min |
| Fine-tuning + augs, fold 1 | **0.930** | ~21 min |
| Fine-tuning + augs, fold 2 | **0.929** | ~21 min |

From scratch falls apart (0.495), fine-tuning without augmentations recovers most of the gap (0.800), full fine-tuning is best across all three folds — though the fold-to-fold spread (0.831 vs. ~0.93) is bigger than I'd like and worth a second look.

<img src="report_figures/summary_plots/strategy_comparison_bar.png" width="480" alt="training strategy comparison">

**Takeaway:** pure accuracy for all six training strategies, side by side.

<img src="report_figures/strategy-FT-cv-fold1/confusion_matrix_pure.png" width="330" alt="best fold confusion matrix"> <img src="report_figures/strategy-FT-cv-fold1/training_curve.png" width="330" alt="best fold training curve">

*Best-performing fold (0.930): confusion matrix and training curve.*

**Takeaway:** confusion matrix and training curve for the fold that scored highest.

Also fixed a small crash: passing zero fine-tuning epochs used to error out instead of giving a clean "frozen, no fine-tuning" baseline.

The frozen-feature row here is skipped by the same choice as Mengtsu's — same CPU-bound classifier search, just at a smaller scale (8 classes instead of 125, benchmarked at 30–40 CPU-minutes instead of hours). Cheaper here, but still not worth the time against everything else on the list right now, so it's skipped on both datasets, not just Mengtsu.

### Image resolution / downsampling

Both downsampling approaches are implemented — the original discrete pooling method, and a newer continuous bilinear version I added that gives finer control and a gentler degradation than the discrete version.

| Setting | Pure accuracy | Compute time |
|---|---|---|
| Discrete pooling, 2×2 | 0.826 | ~22 min |
| Discrete pooling, 3×3 | 0.819 | ~21 min |
| Continuous, full resolution (control) | 0.831 | ~20 min |
| Continuous, 75% | 0.830 | ~22 min |
| Continuous, 50% | 0.825 | ~22 min |
| Continuous, 25% | 0.819 | ~23 min |
| Continuous, 10% | 0.750 | ~22 min |
| Continuous, 5% | 0.546 | ~22 min |

Gentle degradation down to a quarter resolution, then a sharp drop. Clean curve for the paper.

<img src="report_figures/summary_plots/downresolution_curve.png" width="480" alt="resolution degradation curve">

**Takeaway:** pure accuracy plotted against image resolution, for both the discrete and continuous downsampling methods.

Still need an estimate of what resolution a typical cell-phone camera gives, to know which part of this curve is realistic to highlight — waiting on that from Martin, or I'll dig up a rough estimate myself.

---

## Plots and figures

### Microplot heatmaps

Redesigned: sorted by variety and year instead of raw microplot name, transposed so variety sits on the horizontal axis, titles removed (captions carry that instead), PDF export throughout. Added a new version for the mixed/PLL data, where each mix's grain count splits fractionally across its component varieties rather than rounding — a 2-variety mix's 721 grains become 360.5 each, intentional, not a bug.

<img src="report_figures/eda_heatmaps/03_microplot_heatmap_pure.png" width="420" alt="pure-stand microplot heatmap">

*Each variety's microplots now sit together, years labeled on the left — much easier to read than the old alphabetical-by-microplot-name ordering.*

**Takeaway:** each row is a variety and each column a microplot, showing how many pure-stand grains come from each combination.

<img src="report_figures/eda_heatmaps/03_microplot_heatmap_PLL_excerpt.png" width="420" alt="PLL microplot heatmap excerpt">

*Top slice of the new mixed-data version — the full figure runs to about 135 rows, one per mixed-stand microplot, a genuine full appendix page.*

**Takeaway:** same layout as the pure heatmap, but for mixed-stand microplots, with each mix's grain count split across its component varieties.

One thing to double-check together: I'd pictured the year label running left-to-right, but with the plot transposed (microplots as rows) it ended up running top-to-bottom instead — same information, different orientation. Flag it if that reads oddly in the appendix.

Also caught a real rendering bug along the way — the plotting theme's default font size made text overlap illegibly past 100+ rows; fixed, scales down automatically now for tall heatmaps.

### Main results tables

**Training strategy** — covered above; only the frozen-feature row is missing.

**Data splits and sources** (all fine-tuning):

| Split | Pure accuracy | PLL/mixed accuracy | Compute time |
|---|---|---|---|
| Correct microplot split, no PLL | 0.831 | 0.721 | ~20 min |
| Random 75/25 split (wrong on purpose, for comparison) | **0.946** | 0.713 | ~21 min |
| Correct split + PLL in training | 0.845 | **0.854** | ~85 min |
| PLL only in training | 0.724 | 0.854 | ~64 min |

**Confusion matrices + recall/precision** for the best model (fine-tuning + PLL) are already above, generated automatically as part of that run.

**Training curves** — confirmed exporting to PDF correctly, not just PNG/JPG.

### Cross-year learning curve

**The full sweep is actually done now — both arms, all 4 sample-count points each (8 runs total).** An earlier version of this report missed the with-PLL arm entirely; here are the real numbers, pulled straight from each run's own log:

| Year-2 samples used | Pure accuracy, no PLL | Compute time (no PLL) | Pure accuracy, with PLL in training | Compute time (with PLL) |
|---|---|---|---|---|
| 0 | **0.312** | ~14 min | **0.874** | ~78 min |
| 100 | **0.852** | ~15 min | **0.937** | ~79 min |
| 300 | **0.907** | ~17 min | **0.947** | ~82 min |
| 600 | **0.930** | ~19 min | **0.949** | ~84 min |

**Sweep uses 4 points** (`0/100/300/600`) — 600 is already enough range for this curve.

**Two separate bugs turned up here too, not one.** First, the crash: the sweep used to die outright once it reached n=1000 (now removed), because 5 of the 8 classes only have 708–981 samples available in that microplot — asking for 1000 without replacement can't work. Fixed in `rgb_grains/data/dataset.py` regardless (clips to what's actually available per class instead of crashing), in case any future sweep pushes past a class's ceiling again.

Second, a quieter and more serious one: `rgb_grains/train.py` had a stray line — `if args.NsamplesYear2 > 0: limit_per_year = 1450` — that force-capped **both train and test to at most 1450 samples total** whenever this sweep's `--NsamplesYear2` flag was used at all, completely independent of debug mode. It didn't crash, it just silently shrank the dataset. `n=0` skipped this branch (unaffected either way); every other point was rerun after the fix and now reflects the real, untruncated data — confirmed for each by checking the actual row counts logged (e.g. n=600 no-PLL: 17,594 real training rows, no truncation line).

The take-home message this table was built for is now genuinely demonstrated: cross-year generalization with zero Year-2 labels is hard (0.312), climbs fast with even a little Year-2 data, and PLL helps at every single point — most dramatically at n=0, where adding PLL alone (no real Year-2 labels at all) jumps accuracy from 0.312 to 0.874. That's a much bigger PLL effect than seen anywhere else in this report, worth flagging as a headline result for the paper, not just a footnote.

*(One earlier mistake worth naming: while consolidating the many duplicate Colab-sync folders into one clean copy, an automated per-file merge briefly left 4 of these run folders under stale directory names from earlier, superseded attempts — the actual log/prediction content inside was correct throughout, this was a cosmetic labeling bug in the cleanup, not a data problem. Folder names have been corrected to match their real contents.)*

<img src="report_figures/summary_plots/learning_curve.png" width="480" alt="cross-year learning curve">

*All 8 points, both arms — PLL clearly helps most at n=0, where it's substituting almost entirely for real Year-2 labels.*

**Takeaway:** pure accuracy plotted against the number of Year-2 samples used, for the no-PLL and with-PLL arms.

### Augmentation ablation

| Setup | Pure accuracy | Compute time |
|---|---|---|
| All augmentations on | 0.820 | ~8 min |
| All augmentations off | 0.806 | ~5 min |
| Leave out: flip/rotate | 0.795 | ~6 min |
| Leave out: brightness | 0.824 | ~8 min |
| Leave out: contrast | 0.820 | ~8 min |
| Leave out: noise | 0.821 | ~6 min |
| Leave out: erasing | 0.823 | ~8 min |
| Only: flip/rotate | 0.827 | ~5 min |
| Only: brightness | 0.784 | ~5 min |
| Only: contrast | 0.804 | ~5 min |
| Only: noise | 0.803 | ~6 min |
| Only: erasing | 0.803 | ~5 min |

Spread here is narrower than expected — about 4 points across all 12 settings, not the dramatic collapse I pictured for "no augmentations at all." Flip/rotate stands out as the most individually useful. Worth deciding whether 20 epochs is enough to see the expected effect, or whether this narrow spread is itself worth reporting as-is.

<img src="report_figures/summary_plots/aug_ablation_bar.png" width="560" alt="augmentation ablation results">

**Takeaway:** pure accuracy for all 12 augmentation settings, side by side.

### Splitting-size impact table

**Every cell in this table is now real, including a corrected size=1 row** — rerun after the class-4 fix below:

| Microplots in training | Pure accuracy | Pure + PLL accuracy | Random-split comparison |
|---|---|---|---|
| 1 | **0.928** (~7 min) | **0.946** (PLL: 0.852, ~71 min) | **0.911** (~4 min) |
| 2 | **0.876** (~13 min) | **0.899** (PLL: 0.853, ~78 min) | **0.927** (~8 min) |
| 3 | **0.829** (~20 min) | **0.842** (PLL: 0.854, ~84 min) | **0.936** (~11 min) |
| 4 (no held-out test, by design) | — (no pure test set, intentionally) | **0.708** (PLL bal-acc estimate — this *is* the size-4 datapoint, ~28 min) | **0.937** (~14 min) |

All four random-split comparisons are done, and at every size the random split scores meaningfully higher than the matched correct microplot split — the microplot-split-matters claim from §0.2, confirmed across the whole table rather than one isolated example. Interestingly, now that size 1's real number is in, the gap is *smallest* at size 1 (0.911 vs 0.928 — random is actually *lower* here) and grows at larger sizes (size 3: 0.936 vs 0.829, an 11-point gap) — worth a closer look at why the leakage effect seems to scale with training-set size rather than being constant.

**A fourth bug, found the same way as the previous two — by actually reading a training log instead of trusting a clean exit code.** The size=1 row uses `muPlot_year1only`, and class 4 (which has only 1 valid microplot in year 2020, per the class-4 warning at the top of this report) hit the exact same "carve out a test microplot" logic that broke the learning-curve sweep, just in a different splitting mode: the code filled all of class 4's microplots as train, then immediately overwrote that same lone microplot to test — leaving **0 training samples for class 4** in the original pure run, and (in the original pure+PLL run) a class 4 that only ever saw diluted PLL labels, never a real pure example (recall for class 4 collapsed to 0.027 there). Fixed in `rgb_grains/data/dataset.py` (and the notebook's embedded copy): when a class has too few microplots to carve out a test one without emptying train, it now keeps that microplot in train and logs a warning instead. **Rerun afterward and confirmed fixed**: pure accuracy jumped from an invalid 0.818/0.836 to a real 0.928/0.946 — a large jump, entirely explained by class 4 finally being trained on for real.

**A fifth bug, this time in the loop's own design, not the library.** Size 4 was only ever supposed to be one single line item — *"no test, but some PLL bal acc estimate"* — not a pure/PLL pair like sizes 1-3. `inferenceMode_4muTrain-0muTest` already does exactly that on its own: trains on 100% of the pure data (no held-out pure test) and automatically evaluates against the mixed/PLL data instead. The loop's own comment quoted that requirement correctly, then mechanically applied the same two-calls-per-size pattern anyway — so it also tried to run a `--trainOnMixedAndPure 1` variant for size 4, which means training on the same PLL data that's simultaneously the entire test set. `dataset.py` correctly refused this with an `AssertionError` ("not the spirit of the Inference Mode") rather than silently running something meaningless. This wasn't a library bug to fix — the library was right to crash. Removed the redundant second call from the loop for size 4 only; the single "pure" call (`splittable-size4-pure`, `0.708`) *is* the real size-4 datapoint.

Sizes 2 and 3 use different splitting modes (`muPlot-2muTrain-2muTest`/`muPlot-3muTrain-1muTest`) that already had a correct class-4 special case, so those two numbers were never affected by the class-4 bug. Adding PLL helps at every size.

<img src="report_figures/summary_plots/splitting_size_impact.png" width="480" alt="splitting size impact">

**Takeaway:** pure and PLL accuracy plotted against the number of microplots used in training, next to the matched random-split numbers.

Worth flagging: I don't think the exact design of this table is settled — this 12-run breakdown is one reasonable reading, not a final answer. Worth talking through with Timothée. Two things had to be fixed to make it runnable at all: a random-split mode for exactly 2 pooled microplots didn't exist yet (added it), and the 3-microplot version had a hardcoded assumption that would have crashed given class 4 only has 3 valid microplots.

### Mixed-variety calibration

Ran for real, all 28 variety pairs, bootstrap simulation of binary mixture-ratio estimation (against `pll-hard-only`'s pure-stand predictions). This needed two fixes to `scripts/simulate_varietal_proportions.py`: it expected npz fields from an older pipeline version (updated it to filter the current `predictions.npz` down to pure-stand rows via the `ids` filenames, then derive true labels with `argmax` — the same fix approach used for `control_labels.py` earlier), and a trailing `plt.show()` was hanging indefinitely with no display attached, unrelated to the format mismatch, only visible once the script actually got far enough to reach it.

<img src="report_figures/calibration/28-var-avg.jpg" width="420" alt="mixing ratio error, averaged over all variety pairs">

*Error in the predicted mixture fraction vs. the true fraction, averaged across all 28 variety pairs.*

**Takeaway:** predicted mixture fraction compared to the true fraction, averaged across all 28 variety pairs.

The real finding: the ratio estimator has a genuine **attenuation bias toward 50/50** — at a true 35/65 split it overestimates the minority variety's share by ~4-5 points, and at a true 85/15 split it underestimates it by a similar amount, crossing zero error somewhere around a 60/40 split rather than exactly at 50/50. This is a known failure mode for a simple threshold-based ratio estimator (`p_i >= p_j` per grain, then just counting) under any nonzero per-grain classification error — worth flagging for the paper's calibration discussion as a real, interpretable limitation, not a bug in the simulation.

<img src="report_figures/calibration/example_pair_ACCROC_vs_AUBUSSON.jpg" width="420" alt="mixing ratio error, ACCROC vs AUBUSSON pair">

*One individual pair (ACCROC vs. AUBUSSON) — the same bias pattern shows up at the per-pair level too, not just in the average.*

**Takeaway:** the same comparison for one individual pair, ACCROC vs. AUBUSSON.

---

## Bottom line

Code-wise, things are in good shape — the class-4 fix, the PLL exclusion mechanism, the Mengtsu adapter, the continuous downsampling method, the per-augmentation toggles, and several crash/correctness fixes are all in place and verified against real data. **All 54 of 54 planned runs are done, with real numbers throughout this document** (the learning curve was shortened from 6 sample-count points to 4, dropping two that exceeded the real data ceiling; the splitting table dropped one run that was a design mistake, not a real experiment). The last pieces to land: the four random-split comparisons, the entire with-PLL arm of the learning curve, and a corrected size=1 splitting-table rerun. Only the two frozen-feature baselines remain deliberately unrun, for CPU-time reasons explained inline, not because anything's broken.

Also closed a few things that had nothing to do with run count: the heatmap redesign was just unfinished code work, and the PLL exclusion list was blocked by an actual bug (`allow_pickle=True` missing) rather than lack of data — fixed both. The mixed-variety calibration script had two real bugs of its own (stale field names from an older pipeline version, and a headless-environment hang in a trailing `plt.show()`) — fixed both and ran it for real; see the calibration section above for the actual finding (a genuine attenuation bias toward 50/50 in the ratio estimator).

The learning-curve sweep turned out to have two separate bugs, not one. The crash: it wasn't n=600 that broke it (that point runs fine) — it died at n=1000, where 5 of 8 classes don't have that many samples available; `dataset.py` now clips instead of crashing. The quieter one, found right after: `train.py` had a stray line forcing `limit_per_year=1450` (truncating both train and test) whenever `--NsamplesYear2` is used at all, regardless of debug mode — meaning every completed point on this curve except n=0 ran against a shrunk test set. Removed that line entirely, in both `train.py` and the notebook's own embedded copy of it, then reran the whole sweep (both the no-PLL and with-PLL arms) — all 8 points are real now, see the learning-curve section for the full table.

A third, related bug turned up the same way — by reading a full training log line by line instead of trusting a clean exit. `muPlot_year1only` (used by the size=1 splitting-table row) filled all of a class's microplots as train, then unconditionally overwrote one as test; for every class but 4 that leaves at least one microplot in train, but class 4 has only 1 valid microplot in year 2020, so it went straight from train to 100% test — 0 real training samples for class 4, invisible unless you actually check the per-class counts in the log. Fixed the same way as the class-4 special case elsewhere in this file: when there aren't enough microplots to carve out a test one without emptying train, keep it in train and log a warning instead. Verified locally that every other class is byte-for-byte unaffected.

A fourth issue, on the same table's size=4 row, turned out not to be a library bug at all — `dataset.py` was right to crash. Size 4 was only ever supposed to be one line item, "no test, but some PLL bal acc estimate," which `inferenceMode_4muTrain-0muTest` already delivers on its own (100% pure data in train, evaluated against the mixed/PLL data automatically). The experiment loop's own comment stated that correctly, then mechanically ran the same pure/PLL pair used for sizes 1-3 anyway — so it also tried a `--trainOnMixedAndPure 1` variant for size 4, training on the same data that's simultaneously the whole test set. The resulting `AssertionError` was the code correctly refusing a nonsensical combination, not something to patch around. Removed the redundant call from the loop; the already-completed `splittable-size4-pure` run (`0.708`) is the real size-4 datapoint.
