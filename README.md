# Motion Segmentation

Benchmarking seven published IMU motion-segmentation algorithms against each other, then testing whether a learned model (an MLP and a small TensorFlow network) could match them. Done during the Korea Science Service International Research Program, under Professor Jong Gwan Lim at Mokwon University.

## Abstract

An IMU (inertial measurement unit) produces a continuous stream of acceleration/rotation readings, and "segmentation" means automatically finding where one motion ends and the next begins. This project implements and grid-searches seven classical segmentation algorithms from the literature (Baron, Benbasat, Choi, EPS, Guenterberg, Kim, Bang), scores each on accuracy, boundary error, and time delay, and compares all seven head to head. It then builds lagged-difference feature vectors from the same signal and tests whether a scikit-learn `MLPClassifier` and a small TensorFlow model can match the classical methods on the same task. The original ambition was to combine the seven into a new, better method — that didn't work out in the time available, so what's published here is the benchmark itself, not a novel algorithm.

## Repository Structure

```
motion-segmentation/
├── README.md
├── LICENSE
├── environment.yml
├── motion-segmentation.ipynb
└── motionSegLib.py
```

No `data/` directory — see [Data](#data) below.

## Data

The IMU dataset used in this notebook belongs to the Korea Science Service research program and Professor Lim's lab, not to me personally, so it isn't included or redistributed in this repo. The notebook expects a zip file unpacked into a local `dataset/` directory shaped like:

```
dataset/
├── data/    # one .txt file per trial: raw IMU signal
└── target/  # one .txt file per trial: ground-truth motion-segment boundaries (binary mask)
```

`np.loadtxt` is used to read each file directly, so any IMU dataset matching that shape (signal files in `data/`, binary boundary masks in `target/`, same filename pairing between the two folders) should work without changing the loading code.

## Installation & Usage

```bash
git clone https://github.com/andrewheejay/motion-segmentation.git
cd motion-segmentation
conda env create -f environment.yml
conda activate motion-segmentation
jupyter notebook motion-segmentation.ipynb
```

The notebook was originally run in Google Colab, so the data-loading cell still uses Colab's `files.upload()` widget and `/content/...` paths — that's left as-is rather than rewritten, since this is published as a record of the original work (see below). Running it outside Colab means adapting that one cell to load from a local `dataset/` directory instead.

**This notebook cannot be run end-to-end as-is** — see Known Issues.

## Known Issues / Limitations

This is published as a record of the original research, including its rough edges, not as a polished or re-validated release. Specifically:

- **`motionSegLib.py` is only partially recovered.** It defines `Baron`, `Bang`, `Benbasat`, `Choi`, and the shared helpers (`preprocess`, `calcACC`, `calcUMB`, `timeDcomp`, etc.), but **`EPS`, `Guenterberg`, and `Kim` are missing** — the notebook calls `motion.eps(...)`, `motion.Guenterberg(...)`, and `motion.Kim(...)`, but no surviving copy of their implementations was located. Those three sections of the notebook will raise `AttributeError` if run.
- **Dataset not included** (see [Data](#data)) — none of the notebook is runnable without first supplying a compatible dataset.
- **MLP/TensorFlow evaluation is in-sample only.** Both the `MLPClassifier` and the TensorFlow model are trained and evaluated on the same data (`clf.fit(trainD, trainT)` followed by `clf.predict(trainD)`; Keras `validation_data=(trainD, trainT)` also reuses the training set). There is no held-out test split anywhere in the notebook, so the reported accuracy figures for both learned models should be read as a fit-quality check, not a generalization result.
- **Stale cached output in the EPS comparison step.** The cell that loads `eps.csv` and computes its top-3 weighted score selects `df_top_3[['ACC', 'UMB', 'ACC', 'timedelay']]` — `'UMB'` isn't a real column (the CSV only has `ACC`/`UMBR`/`UMBL`/`timedelay`), and `'ACC'` is selected twice while `'UMBL'` is omitted entirely. On a fresh run this would raise a `KeyError`; the notebook's saved output for that cell is therefore stale, from an earlier version of the code, not a faithful record of what the current cell produces.
- **An unassigned variable in one feature-vector path.** In the MLP feature-engineering cells, `temp4` is referenced before it's assigned along the "TSV4.8" branch — this would raise `NameError` on a clean kernel run.
- **Implicit cross-cell state in the TensorFlow section.** The TensorFlow training loop appends to `accList`/`umbRlist`/`umbLlist` without initializing them in that cell; it only works because those lists happen to still exist in memory from the earlier MLP section's run. Running the TensorFlow cells in a fresh kernel without first running the MLP cells will raise `NameError`.
- **Classical vs. learned-model scores aren't on identical footing.** The seven classical algorithms are ranked with a 4-term weighted score (`umbR 0.3, umbL 0.3, acc 0.2, td 0.2`, including time delay). The MLP/TensorFlow comparison uses a different 3-term formula (`umbR 0.4, umbL 0.3, acc 0.3`, no time-delay term), and three of those cells multiply `df['umbL']` by `weights['umbR']` (and vice versa) — likely a variable-naming swap. The two sets of scores shouldn't be compared as if they were computed identically.

None of the above has been fixed in the notebook itself — they're documented here rather than corrected, so the published notebook matches what was actually run during the program.

## License

MIT — see [LICENSE](LICENSE).

## Acknowledgements

Professor Jong Gwan Lim, Mokwon University — Korea Science Service International Research Program.
