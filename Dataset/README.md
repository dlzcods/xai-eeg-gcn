# Dataset

The EEG data is a **public dataset** and is not stored in this repository (this folder is git-ignored except for this file).

- Title: *Raw and Preprocessed EEG of ILS-Screened Verbal-Visual and Active-Reflective Learners during the Short Hagen Matrices Test (HMT-S)*
- Authors: Wiga Maulana Baihaqi, Indriana Hidayah, Sri Kusrohmaniah, Adi Wijaya, Noor Akhmad Setiawan
- Publisher: Mendeley Data, Version 1
- DOI: https://doi.org/10.17632/vt65n2ydpm.1
- Page: https://data.mendeley.com/datasets/vt65n2ydpm/1
- License: CC BY 4.0. Please cite the dataset when you use it.

## What the data contains

- 28 undergraduate students labelled with the Index of Learning Styles on two dimensions: Verbal-Visual (7 + 7) and Active-Reflective (7 + 7).
- 8 EEG channels (Fp1, Fp2, F3, F4, C3, C4, O1, O2), 10-20 system, OpenBCI Cyton, 250 Hz.
- Task: six items of the short Hagen Matrices Test, about 3 minutes of EEG per participant.
- Tier 1: raw EEG (CSV) and answer logs (XLSX). Tier 2: preprocessed 1-second windows (CSV).

The dataset README on Mendeley describes every folder, file and column.

## Files on Mendeley

```text
1. Raw EEG and Stimulus Logs/      tier 1: raw EEG (CSV) and answer logs (XLSX)  <- used by the notebooks
2. Preprocessed-verbal-visual/     tier 2: 1-second windows, Verbal vs Visual
3. Preprocessed-active-reflective/ tier 2: 1-second windows, Active vs Reflective
README.md                          describes every folder, file and column
```

The full download is about 204 MB.

## Where to put it for the notebooks

The notebooks start from the **raw EEG and answer logs** (`1. Raw EEG and Stimulus Logs`) and do their own preprocessing. The two preprocessed folders are not needed.

- **Kaggle:** add the dataset as an input. The notebook finds the folder `1. Active` under `/kaggle/input` by itself.
- **Local:** download "Download All", unzip it, and put the folders inside `Dataset/`, for example:

```text
Dataset/
└── 1. Raw EEG and Stimulus Logs/
    ├── 1. Active/
    ├── 2. Reflective/
    ├── 3. Verbal/
    └── 4. Visual/
```

The notebook searches `Dataset/` for a folder named `1. Active`. That name, together with `2. Reflective`, `3. Verbal` and `4. Visual` next to it, is how the notebook reads each participant's label. If the class folders sit at a different depth, that is fine; if they are named differently, rename them to these four names.
