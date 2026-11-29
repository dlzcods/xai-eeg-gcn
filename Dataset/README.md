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

## Where to put it for the notebooks

The notebooks in this repository start from the **raw EEG and answer logs** (tier 1) and do their own preprocessing.

- **Kaggle:** add the folder that contains `1. Active`, `2. Reflective`, `3. Verbal` and `4. Visual` as a dataset input. The notebook finds `1. Active` under `/kaggle/input` by itself.
- **Local:** place that folder at

```text
Dataset/2. HMT-S/1. Raw EEG and Stimulus Logs/
├── 1. Active/
├── 2. Reflective/
├── 3. Verbal/
└── 4. Visual/
```

The four class folder names are how the notebook reads each participant's label. If the downloaded layout differs, rename or move the folders so these four names match.
