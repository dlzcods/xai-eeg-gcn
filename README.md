# xai-eeg-gcn

Explainable AI for a Phase Locking Value (PLV) based Graph Convolutional Network that classifies **learning preference** from **EEG** signals.

This repository holds the code and the exported results of an undergraduate thesis (skripsi):

> **Penerapan Explainable Artificial Intelligence pada Graph Convolutional Network Berbasis Phase Locking Value untuk Klasifikasi Preferensi Belajar Berdasarkan Sinyal EEG**
> (*Application of Explainable Artificial Intelligence to a Phase Locking Value-Based Graph Convolutional Network for Learning Preference Classification from EEG Signals*)
>
> Muhammad Abdiel Al Hafiz, Informatics, Faculty of Computer Science, Universitas Amikom Purwokerto, 2026.

> **Language note.** This README is in English. The notebooks, code comments and the exported run files are written in Indonesian, because they follow the thesis text.

## Contents

- [What this project does](#what-this-project-does)
- [Pipeline at a glance](#pipeline-at-a-glance)
- [Two validation schemes](#two-validation-schemes)
- [Repository structure](#repository-structure)
- [Data](#data)
- [Getting started](#getting-started)
- [Reproducing the thesis figures](#reproducing-the-thesis-figures)
- [What is in `results/`](#what-is-in-results)
- [Notes and limitations](#notes-and-limitations)
- [Citation](#citation)

## What this project does

Learning preference is usually measured with a questionnaire (the Index of Learning Styles, ILS). This project asks a different question: can EEG recorded while a student solves a reasoning task tell the preference apart, and **which brain-region connections does the model rely on?**

1. EEG is recorded from 8 channels (Fp1, Fp2, F3, F4, C3, C4, O1, O2) while participants solve the short Hagen Matrices Test (HMT-S).
2. Each short EEG segment becomes a graph. The 8 channels are nodes. The 28 channel pairs are edges weighted by PLV.
3. A GCN classifies the graphs for two tasks: **AR** (Active vs Reflective) and **VV** (Verbal vs Visual).
4. GNNExplainer highlights the channel pairs behind each prediction. The explanations are checked with Fidelity+, Fidelity-, sparsity and stability (SHD).

## Pipeline at a glance

| Step | What happens | Where |
| --- | --- | --- |
| 1 | Read raw EEG and the class labels (from the ILS-based folder names) | notebook, section 2 |
| 2 | Cut 180 s, band-pass 8-30 Hz, 1 s windows | notebook, section 3 |
| 3 | PLV graph per 5 s segment (36 graphs per participant) and node features: log alpha power, log beta power, node strength | notebook, section 4 |
| 4 | Split the data (scheme A or B, see below) | notebook, section 5 |
| 5 | Per-participant normalization and a GCN with one sigmoid output | notebook, section 6 |
| 6 | Training per fold with early stopping (max 200 epochs, `PATIENCE = 50`) | notebook, section 7 |
| 7 | Participant-level evaluation | notebook, section 8 |
| 8 | GNNExplainer (5 repeats, top-7 of 28 pairs) | notebook, section 9 |
| 9 | Fidelity+, Fidelity-, sparsity, stability (SHD) | notebook, section 10 |
| 10 | Tables, figures and an exported archive | notebook, sections 11-12 |

Each notebook runs the whole pipeline end to end. Stages can be switched on or off with the `RUN_*` flags in the configuration cell.

## Two validation schemes

| | Scheme A (main result) | Scheme B (comparison) |
| --- | --- | --- |
| Name | Participant-based | Intra-subject |
| Split | By participant. A test participant never appears in training. | By question block. The same participants appear in training and test. |
| Folds | 7 | 6 |
| Question it answers | Does the model work on a **new person**? | Does the model work on **new trials of known people**? |
| Run name | `main_v5b` | `main_v5b_sd` |
| Notebook | `notebooks/eeg_gcn_v5_skema_a.ipynb` | `notebooks/eeg_gcn_v5_skema_b.ipynb` |

Scheme B can look better because the model may recognise the person instead of the learning preference. Scheme A is therefore the main result.

## Repository structure

```text
xai-eeg-gcn/
├── README.md
├── LICENSE                       CC BY 4.0, same as the dataset
├── requirements.txt
├── .gitignore
├── Dataset/
│   └── README.md                 How to download the public dataset (the data itself is git-ignored)
├── notebooks/
│   ├── eeg_gcn_v5_skema_a.ipynb  Scheme A: full pipeline (participant-based)
│   ├── eeg_gcn_v5_skema_b.ipynb  Scheme B: full pipeline (intra-subject)
│   └── exploration/
│       ├── preprocessing_hmts.ipynb   Early preprocessing and review notebook
│       └── eda_hmts.ipynb             Raw-data exploration (outputs cleared)
├── scripts/
│   ├── figures/                  Scripts that draw the Chapter IV figures from the exported results
│   └── xai_analysis/             Extra checks on the explanations (SHD, seed check)
└── results/
    ├── scheme_a_participant_based/   Exported tables of run main_v5b
    └── scheme_b_intra_subject/       Exported tables of run main_v5b_sd
```

## Data

The raw and preprocessed EEG are **not** stored in this repository. They are a public dataset:

> Baihaqi, W. M., Hidayah, I., Kusrohmaniah, S., Wijaya, A., & Setiawan, N. A. (2026). *Raw and Preprocessed EEG of ILS-Screened Verbal-Visual and Active-Reflective Learners during the Short Hagen Matrices Test (HMT-S)* (Version 1) [Data set]. Mendeley Data. https://doi.org/10.17632/vt65n2ydpm.1
> Landing page: https://data.mendeley.com/datasets/vt65n2ydpm/1 (license: CC BY 4.0)

See [`Dataset/README.md`](Dataset/README.md) for the folder layout the notebooks expect.

## Getting started

### Option 1: Kaggle (recommended, this is how the reported runs were made)

1. Create a Kaggle notebook and upload `notebooks/eeg_gcn_v5_skema_a.ipynb` (or `..._b.ipynb`).
2. Add the downloaded Mendeley dataset as a Kaggle dataset input. The notebook searches `/kaggle/input` for the folder `1. Active` by itself, so the exact folder layout does not matter.
3. Turn on Internet (the first cell installs `torch_geometric==2.8.1`) and choose a GPU.
4. Run once with `SMOKE_TEST = True` to check the setup. Then set `SMOKE_TEST = False` and use **Save Version, Save & Run All**.
5. An interrupted run can continue: add the previous version's output as an input. Folds that already have `DONE.json` are skipped.

Environment of the reported runs: Python 3.13, PyTorch 2.11, PyTorch Geometric 2.8.1, SEED 42.

### Option 2: Local machine

```bash
git clone https://github.com/dlzcods/xai-eeg-gcn.git
cd xai-eeg-gcn
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# download the Mendeley dataset and unzip it inside Dataset/ (see Dataset/README.md)
jupyter lab
```

Open a notebook from inside the repository folder. The notebook finds the raw EEG by searching `Dataset/` for the folder `1. Active`. It also looks for the project root (a folder that has both `requirements.txt` and `notebooks/`) and writes its output to `outputs/kaggle_local/` (git-ignored). A GPU is strongly advised for the GNNExplainer step.

## Reproducing the thesis figures

The figure scripts only **read** exported results. They do not retrain a model.

```bash
python scripts/figures/bab4_v14.py <scheme_A_export> <scheme_B_export> <output_folder>
```

`<scheme_A_export>` and `<scheme_B_export>` are the unzipped export folders of a run (`00_config` ... `08_notebook_full_run`), or the matching folders in `results/`. Run `python scripts/figures/<script>.py` without arguments to print the exact usage of each script (`bab4_v15.py` also needs the raw recordings).

| Script | Draws |
| --- | --- |
| `bab4_v14.py` | Main Chapter IV figures, in the order of the method chapter |
| `bab4_v15.py` | Spectra, node features per participant, PLV per participant, pair frequency per participant |
| `bab4_v16_pasangan.py` | Top channel pairs per class, one figure per scheme |
| `bab4_label.py` | Figures with uniform (a), (b), ... panel labels |
| `bab4_loss_split.py` | Loss curves, one figure per scheme |

## What is in `results/`

Each scheme folder keeps the light, human-readable part of the exported run:

| Folder | Content |
| --- | --- |
| `00_config`, `01_data_eda` | Run configuration, environment, participant and recording summaries |
| `02_preprocessing_and_graphs` | Mean PLV per class and per participant |
| `03_folds` | Which participants (A) or questions (B) are in each fold |
| `04_training` | Per-fold training history and the selected epoch |
| `05_evaluation` | Metrics, confusion matrices, participant-level predictions |
| `06_xai` | GNNExplainer outputs: pair frequency per class, quality metrics, stability |
| `07_visualization` | Figures written by the notebook |

Not included, to keep the repository small: model weights (`*.pt`), cached graphs (`*.npz`) and the zipped archives. They are rebuilt by running the notebook.

## Notes and limitations

- **Small sample.** The data has 28 participants (7 per class). Results describe this sample and should not be read as a general claim.
- **Label source.** Labels come from ILS screening done by the dataset authors. The notebooks do not recompute ILS.
- **Explanations are model explanations.** A highlighted channel pair shows what the trained GCN used. It is not proof of a brain mechanism.
- **License.** The code and results follow the dataset license, CC BY 4.0 (see `LICENSE`). Please give credit to this thesis and to the dataset authors.

## Citation

If you use this code, please cite the thesis and the dataset above.

```text
Al Hafiz, M. A. (2026). Penerapan Explainable Artificial Intelligence pada Graph Convolutional
Network Berbasis Phase Locking Value untuk Klasifikasi Preferensi Belajar Berdasarkan Sinyal EEG
[Undergraduate thesis]. Universitas Amikom Purwokerto.
```
