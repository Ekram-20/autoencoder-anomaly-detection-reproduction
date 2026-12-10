# Autoencoder Optimization for Anomaly Detection: A Reproduction Study

This repository reproduces the paper:

> V. Kumar, V. Srivastava, S. Mahjabin, A. Pal, S. Klüttermann, E. Müller,
> **"Autoencoder Optimization for Anomaly Detection: A Comparative Study with Shallow Algorithms"**, IEEE.
> https://ieeexplore.ieee.org/document/10650057

## The idea

An **autoencoder (AE)** learns to compress data into a small latent space and rebuild it.
If it is trained only on *normal* data, it rebuilds normal samples well and anomalies badly.
The **reconstruction error** therefore serves as the anomaly score.

Autoencoders are sensitive to their design: depth, latent size, learning rate and preprocessing.
The paper offers practical guidelines for these choices and compares optimized autoencoders
with classical "shallow" detectors such as LOF, KNN and CBLOF.

We re-implement those guidelines and check how closely the published results can be reproduced:

- **Image data (paper Table I):** convolutional autoencoders (CAE) on CIFAR-10, Fashion-MNIST, MNIST, SVHN and MVTec-AD.
  One class is treated as normal and another as anomalous. Metric: AUC-ROC.
- **Tabular data (paper Table II):** Basic AE vs. Variational AE (VAE) on ADBench and UCI datasets
  (Annthyroid, Breast Cancer, Cardio, Glass, Vowels, Waveform, Gas Drift, Ozone).
  Metrics: AUC-ROC and PR-AUC.

Key settings follow the paper: at least 5 layers, a latent size of 15–20 % of the input, StandardScaler,
Adam and MSE loss, with training on normal samples only.

## Files

| File | Content |
|---|---|
| `AE_AD_report.ipynb` | Main report: introduction, method, full code, results, discussion |
| `AE_Anomaly_Detection_Image_and_Tabular_Combined.ipynb` | Combined image + tabular pipeline, with a leakage-free "clean" protocol |
| `Image_Data.ipynb` | Original image experiments (CAE) |
| `AE_VAE_Full_8_Datasets_Methodology_Reimplementation (1).ipynb` | Original tabular experiments (AE vs. VAE) |
| `Autoencoder_Presentation_Updated.pdf` | Project presentation |
| `vikas.pdf` | The reference paper |

## How to run

Open `AE_AD_report.ipynb` and choose **Kernel → Restart & Run All**. The notebook installs missing packages
and downloads the datasets, so it needs internet access. For a quick smoke test, set `QUICK = True` in Section 4.

## Authors

Walaa Alsulaimani, Ekram Feras. Deep Learning course, supervised by Dr. Majdi.
