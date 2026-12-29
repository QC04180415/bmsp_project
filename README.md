# Epileptic Seizure Recognition Using Time-Frequency-Wavelet Features

## Research Question

Can handcrafted time-domain, frequency-domain, and wavelet features distinguish epileptic EEG segments from non-epileptic segments under class imbalance, and how well do they separate the five EEG states?

## Dataset

- Source: https://www.kaggle.com/datasets/harunshimanto/epileptic-seizure-recognition
- 11,500 EEG segments, each with 178 samples (approximately 1.03 s per segment; sampling rate approximately 173.61 Hz).
- Labels: class 1 = seizure activity; classes 2–5 = non-seizure states.
- Class distribution: each of the five classes contains 2,300 segments.
- Binary task: seizure (2,300) vs non-seizure (9,200), approximately 1:4 class imbalance.

## Project Structure

```text
bmsp_project/
├── data/
│   └── epileptic_seizure.csv
├── src/
│   └── main.py
├── figures/
│   ├── fig1_class_distribution.png
│   ├── cm_binary_SVM_RBF.png
│   ├── cm_binary_RandomForest.png
│   ├── cm_5class_SVM_RBF.png
│   ├── cm_5class_RandomForest.png
│   ├── fig_feature_importance.png
│   └── results_summary.txt
├── requirements.txt
└── README.md
```

## Environment Setup

```bash
pip install -r requirements.txt
```

## How to Run

```bash
cd src
python main.py
```

## Preprocessing and Method

1. Load `epileptic_seizure.csv` with Pandas, remove the first ID column (`Unnamed`), and use `X1`–`X178` as the EEG signal.
2. Since the original dataset is already pre-filtered and pre-segmented, no additional band-pass/notch filter or ICA artifact removal is applied. Each segment is mean-centered before FFT to remove the DC component.
3. Extract 30 features per segment:
   - 13 time-domain features: mean, standard deviation, skewness, kurtosis, RMS, peak-to-peak amplitude, mean absolute value, log energy, zero-crossing rate, line length, and Hjorth activity, mobility, and complexity.
   - 11 frequency-domain features: relative powers in delta (0.5–4 Hz), theta (4–8 Hz), alpha (8–13 Hz), beta (13–30 Hz), and gamma (30–85 Hz) bands, log total power, spectral centroid, spectral bandwidth, spectral entropy, SEF95, and peak frequency.
   - 6 wavelet features using db4 wavelet with 4-level decomposition: relative energies of A4, D4, D3, D2, D1, and wavelet entropy.
4. Standardize features using `StandardScaler` fitted only on the training set to avoid information leakage.
5. Train SVM-RBF and Random Forest classifiers with `class_weight='balanced'`.
6. Evaluate binary seizure detection and five-class recognition using an 80/20 stratified train–test split, plus supplementary 5-fold stratified cross-validation. Metrics include Accuracy, F1-score, macro-F1, and confusion matrices.
7. Paths are resolved via absolute paths relative to `main.py` for cross-platform reproducibility.

## Results

### 80/20 Stratified Hold-Out Split

- Binary classification (seizure vs non-seizure):
  - SVM-RBF: Accuracy = 0.9870, Seizure F1 = 0.9679
  - Random Forest: Accuracy = 0.9865, Seizure F1 = 0.9660
- Five-class classification:
  - SVM-RBF: Accuracy = 0.7983, Macro-F1 = 0.7955
  - Random Forest: Accuracy = 0.8109, Macro-F1 = 0.8098

### Supplementary 5-Fold Stratified Cross-Validation

- Binary classification:
  - SVM-RBF: Mean F1 = 0.9708 +/- 0.0044, Mean Accuracy = 0.9882 +/- 0.0018
  - Random Forest: Mean F1 = 0.9685 +/- 0.0033, Mean Accuracy = 0.9874 +/- 0.0013
- Five-class classification:
  - SVM-RBF: Mean Accuracy = 0.7922 +/- 0.0145, Mean Macro-F1 = 0.7908 +/- 0.0148
  - Random Forest: Mean Accuracy = 0.8010 +/- 0.0044, Mean Macro-F1 = 0.8004 +/- 0.0046

### Top Features (Random Forest, Binary)

- std: 0.1559
- log_total_power: 0.1523
- hjorth_activity: 0.1326
- rms: 0.1175
- p2p: 0.0974
- log_energy: 0.0775
- line_length: 0.0761
- mean_abs: 0.0528
- hjorth_complexity: 0.0214
- alpha_rel: 0.0165

## Outputs

After running `python main.py`, the following files are generated in `figures/`:

- `fig1_class_distribution.png`
- `cm_binary_SVM_RBF.png`
- `cm_binary_RandomForest.png`
- `cm_5class_SVM_RBF.png`
- `cm_5class_RandomForest.png`
- `fig_feature_importance.png`
- `results_summary.txt`

## GitHub Repository

https://github.com/QC04180415/bmsp_project
