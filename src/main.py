import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import skew, kurtosis
from sklearn.base import clone
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score
)
import pywt

# ---------- Absolute Paths (avoid Windows relative-path OSError) ----------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "epileptic_seizure.csv")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)
SUMMARY_PATH = os.path.join(FIG_DIR, "results_summary.txt")

summary_lines = []


def log(msg=""):
    print(msg)
    summary_lines.append(str(msg))


def fig_path(filename):
    return os.path.abspath(os.path.join(FIG_DIR, filename))


# ---------- 1. Load Data ----------
df = pd.read_csv(DATA_PATH)
df.columns = df.columns.astype(str).str.strip()

log("Raw shape: " + str(df.shape))
log("Columns head/tail: " + str(list(df.columns[:3])) + " ... " + str(list(df.columns[-3:])))

# Remove first ID column (e.g., "Unnamed" or "Unnamed: 0")
first_col = df.columns[0]
if "Unnamed" in first_col or not first_col.startswith("X"):
    df = df.drop(columns=[first_col])

# Use X1-X178 as signal and y as label
feature_cols = [f"X{i}" for i in range(1, 179)]
missing = [c for c in feature_cols + ["y"] if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

X_raw = df[feature_cols].values.astype(float)
y_5 = df["y"].values.astype(int)
y_bin = (y_5 == 1).astype(int)  # 1 = seizure, 0 = non-seizure

log("Clean shape: " + str(df.shape))
log("\n5-class distribution:")
log(pd.Series(y_5).value_counts().sort_index().to_string())
log("\nBinary distribution (1=seizure):")
log(pd.Series(y_bin).value_counts().sort_index().to_string())

# Class distribution figure
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
pd.Series(y_5).value_counts().sort_index().plot.bar(ax=axes[0])
axes[0].set_title("5-class distribution")
axes[0].set_xlabel("Class")
axes[0].set_ylabel("Count")

pd.Series(y_bin).value_counts().sort_index().plot.bar(ax=axes[1])
axes[1].set_title("Binary distribution (1=seizure)")
axes[1].set_xlabel("Class")
axes[1].set_ylabel("Count")

plt.tight_layout()
plt.savefig(fig_path("fig1_class_distribution.png"), dpi=150)
plt.close()

# ---------- 2. Feature Extraction ----------
FS = 173.61

TIME_FEATURE_NAMES = [
    "mean", "std", "skew", "kurtosis", "rms", "p2p", "mean_abs",
    "log_energy", "zcr", "line_length",
    "hjorth_activity", "hjorth_mobility", "hjorth_complexity"
]
FREQ_FEATURE_NAMES = [
    "delta_rel", "theta_rel", "alpha_rel", "beta_rel", "gamma_rel",
    "log_total_power", "spec_centroid", "spec_bandwidth",
    "spec_entropy", "sef95", "peak_freq"
]
WAVELET_FEATURE_NAMES = [
    "A4_rel", "D4_rel", "D3_rel", "D2_rel", "D1_rel", "wavelet_entropy"
]
FEATURE_NAMES = TIME_FEATURE_NAMES + FREQ_FEATURE_NAMES + WAVELET_FEATURE_NAMES


def time_features(seg):
    mean = np.mean(seg)
    std = np.std(seg)
    sk = skew(seg)
    kur = kurtosis(seg)
    rms = np.sqrt(np.mean(seg ** 2))
    p2p = np.ptp(seg)
    mean_abs = np.mean(np.abs(seg))
    log_energy = np.log(np.sum(seg ** 2) + 1e-12)
    zcr = np.mean(np.diff(np.sign(seg)) != 0)
    line_length = np.sum(np.abs(np.diff(seg)))

    d1 = np.diff(seg)
    d2 = np.diff(d1)
    activity = np.var(seg)
    mobility = np.sqrt(np.var(d1) / (activity + 1e-12))
    complexity = np.sqrt(np.var(d2) / (np.var(d1) + 1e-12)) / (mobility + 1e-12)

    return [
        mean, std, sk, kur, rms, p2p, mean_abs,
        log_energy, zcr, line_length,
        activity, mobility, complexity
    ]


def freq_features(seg):
    seg = seg - np.mean(seg)
    n = len(seg)
    fft_vals = np.fft.rfft(seg)
    freqs = np.fft.rfftfreq(n, d=1 / FS)
    power = np.abs(fft_vals) ** 2
    total = np.sum(power) + 1e-12

    bands = [(0.5, 4), (4, 8), (8, 13), (13, 30), (30, 85)]
    rel_powers = []
    for lo, hi in bands:
        mask = (freqs >= lo) & (freqs < hi)
        rel_powers.append(np.sum(power[mask]) / total)

    log_total = np.log(total + 1e-12)
    centroid = np.sum(freqs * power) / total
    bandwidth = np.sqrt(np.sum((freqs - centroid) ** 2 * power) / total)
    spec_entropy = -np.sum((power / total) * np.log(power / total + 1e-12))
    cumsum = np.cumsum(power) / total
    sef95 = freqs[np.searchsorted(cumsum, 0.95)]
    peak_freq = freqs[np.argmax(power)]

    return rel_powers + [
        log_total, centroid, bandwidth,
        spec_entropy, sef95, peak_freq
    ]


def wavelet_features(seg, wavelet="db4", level=4):
    coeffs = pywt.wavedec(seg, wavelet, level=level)
    energies = np.array([np.sum(c ** 2) for c in coeffs])
    total = np.sum(energies) + 1e-12
    rel = energies / total
    entropy = -np.sum(rel * np.log(rel + 1e-12))
    return list(rel) + [entropy]


log("\nExtracting features...")
X_feat = np.array([
    time_features(seg) + freq_features(seg) + wavelet_features(seg)
    for seg in X_raw
])
log("Feature matrix: " + str(X_feat.shape))

# ---------- 3. Binary Classification (80/20 hold-out) ----------
X_tr, X_te, y_tr, y_te = train_test_split(
    X_feat, y_bin, test_size=0.2, random_state=42, stratify=y_bin
)

scaler = StandardScaler()
X_tr_s = scaler.fit_transform(X_tr)
X_te_s = scaler.transform(X_te)

log("\n===== Binary Classification =====")

binary_models = {
    "SVM_RBF": SVC(
        kernel="rbf", C=10, gamma="scale",
        class_weight="balanced", random_state=42
    ),
    "RandomForest": RandomForestClassifier(
        n_estimators=300, min_samples_leaf=2,
        class_weight="balanced", random_state=42, n_jobs=-1
    )
}

for name, clf in binary_models.items():
    clf.fit(X_tr_s, y_tr)
    y_pred = clf.predict(X_te_s)

    log(f"\n--- {name} ---")
    log("Accuracy: " + str(round(accuracy_score(y_te, y_pred), 4)))
    log("F1 (seizure): " + str(round(f1_score(y_te, y_pred), 4)))
    log(classification_report(
        y_te, y_pred,
        target_names=["non-seizure", "seizure"],
        digits=4
    ))

    cm = confusion_matrix(y_te, y_pred)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["non", "seizure"])
    ax.set_yticklabels(["non", "seizure"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{name} Binary CM")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="black")
    plt.tight_layout()
    plt.savefig(fig_path(f"cm_binary_{name}.png"), dpi=150)
    plt.close()

# Feature importance (Random Forest, binary)
rf = RandomForestClassifier(
    n_estimators=300, min_samples_leaf=2,
    class_weight="balanced", random_state=42, n_jobs=-1
)
rf.fit(X_tr_s, y_tr)
importances = rf.feature_importances_
top_idx = np.argsort(importances)[::-1][:15]

plt.figure(figsize=(8, 5))
plt.bar(range(15), importances[top_idx])
plt.xticks(range(15), [FEATURE_NAMES[i] for i in top_idx], rotation=45, ha="right")
plt.title("Top-15 Feature Importances (RF, Binary)")
plt.tight_layout()
plt.savefig(fig_path("fig_feature_importance.png"), dpi=150)
plt.close()

log("\nTop-10 features (RF, Binary):")
for idx in np.argsort(importances)[::-1][:10]:
    log(f"{FEATURE_NAMES[idx]}: {importances[idx]:.4f}")

# ---------- 4. Five-Class Classification (80/20 hold-out) ----------
X_tr5, X_te5, y_tr5, y_te5 = train_test_split(
    X_feat, y_5, test_size=0.2, random_state=42, stratify=y_5
)

scaler5 = StandardScaler()
X_tr5_s = scaler5.fit_transform(X_tr5)
X_te5_s = scaler5.transform(X_te5)

log("\n===== 5-Class Classification =====")

multi_models = {
    "SVM_RBF": SVC(
        kernel="rbf", C=10, gamma="scale",
        class_weight="balanced", random_state=42
    ),
    "RandomForest": RandomForestClassifier(
        n_estimators=300, min_samples_leaf=2,
        class_weight="balanced", random_state=42, n_jobs=-1
    )
}

for name, clf in multi_models.items():
    clf.fit(X_tr5_s, y_tr5)
    y_pred5 = clf.predict(X_te5_s)

    log(f"\n--- {name} ---")
    log("Accuracy: " + str(round(accuracy_score(y_te5, y_pred5), 4)))
    log("Macro-F1: " + str(round(f1_score(y_te5, y_pred5, average="macro"), 4)))
    log(classification_report(y_te5, y_pred5, digits=4))

    cm = confusion_matrix(y_te5, y_pred5)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    ax.set_xticklabels([str(i) for i in range(1, 6)])
    ax.set_yticklabels([str(i) for i in range(1, 6)])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{name} 5-Class CM")
    for i in range(5):
        for j in range(5):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="black", fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_path(f"cm_5class_{name}.png"), dpi=150)
    plt.close()

# ---------- 5. 5-Fold Stratified Cross-Validation (Supplementary) ----------
log("\n===== 5-Fold Stratified Cross-Validation (Binary) =====")
cv_bin = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, clf in binary_models.items():
    pipe = make_pipeline(StandardScaler(), clone(clf))
    cv_f1 = cross_val_score(pipe, X_feat, y_bin, cv=cv_bin, scoring="f1")
    cv_acc = cross_val_score(pipe, X_feat, y_bin, cv=cv_bin, scoring="accuracy")

    log(f"\n--- {name} ---")
    log("Fold F1: " + str(np.round(cv_f1, 4)))
    log(f"Mean F1: {cv_f1.mean():.4f} +/- {cv_f1.std():.4f}")
    log(f"Mean Accuracy: {cv_acc.mean():.4f} +/- {cv_acc.std():.4f}")

log("\n===== 5-Fold Stratified Cross-Validation (5-Class) =====")
cv_multi = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, clf in multi_models.items():
    pipe = make_pipeline(StandardScaler(), clone(clf))
    cv_acc = cross_val_score(pipe, X_feat, y_5, cv=cv_multi, scoring="accuracy")
    cv_f1m = cross_val_score(pipe, X_feat, y_5, cv=cv_multi, scoring="f1_macro")

    log(f"\n--- {name} ---")
    log("Fold Accuracy: " + str(np.round(cv_acc, 4)))
    log(f"Mean Accuracy: {cv_acc.mean():.4f} +/- {cv_acc.std():.4f}")
    log("Fold Macro-F1: " + str(np.round(cv_f1m, 4)))
    log(f"Mean Macro-F1: {cv_f1m.mean():.4f} +/- {cv_f1m.std():.4f}")

# ---------- Save Summary ----------
with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(summary_lines))

log("\nDone. Figures saved in: " + os.path.abspath(FIG_DIR))
log("Summary saved to: " + os.path.abspath(SUMMARY_PATH))
