# Improved 5-Class SVM on NSL-KDD — Notebook Build Guide

How to use this file:

- Each **Cell** below is one Jupyter notebook cell, in order.
- **[Markdown]** cells: create a *Markdown* cell and paste the contents of the `markdown` block.
- **[Code]** cells: create a *Code* cell and paste the contents of the `python` block.
- The notebook can live in any folder inside `Project ML KDD\` (e.g. `NEW ML\`): Cell 3 searches upward for `data\`.
- Each step ends with an **Expected output** note so you can check your results.

---

## Table of Contents

1. [Step 1 — Understanding the Dataset](#step-1--understanding-the-dataset)
2. [Step 2 — Exploratory Data Analysis (EDA)](#step-2--exploratory-data-analysis-eda)
3. [Step 3 — Data Preprocessing](#step-3--data-preprocessing)
4. [Step 4 — Feature Selection and Feature Derivation](#step-4--feature-selection-and-feature-derivation)
5. [Step 5 — Dataset Splitting](#step-5--dataset-splitting)
6. [Step 6 — Selection of Machine Learning Algorithms](#step-6--selection-of-machine-learning-algorithms)
7. [Step 7 — Model Implementation and Training](#step-7--model-implementation-and-training)
8. [Step 8 — Model Evaluation](#step-8--model-evaluation)
9. [Step 9 — Model Comparison](#step-9--model-comparison)
10. [Step 10 — Feature Importance and Result Interpretation](#step-10--feature-importance-and-result-interpretation)

---

## Step 1 — Understanding the Dataset

### Cell 1 — [Markdown] Title and project overview

```markdown
# Network Intrusion Detection on NSL-KDD — Improved 5-Class SVM

**Goal:** Re-implement the SVM methodology of Antony et al. (2026), *"Machine learning-based intrusion detection
framework using NSL-KDD dataset"*, Discover Artificial Intelligence 6:953, and improve it for the harder
**5-class** problem (Normal / DoS / Probe / R2L / U2R), using techniques from established literature.

**Key differences from the base paper**

| | Base paper | This notebook |
|---|---|---|
| Task | Binary (Normal vs Attack) | 5-class (Normal, DoS, Probe, R2L, U2R) |
| Evaluation split | Random 80:20 of one file | Official split: train on KDDTrain+, test on KDDTest+ |
| Categorical encoding | Label encoding | One-hot encoding |
| Main model | SVM (4 kernels) | SVM + regularization, tuning, class weighting, and an SVM ensemble |

**Why the official split:** KDDTest+ contains 17 attack types that never appear in KDDTrain+, so it measures
generalisation to new attacks. A random split of the same file mostly measures memorisation. That is why the paper's
~99% (binary, random split) is not comparable to 5-class results on KDDTest+ (Tavallaee et al., 2009).

**Notebook roadmap → project requirements**

| Step | Covers requirement |
|---|---|
| 1 Understanding the dataset, 2 EDA | EDA |
| 3 Preprocessing, 4 Feature selection & derivation | Feature derivation |
| 5 Splitting, 6 Algorithm selection, 7 Training | Classification |
| 7 Training (C, class weights) | Regularization |
| 7 Training (cross-validated grid search) | Hyperparameter tuning |
| 7–9 (bagged / stacked SVM ensemble) | Ensemble techniques |
| 8 Evaluation, 9 Comparison, 10 Interpretation | Performance analysis |
```

### Cell 2 — [Markdown] Step heading

```markdown
## Step 1 — Understanding the Dataset
```

### Cell 3 — [Code] Imports and configuration

```python
# ---- core libraries ----
import os, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 200)
sns.set_theme(style="whitegrid")

# ---- reproducibility ----
SEED = 42                      # one seed for every random operation in the notebook
np.random.seed(SEED)

# ---- paths: search upward from the notebook's folder for data/KDDTrain+.txt ----
def find_data_dir(start=Path.cwd(), marker="KDDTrain+.txt"):
    for folder in [start, *start.parents]:
        if (folder / "data" / marker).exists():
            return folder / "data"
    raise FileNotFoundError(f"No 'data/{marker}' found in {start} or any parent folder")

DATA_DIR   = find_data_dir()
TRAIN_FILE = DATA_DIR / "KDDTrain+.txt"
TEST_FILE  = DATA_DIR / "KDDTest+.txt"

print("Data folder:", DATA_DIR.resolve())
print("Train file found:", TRAIN_FILE.exists(), "| Test file found:", TEST_FILE.exists())
```

### Cell 4 — [Code] Column names and feature dictionary

```python
# The raw files have no header row. These are the 41 features defined for KDD Cup 99 / NSL-KDD,
# plus 'label' (the attack name) and 'difficulty' (how many of 21 reference classifiers got the row right).
COLUMNS = [
    # --- Basic features of each TCP connection ---
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent",
    # --- Content features (domain knowledge, inside the payload) ---
    "hot", "num_failed_logins", "logged_in", "num_compromised", "root_shell",
    "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login",
    # --- Time-based traffic features (last 2 seconds) ---
    "count", "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate",
    "srv_rerror_rate", "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    # --- Host-based traffic features (last 100 connections to the same host) ---
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
    # --- Target + metadata ---
    "label", "difficulty",
]

FEATURE_GROUPS = {
    "Basic (connection)":            COLUMNS[0:9],
    "Content (payload)":             COLUMNS[9:22],
    "Time-based traffic (2s)":       COLUMNS[22:31],
    "Host-based traffic (100 conn)": COLUMNS[31:41],
}

for group, cols in FEATURE_GROUPS.items():
    print(f"{group:32s} {len(cols):2d} features: {cols}")

print("\nTotal input features:", sum(len(c) for c in FEATURE_GROUPS.values()))
```

### Cell 5 — [Code] Load the data

```python
train_df = pd.read_csv(TRAIN_FILE, header=None, names=COLUMNS)
test_df  = pd.read_csv(TEST_FILE,  header=None, names=COLUMNS)

print(f"KDDTrain+ : {train_df.shape[0]:,} records x {train_df.shape[1]} columns")
print(f"KDDTest+  : {test_df.shape[0]:,} records x {test_df.shape[1]} columns")

train_df.head()
```

### Cell 6 — [Code] Data types: numerical vs categorical

```python
TARGET   = "label"
METADATA = ["difficulty"]            # not a network measurement, so it is never used as a feature
FEATURES = [c for c in COLUMNS if c not in [TARGET] + METADATA]

CATEGORICAL = train_df[FEATURES].select_dtypes(include="object").columns.tolist()
NUMERICAL   = [c for c in FEATURES if c not in CATEGORICAL]

# Numerical features split further: binary flags (0/1) vs continuous/count values
BINARY     = [c for c in NUMERICAL if set(train_df[c].unique()) <= {0, 1}]
CONTINUOUS = [c for c in NUMERICAL if c not in BINARY]

print(f"Input features : {len(FEATURES)}")
print(f"  Categorical  : {len(CATEGORICAL)} -> {CATEGORICAL}")
print(f"  Numerical    : {len(NUMERICAL)}")
print(f"    binary 0/1 : {len(BINARY)} -> {BINARY}")
print(f"    continuous : {len(CONTINUOUS)}")
print(f"Target         : '{TARGET}'")

summary = pd.DataFrame({
    "dtype":    train_df[FEATURES].dtypes.astype(str),
    "n_unique": train_df[FEATURES].nunique(),
    "type":     [
        "categorical" if c in CATEGORICAL else "binary" if c in BINARY else "continuous"
        for c in FEATURES
    ],
})
summary
```

### Cell 7 — [Code] Categorical attribute levels

```python
for c in CATEGORICAL:
    tr_levels, te_levels = set(train_df[c]), set(test_df[c])
    print(
        f"{c:14s} train levels: {len(tr_levels):2d} | test levels: {len(te_levels):2d} "
        f"| in test but not train: {sorted(te_levels - tr_levels) or 'none'}"
    )

print("\nprotocol_type values:", sorted(train_df["protocol_type"].unique()))
print("flag values         :", sorted(train_df["flag"].unique()))
```

### Cell 8 — [Code] Target variable: attack names → 5 classes

```python
# Standard mapping of NSL-KDD attack names to the 4 attack categories (+ Normal)
ATTACK_MAP = {"normal": "Normal"}
ATTACK_MAP.update({a: "DoS" for a in [
    "neptune", "smurf", "pod", "teardrop", "land", "back",
    "apache2", "udpstorm", "processtable", "mailbomb", "worm",
]})
ATTACK_MAP.update({a: "Probe" for a in [
    "ipsweep", "satan", "nmap", "portsweep", "mscan", "saint",
]})
ATTACK_MAP.update({a: "R2L" for a in [
    "guess_passwd", "ftp_write", "imap", "phf", "multihop",
    "warezmaster", "warezclient", "spy", "xlock", "xsnoop",
    "snmpguess", "snmpgetattack", "httptunnel", "sendmail", "named",
]})
ATTACK_MAP.update({a: "U2R" for a in [
    "buffer_overflow", "loadmodule", "perl", "rootkit",
    "sqlattack", "xterm", "ps",
]})
CLASSES = ["Normal", "DoS", "Probe", "R2L", "U2R"]

for df in (train_df, test_df):
    df["label"] = df["label"].str.strip().str.lower()
    unmapped = set(df["label"]) - set(ATTACK_MAP)
    assert not unmapped, f"Unmapped attack names: {unmapped}"   # never drop rows silently
    df["attack_class"] = df["label"].map(ATTACK_MAP)

counts = pd.DataFrame({
    "train_count": train_df["attack_class"].value_counts(),
    "train_%":     (train_df["attack_class"].value_counts(normalize=True) * 100).round(2),
    "test_count":  test_df["attack_class"].value_counts(),
    "test_%":      (test_df["attack_class"].value_counts(normalize=True) * 100).round(2),
}).reindex(CLASSES)
counts
```

### Cell 9 — [Code] Unseen attack types in the test set

```python
train_attacks, test_attacks = set(train_df["label"]), set(test_df["label"])
novel = sorted(test_attacks - train_attacks)

print(f"Distinct attack names - train: {len(train_attacks)} | test: {len(test_attacks)}")
print(f"Attack types in TEST never seen in TRAIN ({len(novel)}):")

novel_df = (
    test_df[test_df["label"].isin(novel)]
    .groupby(["attack_class", "label"])
    .size()
    .rename("test_rows")
    .reset_index()
)
display(novel_df)

share = test_df["label"].isin(novel).mean() * 100
print(f"\n{share:.1f}% of KDDTest+ records belong to attack types the model will never see in training.")
```

### Cell 10 — [Markdown] Step 1 summary

```markdown
### Step 1 — Summary

**Input features and target**
- **41 input features** describing one network connection, in four groups: basic (9), content (13),
  time-based traffic over the last 2 seconds (9), and host-based traffic over the last 100 connections (10).
- **Target:** `label`, the specific attack name (23 types in train, 38 in test). We map it to **5 classes**:
  Normal, DoS, Probe, R2L and U2R.
- `difficulty` is metadata added by the dataset authors (how many of 21 reference classifiers labelled the row
  correctly). It is not a network measurement, so it is **excluded** to avoid leakage.

**Records and attributes**
- KDDTrain+: **125,973 records × 43 columns**. KDDTest+: **22,544 records × 43 columns**.

**Attribute types**
- **Categorical (3):** `protocol_type` (3 values), `service` (70), `flag` (11).
- **Numerical (38):** binary 0/1 flags (e.g. `logged_in`, `root_shell`), counts (e.g. `count`, `srv_count`),
  rates in [0, 1] (e.g. `serror_rate`), and heavily skewed byte and duration values (`src_bytes`, `dst_bytes`, `duration`).

**Real-world problem**
A network intrusion detection system (NIDS) inspects connection records and flags malicious ones. Each class
describes a different type of attacker behaviour:
- **DoS:** floods a service to make it unavailable (e.g. `neptune` SYN flood, `smurf`).
- **Probe:** scans the network to gather information (e.g. `portsweep`, `nmap`).
- **R2L:** a remote attacker gains local access (e.g. `guess_passwd`, `warezmaster`).
- **U2R:** a local user escalates to root (e.g. `buffer_overflow`, `rootkit`).

**Problem type**
- **Supervised multi-class classification** (5 discrete classes), not regression.
- It is **highly imbalanced**: U2R is only 52 of 125,973 training rows (0.04%) and R2L is 995 (0.79%). Accuracy alone will be misleading, so we also report **macro-F1** and per-class recall.
- There is a **distribution shift**. 17 attack types appear only in KDDTest+, and R2L grows from 0.8% of train to 12.8% of test. This is why NSL-KDD 5-class results on KDDTest+ are much lower than random-split results.

**Reference:** Tavallaee, M., Bagheri, E., Lu, W., & Ghorbani, A. A. (2009). *A detailed analysis of the KDD CUP 99
data set.* IEEE Symposium on Computational Intelligence for Security and Defense Applications (CISDA).
```

### Step 1 — Expected output

| Cell | What you should see |
|---|---|
| 3 | `Train file found: True \| Test file found: True` |
| 4 | 9 + 13 + 9 + 10 = **41** input features |
| 5 | KDDTrain+ **125,973 × 43**, KDDTest+ **22,544 × 43** |
| 6 | **3** categorical, **38** numerical; `num_outbound_cmds` has `n_unique = 1` (constant, dropped in Step 4) |
| 7 | `service` has 70 train / 64 test levels, and **no** test-only levels |
| 8 | Train: Normal 67,343 · DoS 45,927 · Probe 11,656 · R2L 995 · U2R 52<br>Test: Normal 9,711 · DoS 7,460 · Probe 2,421 · R2L 2,885 · U2R 67 |
| 9 | **17** attack types appear only in the test set |

**Target to beat:** the existing 5-class model scores **75.31% accuracy / 0.52 macro-F1** on KDDTest+.

---

## Step 2 — Exploratory Data Analysis (EDA)

> All EDA decisions are made on **KDDTrain+ only**. KDDTest+ is looked at only to describe the distribution shift
> (2.10). No preprocessing choice is fitted on it.

### Cell 11 — [Markdown] Step heading

```markdown
## Step 2 — Exploratory Data Analysis (EDA)
```

### Cell 12 — [Markdown]

```markdown
## 2.1 Structure and statistical summary
```

### Cell 13 — [Code] Column types and memory

```python
train_df.info(memory_usage="deep")
```

### Cell 14 — [Code] Numerical summary with skewness and sparsity

```python
num_summary = train_df[NUMERICAL].describe().T
num_summary["skew"]   = train_df[NUMERICAL].skew()
num_summary["zero_%"] = (train_df[NUMERICAL] == 0).mean() * 100     # how sparse each feature is

num_summary.round(3)
```

### Cell 15 — [Code] Categorical summary

```python
train_df[CATEGORICAL].describe().T
```

### Cell 16 — [Markdown]

```markdown
## 2.2 Missing values and duplicate records
```

### Cell 17 — [Code] Missing and infinite values

```python
missing = pd.DataFrame({
    "train_missing": train_df.isna().sum(),
    "test_missing":  test_df.isna().sum(),
})

print("Total missing values - train:", int(missing["train_missing"].sum()),
      "| test:", int(missing["test_missing"].sum()))
print("Infinite values in numerical columns - train:",
      int(np.isinf(train_df[NUMERICAL].to_numpy(dtype=float)).sum()))
```

### Cell 18 — [Code] Duplicates, label conflicts and train/test overlap

```python
dup_rows     = train_df.duplicated(subset=FEATURES + ["label"]).sum()
dup_features = train_df.duplicated(subset=FEATURES).sum()

# same 41 feature values but different class -> unavoidable label noise
labels_per_x = train_df.groupby(FEATURES, sort=False)["attack_class"].nunique()
conflicting  = int((labels_per_x > 1).sum())

# rows of train whose 41 feature values also occur in test
overlap = train_df[FEATURES].merge(test_df[FEATURES].drop_duplicates(), on=FEATURES, how="inner")

print(f"Exact duplicate records (features + label) in train : {dup_rows}")
print(f"Records with duplicated feature values in train     : {dup_features}")
print(f"Feature vectors that carry conflicting class labels : {conflicting}")
print(f"Train records that also appear in test (features)   : {len(overlap)}")
```

### Cell 19 — [Markdown]

```markdown
## 2.3 Constant and near-constant features
```

### Cell 20 — [Code]

```python
constant      = [c for c in NUMERICAL if train_df[c].nunique() == 1]
top_share     = train_df[NUMERICAL].apply(lambda s: s.value_counts(normalize=True).iloc[0])
near_constant = top_share[(top_share > 0.995) & (top_share < 1)].sort_values(ascending=False)

print("Constant features:", constant)
print("\nNear-constant features (>99.5% of rows share one value):")
(near_constant * 100).round(3).rename("most_common_value_%").to_frame()
```

### Cell 21 — [Markdown]

```markdown
## 2.4 Target class distribution
```

### Cell 22 — [Code]

```python
CLASS_COLORS = {"Normal": "#4C72B0", "DoS": "#DD8452", "Probe": "#55A868", "R2L": "#C44E52", "U2R": "#8172B3"}

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
for ax, (name, df) in zip(axes, [("KDDTrain+", train_df), ("KDDTest+", test_df)]):
    vc = df["attack_class"].value_counts().reindex(CLASSES)
    bars = ax.bar(CLASSES, vc.values, color=[CLASS_COLORS[c] for c in CLASSES])
    ax.set_yscale("log")
    ax.set_title(f"{name} class distribution (log scale)")
    ax.set_ylabel("records (log)")
    for b, v in zip(bars, vc.values):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:,}\n({v / len(df) * 100:.2f}%)",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylim(top=vc.max() * 8)
plt.tight_layout()
plt.show()

vc_train = train_df["attack_class"].value_counts()
print(f"Imbalance ratio (largest / smallest class) in train: {vc_train.max() / vc_train.min():,.0f} : 1")
```

### Cell 23 — [Markdown]

```markdown
## 2.5 Categorical attributes vs class
```

### Cell 24 — [Code] protocol_type and flag

```python
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
for ax, col in zip(axes, ["protocol_type", "flag"]):
    ct    = pd.crosstab(train_df[col], train_df["attack_class"], normalize="index")[CLASSES]
    order = train_df[col].value_counts().index
    ct.loc[order].plot(kind="barh", stacked=True, ax=ax, color=[CLASS_COLORS[c] for c in CLASSES],
                       width=0.8, legend=False)
    ax.invert_yaxis()
    ax.set_xlabel("share of records")
    ax.set_title(f"Class composition by {col} (train)")
    for i, n in enumerate(train_df[col].value_counts().loc[order]):
        ax.text(1.01, i, f"n={n:,}", va="center", fontsize=8)
axes[1].legend(CLASSES, bbox_to_anchor=(1.18, 1), loc="upper left")
plt.tight_layout()
plt.show()
```

### Cell 25 — [Code] Top 20 services

```python
top_services = train_df["service"].value_counts().head(20).index
ct = pd.crosstab(train_df["service"], train_df["attack_class"])[CLASSES].loc[top_services]

ax = ct.plot(kind="bar", stacked=True, figsize=(15, 5), color=[CLASS_COLORS[c] for c in CLASSES], width=0.85)
ax.set_title("Top 20 services by record count, split by class (train)")
ax.set_ylabel("records")
plt.xticks(rotation=60, ha="right")
plt.tight_layout()
plt.show()

shares   = ct.div(ct.sum(axis=1), axis=0)
dominant = shares.max(axis=1) > 0.95
print("Services among the top 20 where one class makes up >95% of records:")
pd.DataFrame({
    "dominant_class": shares.idxmax(axis=1)[dominant],
    "share_%":        (shares.max(axis=1)[dominant] * 100).round(1),
})
```

### Cell 26 — [Markdown]

```markdown
## 2.6 Distribution of numerical attributes
```

### Cell 27 — [Code] Skewness of continuous features

```python
skew = train_df[CONTINUOUS].skew().sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(14, 4.5))
skew.plot(kind="bar", ax=ax, color=np.where(skew.abs() > 10, "#C44E52", "#4C72B0"))
ax.axhline(1, ls="--", c="grey", lw=1)
ax.set_yscale("symlog")
ax.set_title("Skewness of continuous features (train) - red: |skew| > 10")
ax.set_ylabel("skewness (symlog)")
plt.xticks(rotation=75, ha="right")
plt.tight_layout()
plt.show()

print(f"Features with |skew| > 1 : {(skew.abs() > 1).sum()} of {len(skew)}")
print(f"Features with |skew| > 10: {(skew.abs() > 10).sum()} -> {skew[skew.abs() > 10].index.tolist()}")
```

### Cell 28 — [Code] Heavy-tailed features: raw vs log1p

```python
HEAVY = ["duration", "src_bytes", "dst_bytes"]

fig, axes = plt.subplots(2, 3, figsize=(15, 7))
for j, col in enumerate(HEAVY):
    axes[0, j].hist(train_df[col], bins=60, color="#4C72B0")
    axes[0, j].set_yscale("log")
    axes[0, j].set_title(f"{col} - raw (max={train_df[col].max():,.0f})")

    axes[1, j].hist(np.log1p(train_df[col]), bins=60, color="#55A868")
    axes[1, j].set_yscale("log")
    axes[1, j].set_title(f"log1p({col})")
plt.suptitle("Heavy-tailed byte/duration features: raw vs log1p (train, y on log scale)", y=1.01)
plt.tight_layout()
plt.show()
```

### Cell 29 — [Code] Traffic features

```python
SHOW = ["count", "srv_count", "dst_host_count", "dst_host_srv_count",
        "serror_rate", "rerror_rate", "same_srv_rate", "dst_host_same_srv_rate"]

fig, axes = plt.subplots(2, 4, figsize=(17, 7))
for ax, col in zip(axes.ravel(), SHOW):
    ax.hist(train_df[col], bins=50, color="#4C72B0")
    ax.set_title(f"{col}  (skew={train_df[col].skew():.2f})")
plt.suptitle("Distributions of traffic features (train)", y=1.01)
plt.tight_layout()
plt.show()
```

### Cell 30 — [Markdown]

```markdown
## 2.7 Outlier analysis
```

### Cell 31 — [Code] IQR outlier share per feature

```python
def iqr_outlier_share(s):
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return ((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).mean() * 100, iqr

rows = []
for col in CONTINUOUS:
    share, iqr = iqr_outlier_share(train_df[col])
    rows.append({"feature": col, "outlier_%": round(share, 2), "IQR": iqr,
                 "zero_%": round((train_df[col] == 0).mean() * 100, 1)})

outliers = pd.DataFrame(rows).sort_values("outlier_%", ascending=False).reset_index(drop=True)
display(outliers.head(15))
print(f"\nFeatures with IQR = 0 (more than 75% of values identical): "
      f"{(outliers['IQR'] == 0).sum()} of {len(outliers)}")
```

### Cell 32 — [Code] Are outliers errors or attacks?

```python
q1, q3 = train_df["src_bytes"].quantile([0.25, 0.75])
is_out = train_df["src_bytes"] > q3 + 1.5 * (q3 - q1)

out_vs_all = pd.DataFrame({
    "share_among_outliers_%": train_df.loc[is_out, "attack_class"].value_counts(normalize=True) * 100,
    "share_in_full_train_%":  train_df["attack_class"].value_counts(normalize=True) * 100,
}).reindex(CLASSES).round(2)

print(f"src_bytes IQR outliers: {is_out.sum():,} records ({is_out.mean() * 100:.1f}%)")
display(out_vs_all)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, col in zip(axes, HEAVY):
    sns.boxplot(x=train_df["attack_class"], y=np.log1p(train_df[col]), order=CLASSES,
                hue=train_df["attack_class"], palette=CLASS_COLORS, legend=False, ax=ax, fliersize=1)
    ax.set_title(f"log1p({col}) by class")
    ax.set_xlabel("")
plt.tight_layout()
plt.show()
```

### Cell 33 — [Markdown]

```markdown
## 2.8 Correlation among features
```

### Cell 34 — [Code] Correlation heatmap

```python
corr_cols = [c for c in NUMERICAL if train_df[c].nunique() > 1]     # a constant column has undefined correlation
corr = train_df[corr_cols].corr(method="pearson")

mask = np.triu(np.ones_like(corr, dtype=bool))
fig, ax = plt.subplots(figsize=(16, 13))
sns.heatmap(corr, mask=mask, cmap="coolwarm", vmin=-1, vmax=1, center=0, square=True,
            linewidths=0.3, cbar_kws={"shrink": 0.6}, ax=ax)
ax.set_title("Pearson correlation between numerical features (train)")
plt.tight_layout()
plt.show()
```

### Cell 35 — [Code] Highly correlated pairs

```python
pairs = (corr.where(np.triu(np.ones_like(corr, dtype=bool), k=1))
             .stack()
             .rename("r")
             .reset_index()
             .rename(columns={"level_0": "feature_1", "level_1": "feature_2"}))
pairs["|r|"] = pairs["r"].abs()

high_corr = pairs[pairs["|r|"] > 0.9].sort_values("|r|", ascending=False).reset_index(drop=True)
print(f"Feature pairs with |r| > 0.9: {len(high_corr)}")
high_corr.round(3)
```

### Cell 36 — [Markdown]

```markdown
## 2.9 Relationship between features and the target
```

### Cell 37 — [Code] Feature-class correlation (one-vs-rest)

```python
y_onehot   = pd.get_dummies(train_df["attack_class"])[CLASSES].astype(float)
class_corr = pd.DataFrame({cls: train_df[corr_cols].corrwith(y_onehot[cls]) for cls in CLASSES})
top        = class_corr.abs().max(axis=1).sort_values(ascending=False).head(20).index

fig, ax = plt.subplots(figsize=(8, 9))
sns.heatmap(class_corr.loc[top], annot=True, fmt=".2f", cmap="coolwarm", center=0, vmin=-1, vmax=1, ax=ax)
ax.set_title("Correlation of each feature with each class (one-vs-rest, train)\nTop 20 features")
plt.tight_layout()
plt.show()
```

### Cell 38 — [Code] Class profile heatmap

```python
RATE_COLS = [c for c in NUMERICAL if c.endswith("_rate")] + ["logged_in", "is_guest_login", "root_shell"]
profile   = train_df.groupby("attack_class")[RATE_COLS].mean().loc[CLASSES]

fig, ax = plt.subplots(figsize=(16, 5.5))
sns.heatmap(profile, annot=True, fmt=".2f", cmap="viridis", vmin=0, vmax=1, ax=ax, annot_kws={"fontsize": 9})
ax.set_title("Class profile: mean of each rate / flag feature per class (train)")
ax.set_ylabel("")
plt.xticks(rotation=60, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()
```

### Cell 39 — [Code] Traffic features by class

```python
fig, axes = plt.subplots(2, 4, figsize=(17, 8))
for ax, col in zip(axes.ravel(), SHOW):
    sns.boxplot(x=train_df["attack_class"], y=train_df[col], order=CLASSES,
                hue=train_df["attack_class"], palette=CLASS_COLORS, legend=False, showfliers=False, ax=ax)
    ax.set_title(col)
    ax.set_xlabel("")
plt.suptitle("Traffic features by class (train, outlier points hidden)", y=1.01)
plt.tight_layout()
plt.show()
```

### Cell 40 — [Markdown]

```markdown
## 2.10 Train vs test distribution shift
```

### Cell 41 — [Code]

```python
for cls in ["R2L", "U2R"]:
    comp = pd.DataFrame({
        "train": train_df.loc[train_df["attack_class"] == cls, "label"].value_counts(),
        "test":  test_df.loc[test_df["attack_class"] == cls, "label"].value_counts(),
    }).fillna(0).astype(int)
    comp["train_%"] = (comp["train"] / comp["train"].sum() * 100).round(1)
    comp["test_%"]  = (comp["test"] / comp["test"].sum() * 100).round(1)
    print(f"\n{cls} - attack types inside the class (train vs test):")
    display(comp.sort_values("test", ascending=False))

CHECK = ["src_bytes", "dst_host_srv_count", "count"]
shift = pd.DataFrame({
    "train_median": train_df.groupby("attack_class")[CHECK].median().stack(),
    "test_median":  test_df.groupby("attack_class")[CHECK].median().stack(),
})
print("\nMedian of key features per class, train vs test:")
display(shift.loc[CLASSES])
```

### Cell 42 — [Markdown] Step 2 observations

```markdown
**Observations**

**1. Structure**
- 41 input features: 3 categorical (`object`) and 38 numerical (23 `int64`, 15 `float64`). The training set uses about 74 MB in memory.

**2. Data quality**
- **No missing or infinite values** in either file, so no imputation is needed.
- **0 exact duplicate records.** NSL-KDD's authors removed the KDD'99 duplicates by design (Tavallaee et al., 2009).
- 16 training rows repeat another row's 41 feature values, and **7 feature vectors carry conflicting class labels**.
  This is a tiny amount of unavoidable label noise.
- 658 training feature vectors also occur in KDDTest+. The official split is published that way, and we keep it
  unchanged so our results stay comparable with other studies.

**3. Constant and near-constant features**
- `num_outbound_cmds` is **always 0**: it carries no information and will be dropped.
- 9 features have more than 99.5% of rows sharing one value (`is_host_login`, `urgent`, `land`, `num_shells`,
  `su_attempted`, `num_failed_logins`, `root_shell`, `num_file_creations`, `num_access_files`). Some of them are
  exactly the **rare-attack indicators** (e.g. `root_shell` for U2R, `num_failed_logins` for password guessing), so
  they are **not dropped on variance alone**. Step 4 decides using relevance to the target.

**4. Class imbalance**
- Train is extremely imbalanced: **Normal : U2R = 1,295 : 1**. U2R is 0.04% and R2L is 0.79% of train.
- A model that never predicts U2R loses almost no accuracy, so we will use **macro-F1** and per-class recall,
  plus class weighting or resampling.

**5. Categorical attributes are strong signals**
- `flag = S0` (connection attempt with no reply) is **98.5% DoS**, almost all `neptune` SYN floods.
  `RSTR` (90%) and `SH` (98%) are mostly Probe.
- `icmp` traffic is 84% attacks (Probe 50%, DoS 34%), while `udp` is 83% Normal.
- 9 of the top 20 services are more than 95% one class (e.g. `domain_u` 99.9% Normal, `Z39_50`/`courier`/`uucp`
  about 98% DoS). `service` (70 levels) is highly informative and will be **one-hot encoded**.

**6. Distributions**
- 24 of 32 continuous features are skewed (|skew| > 1), and **13 are extremely skewed (|skew| > 10)**.
  `src_bytes` and `dst_bytes` reach about 1.3 × 10⁹ while their medians are 44 and 0.
- `log1p` turns the byte and duration features into usable, roughly bell-shaped ranges.
- Rate features are **bimodal** (piled at 0 and 1), and `dst_host_count` is capped at 255 (58.8% of rows).

**7. Outliers**
- 16 of 32 continuous features have **IQR = 0** (more than 75% identical values). There, the IQR rule flags every
  non-zero value as an "outlier", so it is **not a reliable criterion for this data**.
- Outliers carry signal: among `src_bytes` outliers, R2L is **3.03%** against 0.79% overall (about 4× over-represented).
- **Decision:** do **not delete** outliers. Instead, compress them with `log1p` and scaling, so extreme values cannot
  dominate the SVM's distance-based kernel.

**8. Redundancy**
- **13 feature pairs have |r| > 0.9.** Examples: `num_compromised`–`num_root` (0.999), the four `serror` rates
  (0.98–0.99), and the four `rerror` rates (0.92–0.99).
- Redundant features count the same signal twice in the RBF kernel's distance. They will be reduced in Step 4.

**9. Feature–target relationships**
- **DoS:** high `serror_rate` family (r ≈ +0.79), high `count` (+0.62), low `same_srv_rate` (−0.81).
- **Normal:** high `same_srv_rate` (+0.75), `dst_host_srv_count` (+0.72), `logged_in` (+0.69).
- **Probe:** `dst_host_diff_srv_rate` (+0.54), `dst_host_same_src_port_rate` (+0.52), plus the `rerror` rates
  (scans hit closed ports).
- **R2L:** `hot` (+0.34) and `is_guest_login` (+0.28; mean 0.31 in R2L against about 0 elsewhere).
- **U2R:** no linear correlation above 0.03, because the class is too small. But the class profile shows
  `root_shell` has a **mean of 0.50 in U2R and about 0 elsewhere**. Rare classes need non-linear models
  and class weighting.

**10. Distribution shift (the main difficulty)**
- **R2L changes composition completely:** `warezclient` is **89.4%** of train R2L but has **0** test rows. Test R2L is
  mostly `guess_passwd` (42.7%, only 53 train rows) and `warezmaster` (32.7%, only 20 train rows).
  **23.8%** of test R2L comes from attack types never seen in training.
- 44.8% of test U2R records (`ps`, `xterm`, `sqlattack`) are unseen types.
- R2L's median `src_bytes` falls from 334 to 48, and its median `dst_host_srv_count` rises from 35 to 98.
- **R2L and U2R recall will be the bottleneck**, and this explains why 5-class KDDTest+ accuracy is far below the
  ~99% reported on random splits.

**Implications for the next steps**

| Finding | Action |
|---|---|
| Constant `num_outbound_cmds` | Drop it (Step 4) |
| Extreme skew in byte and count features | `log1p` transform (Step 3) |
| SVM is distance-based, and features have very different ranges | Scaling fitted on train only (Step 3) |
| Nominal `protocol_type`, `service`, `flag` | One-hot encoding (Step 3) |
| Outliers are informative | Keep them; transform instead of removing (Step 3) |
| 13 highly correlated pairs | Redundancy reduction (Step 4) |
| 1,295 : 1 imbalance, rare R2L/U2R | `class_weight`, macro-F1, per-class recall (Steps 7–8) |
```

### Step 2 — Expected output

| Cell | What you should see |
|---|---|
| 13 | 44 columns (41 features + `label`, `difficulty`, `attack_class`), all 125,973 non-null |
| 17 | `Total missing values - train: 0 \| test: 0`, infinite values `0` |
| 18 | Duplicates `0`, duplicated features `16`, conflicting labels `7`, train/test overlap `658` |
| 20 | Constant: `['num_outbound_cmds']`; 9 near-constant features |
| 22 | Imbalance ratio **1,295 : 1** |
| 25 | 9 services with >95% one class |
| 27 | `|skew| > 1`: **24 of 32**; `|skew| > 10`: **13** |
| 31 | IQR = 0 for **16 of 32** features |
| 32 | `src_bytes` outliers **13,840 (11.0%)**; R2L 3.03% of outliers vs 0.79% overall |
| 35 | **13** pairs with \|r\| > 0.9 |
| 41 | `warezclient` 890 train / 0 test; `guess_passwd` 53 train / 1,231 test |

Cells 22–39 also draw charts. Cell 34 (the 38 × 38 heatmap) takes a few seconds; the whole step runs in about 15 seconds.

---

## Step 3 — Data Preprocessing

> Every transformer is **fitted on KDDTrain+ only** and then applied to KDDTest+. Preprocessing choices are compared
> on a validation split of KDDTrain+ (3.7), never on KDDTest+.

### Cell 43 — [Markdown] Step heading

```markdown
## Step 3 — Data Preprocessing
```

### Cell 44 — [Markdown]

```markdown
## 3.1 Handling missing values
```

### Cell 45 — [Code]

```python
n_missing_train = int(train_df[FEATURES].isna().sum().sum())
n_missing_test  = int(test_df[FEATURES].isna().sum().sum())

print(f"Missing values - train: {n_missing_train} | test: {n_missing_test}")
if n_missing_train == 0 and n_missing_test == 0:
    print("Decision: no imputation needed.")
```

### Cell 46 — [Markdown]

```markdown
## 3.2 Handling duplicate and conflicting records
```

### Cell 47 — [Code]

```python
dup_mask   = train_df.duplicated(subset=FEATURES, keep=False)
dup_groups = (train_df[dup_mask]
              .groupby(FEATURES, sort=False)["label"]
              .agg(lambda s: " / ".join(sorted(s))))

print(f"Rows involved in duplicated feature vectors: {dup_mask.sum()} "
      f"({dup_mask.mean() * 100:.3f}% of train)")
display(dup_groups.value_counts().rename("n_groups").to_frame())
```

### Cell 48 — [Markdown]

```markdown
## 3.3 Encoding the target variable
```

### Cell 49 — [Code]

```python
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}       # Normal=0, DoS=1, Probe=2, R2L=3, U2R=4

X_train = train_df[FEATURES].copy()
X_test  = test_df[FEATURES].copy()
y_train = train_df["attack_class"].map(CLASS_TO_ID).to_numpy()
y_test  = test_df["attack_class"].map(CLASS_TO_ID).to_numpy()

print("Class -> id:", CLASS_TO_ID)
print(f"X_train {X_train.shape} | X_test {X_test.shape}")
print("y_train counts:", dict(zip(CLASSES, np.bincount(y_train))))
print("y_test  counts:", dict(zip(CLASSES, np.bincount(y_test))))
```

### Cell 50 — [Markdown]

```markdown
## 3.4 Encoding categorical variables
```

### Cell 51 — [Code] Label encoding vs one-hot encoding

```python
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

demo = pd.DataFrame({"protocol_type": ["icmp", "tcp", "udp"]})
demo["label_encoded"] = OrdinalEncoder().fit_transform(demo[["protocol_type"]]).astype(int).ravel()
ohe_demo = OneHotEncoder(sparse_output=False).fit(demo[["protocol_type"]])
demo[list(ohe_demo.get_feature_names_out())] = ohe_demo.transform(demo[["protocol_type"]]).astype(int)
display(demo)

le  = demo["label_encoded"].to_numpy()
ohe = demo[ohe_demo.get_feature_names_out()].to_numpy()
for a, b in [(0, 1), (0, 2), (1, 2)]:
    print(f"distance {demo.protocol_type[a]:>4s} <-> {demo.protocol_type[b]:<4s} | "
          f"label-encoded: {abs(le[a] - le[b])} | one-hot: {np.linalg.norm(ohe[a] - ohe[b]):.3f}")
```

### Cell 52 — [Code] One-hot encoder fitted on train

```python
ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(X_train[CATEGORICAL])

for col, cats in zip(CATEGORICAL, ohe.categories_):
    print(f"{col:14s} -> {len(cats):2d} binary columns")
print(f"Total one-hot columns: {sum(len(c) for c in ohe.categories_)}")
```

### Cell 53 — [Markdown]

```markdown
## 3.5 Handling outliers and skewness: log1p transformation
```

### Cell 54 — [Code]

```python
# heavy-tailed, non-negative counts/bytes: not a rate (already 0-1), not binary, and right-skewed
LOG_COLS = [c for c in CONTINUOUS
            if not c.endswith("_rate") and X_train[c].nunique() > 2 and X_train[c].skew() > 1]

skew_compare = pd.DataFrame({
    "skew_raw":   X_train[LOG_COLS].skew(),
    "skew_log1p": np.log1p(X_train[LOG_COLS]).skew(),
    "max_raw":    X_train[LOG_COLS].max(),
    "max_log1p":  np.log1p(X_train[LOG_COLS]).max(),
}).round(2)

print(f"log1p is applied to {len(LOG_COLS)} features")
skew_compare
```

### Cell 55 — [Code]

```python
fig, ax = plt.subplots(figsize=(14, 4.5))
skew_compare[["skew_raw", "skew_log1p"]].plot(kind="bar", ax=ax, color=["#C44E52", "#55A868"], width=0.8)
ax.set_yscale("symlog")
ax.axhline(0, c="black", lw=0.8)
ax.set_title("Skewness before and after log1p (train)")
ax.set_ylabel("skewness (symlog)")
plt.xticks(rotation=60, ha="right")
plt.tight_layout()
plt.show()
```

### Cell 56 — [Markdown]

```markdown
## 3.6 Feature scaling
```

### Cell 57 — [Code] Comparing scalers on the training data

```python
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler

X_num_log = X_train[NUMERICAL].copy()
X_num_log[LOG_COLS] = np.log1p(X_num_log[LOG_COLS])

options = {
    "Robust, raw (base paper)": (RobustScaler(), X_train[NUMERICAL]),
    "Robust + log1p":           (RobustScaler(), X_num_log),
    "Standard + log1p":         (StandardScaler(), X_num_log),
    "MinMax + log1p":           (MinMaxScaler(), X_num_log),
}

rows, max_abs = [], {}
for name, (scaler, data) in options.items():
    Z = pd.DataFrame(scaler.fit_transform(data), columns=NUMERICAL)
    max_abs[name] = Z.abs().max()
    rows.append({
        "scaling": name,
        "max |value|": round(Z.abs().max().max(), 1),
        "feature with max": Z.abs().max().idxmax(),
        "features with max |value| > 10": int((Z.abs().max() > 10).sum()),
    })
display(pd.DataFrame(rows))

iqr_zero = int((RobustScaler().fit(X_num_log).scale_ == 1).sum())
print(f"RobustScaler: {iqr_zero} of {len(NUMERICAL)} features have IQR = 0, so they are left unscaled.")
print(f"StandardScaler: is_host_login (1 in {len(X_train):,} rows) becomes "
      f"{StandardScaler().fit_transform(X_train[['is_host_login']]).max():.0f} for that row.")
```

### Cell 58 — [Code]

```python
fig, ax = plt.subplots(figsize=(18, 5))
pd.DataFrame(max_abs).plot(kind="bar", ax=ax, width=0.85,
                           color=["#C44E52", "#DD8452", "#4C72B0", "#55A868"])
ax.set_yscale("log")
ax.axhline(1, c="black", lw=0.8, ls="--")
ax.set_title("Largest absolute value of each feature after scaling (train, log scale)")
ax.set_ylabel("max |value| (log)")
plt.xticks(rotation=75, ha="right")
plt.tight_layout()
plt.show()
```

### Cell 59 — [Markdown]

```markdown
## 3.7 Validating the preprocessing choices
```

### Cell 60 — [Code] Reusable preprocessing builder

```python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

def build_preprocessor(numeric_cols, categorical_cols, log_cols=None, scaler="standard"):
    """log1p on heavy-tailed columns -> scaling of all numeric columns -> one-hot of categorical columns."""
    make_scaler = {
        "standard": StandardScaler,
        "robust":   RobustScaler,
        "minmax":   lambda: MinMaxScaler(clip=True),
    }[scaler]
    log_cols   = [c for c in (log_cols or []) if c in numeric_cols]
    plain_cols = [c for c in numeric_cols if c not in log_cols]
    return ColumnTransformer([
        ("log", Pipeline([("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                          ("scale", make_scaler())]), log_cols),
        ("num", make_scaler(), plain_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
    ], remainder="drop", verbose_feature_names_out=False)
```

### Cell 61 — [Code] Same RBF-SVM, five preprocessing options (takes about 5 minutes)

```python
import time
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

# Temporary hold-out split of KDDTrain+ (Step 5 explains splitting). KDDTest+ is NOT used here.
idx_fit, idx_val = train_test_split(np.arange(len(X_train)), test_size=0.2,
                                    stratify=y_train, random_state=SEED)

def small_fit_sample(seed, n_major=10_000):
    """All R2L/U2R rows + a stratified sample of Normal/DoS/Probe (an SVM on 100k rows is too slow here)."""
    rare  = idx_fit[np.isin(y_train[idx_fit], [CLASS_TO_ID["R2L"], CLASS_TO_ID["U2R"]])]
    major = idx_fit[~np.isin(idx_fit, rare)]
    major = train_test_split(major, train_size=n_major, stratify=y_train[major], random_state=seed)[0]
    return np.concatenate([major, rare])

paper_style = ColumnTransformer([
    ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL),
    ("num", RobustScaler(), NUMERICAL),
])
VARIANTS = {
    "Base paper: label encoding + Robust": paper_style,
    "One-hot + Standard (no log1p)":       build_preprocessor(NUMERICAL, CATEGORICAL, None,     "standard"),
    "One-hot + log1p + Robust":            build_preprocessor(NUMERICAL, CATEGORICAL, LOG_COLS, "robust"),
    "One-hot + log1p + MinMax":            build_preprocessor(NUMERICAL, CATEGORICAL, LOG_COLS, "minmax"),
    "One-hot + log1p + Standard":          build_preprocessor(NUMERICAL, CATEGORICAL, LOG_COLS, "standard"),
}

results = []
t0 = time.time()
for seed in [0, 1, 2]:                               # 3 different training samples -> measures the noise
    idx_small = small_fit_sample(seed)
    for name, prep in VARIANTS.items():
        for gamma in ["scale", 0.1]:                 # two gammas so no option loses only because of gamma
            model = Pipeline([("prep", prep), ("svm", SVC(kernel="rbf", C=10, gamma=gamma, cache_size=1000))])
            model.fit(X_train.iloc[idx_small], y_train[idx_small])
            pred = model.predict(X_train.iloc[idx_val])
            results.append({"preprocessing": name, "gamma": str(gamma), "seed": seed,
                            "val_accuracy": accuracy_score(y_train[idx_val], pred) * 100,
                            "val_macro_F1": f1_score(y_train[idx_val], pred, average="macro")})
    print(f"sample {seed} done ({time.time() - t0:.0f}s)", flush=True)

summary = (pd.DataFrame(results)
           .groupby(["preprocessing", "gamma"])
           .agg(acc_mean=("val_accuracy", "mean"), f1_mean=("val_macro_F1", "mean"), f1_std=("val_macro_F1", "std"))
           .reset_index())
prep_results = (summary.sort_values("f1_mean", ascending=False)
                .drop_duplicates("preprocessing")    # best gamma per preprocessing option
                .reset_index(drop=True)
                .round({"acc_mean": 2, "f1_mean": 4, "f1_std": 4}))
prep_results
```

### Cell 62 — [Markdown]

```markdown
## 3.8 Final preprocessing pipeline
```

### Cell 63 — [Code] Fit on KDDTrain+ only, transform both sets

```python
SCALER = "standard"          # winner of the validation comparison in 3.7
print("Best option in 3.7:", prep_results.loc[0, "preprocessing"])

preprocessor = build_preprocessor(NUMERICAL, CATEGORICAL, LOG_COLS, scaler=SCALER)
preprocessor.fit(X_train)                       # fitted on KDDTrain+ ONLY

Z_train = preprocessor.transform(X_train)
Z_test  = preprocessor.transform(X_test)        # test is only transformed, never fitted
FEATURE_NAMES_OUT = preprocessor.get_feature_names_out()

print(f"Z_train {Z_train.shape} | Z_test {Z_test.shape}")
print(f"Columns: {len(LOG_COLS)} log1p + scaled, {len(NUMERICAL) - len(LOG_COLS)} scaled, "
      f"{Z_train.shape[1] - len(NUMERICAL)} one-hot = {Z_train.shape[1]}")
print(f"NaN after preprocessing - train: {np.isnan(Z_train).sum()} | test: {np.isnan(Z_test).sum()}")
```

### Cell 64 — [Code] Proof that the test set did not influence preprocessing

```python
n_num = len(NUMERICAL)
check = pd.DataFrame({
    "train_mean": Z_train[:, :n_num].mean(axis=0),
    "train_std":  Z_train[:, :n_num].std(axis=0),
    "test_mean":  Z_test[:, :n_num].mean(axis=0),
    "test_std":   Z_test[:, :n_num].std(axis=0),
}, index=FEATURE_NAMES_OUT[:n_num]).round(3)

print("Train columns are exactly mean 0 / std 1 because the scaler learned them from train.")
print("Test columns are not, because the test set never influenced the scaler:")
check.loc[["src_bytes", "dst_bytes", "count", "same_srv_rate", "dst_host_srv_count", "serror_rate"]]
```

### Cell 65 — [Markdown] Step 3 observations

```markdown
**Observations**
**1. Missing values**
- No missing values in either set, so no imputation is needed. If deployment data ever had gaps, a `SimpleImputer`
  would be added *inside* the pipeline so it is fitted on training data only.

**2. Duplicate and conflicting records**
- 31 training rows (0.025%) share their 41 feature values with another row, in 15 groups.
- 8 groups are different Probe attack names (`ipsweep` / `nmap` / `portsweep`), so they map to the **same** 5-class
  label: no conflict.
- 7 groups conflict at class level (`land`/`normal` ×4, `normal`/`pod`, `normal`/`satan`, `normal`/`rootkit`).
- **Decision: keep all rows.** The amount is negligible, removing them would delete one of only 52 U2R rows
  (`rootkit`), and using the official files unchanged keeps our results comparable with other studies.

**3. Target encoding**
- Classes are mapped to ids Normal=0, DoS=1, Probe=2, R2L=3, U2R=4. These ids are just names: the multi-class SVM
  treats them as unordered categories (one-vs-one voting).

**4. Categorical encoding: one-hot instead of the paper's label encoding**
- Label encoding invents an order: it makes `icmp`–`udp` (distance 2) twice as far apart as `icmp`–`tcp` (distance 1).
  The RBF kernel works on distances, so this fake geometry changes which connections look similar.
- One-hot puts every pair of categories at the same distance (√2). It creates 3 + 70 + 11 = **84 binary columns**.
  `handle_unknown="ignore"` safely handles a category never seen in training.
- Hsu, Chang & Lin's practical guide to SVM classification (the LIBSVM authors) recommends exactly this:
  represent an m-category attribute with m binary features.

**5. Outliers and skewness: `log1p` instead of deletion**
- `log1p(x) = log(1 + x)` is applied to **15** heavy-tailed count and byte features. It handles 0 safely, and all
  of these values are ≥ 0.
- `src_bytes` skew 190.7 → **0.31** (max 1.38 × 10⁹ → 21.1), `dst_bytes` 290.1 → **0.49**, `count` 1.51 → **0.12**.
- Outliers are **kept**, because Step 2 showed they carry attack signal. `log1p` compresses them instead of deleting them.
- For rare-event counts (`urgent`, `wrong_fragment`, `su_attempted`, `num_shells`) the skew hardly changes. Their
  skew comes from rarity (almost all zeros), not from huge magnitudes. That is fine: the problem `log1p` solves is
  extreme magnitudes.

**6. Feature scaling: why it matters for an SVM**
- The RBF kernel is K(x, x′) = exp(−γ‖x − x′‖²). Without scaling, a feature ranging up to 10⁹ dominates
  ‖x − x′‖ and every other feature is ignored.
- **Base paper (RobustScaler on raw data):** values reach **5,000,000** (`src_bytes`). In addition, **26 of 38**
  features have IQR = 0, so RobustScaler leaves them unscaled (it divides by 1).
- **MinMax + log1p:** bounded in [0, 1].
- **Standard + log1p:** mostly in a small range, but rare 0/1 indicators become large (`is_host_login` → 355).

**7. Validation evidence (3.7). Same RBF-SVM (C = 10), best of two gammas, mean of 3 training samples**

| Preprocessing | Val accuracy | Val macro-F1 |
|---|---|---|
| **One-hot + log1p + Standard (chosen)** | 99.52% | **0.907 ± 0.020** |
| One-hot + log1p + Robust | 99.37% | 0.873 ± 0.008 |
| One-hot + log1p + MinMax | 99.16% | 0.868 ± 0.010 |
| One-hot + Standard (no log1p) | 99.00% | 0.845 ± 0.010 |
| Base paper: label encoding + Robust | 98.02% | 0.811 ± 0.007 |

- Our preprocessing beats the paper's recipe by about **+0.10 macro-F1**. `log1p` alone adds about **+0.06**.
- Accuracy hardly differs (98–99.5%). The differences show up only in **macro-F1**, which is driven by the rare
  R2L/U2R classes. This confirms macro-F1 as our decision metric.
- **Why Standard beats MinMax here (likely explanation):** standardisation enlarges the rare indicator features
  (`root_shell`, `num_file_creations`, `num_failed_logins`, `is_guest_login`), and those are exactly the R2L/U2R
  signals. In the kernel distance they then count heavily.
- **Caveat:** Standard's lead over MinMax is about 2 standard deviations. That is solid but not overwhelming.
  C and γ are tuned properly in Step 7.
- All of these decisions use a validation split of KDDTrain+. **KDDTest+ was not used.**

**8. Final pipeline (3.8)**
- `ColumnTransformer`: [`log1p` → StandardScaler] on 15 columns, StandardScaler on 23 columns, one-hot on 3 columns
  → **122 model inputs**.
- It is fitted on **KDDTrain+ only**. The proof: train columns are exactly mean 0 / std 1, while test columns are not
  (e.g. `serror_rate` test mean −0.41, which reflects the train/test shift found in Step 2).
- During model training (Step 7) this preprocessor sits **inside** a scikit-learn `Pipeline`. Cross-validation
  therefore re-fits it on each training fold, and no validation fold leaks into the scaling.

**Summary of preprocessing decisions**

| Technique | Applied to | Why |
|---|---|---|
| No imputation | – | 0 missing values |
| Keep duplicates/conflicts | 31 rows | Negligible; protects rare U2R rows; keeps the official benchmark unchanged |
| One-hot encoding | `protocol_type`, `service`, `flag` | Nominal categories; no fake order or distances for the RBF kernel |
| `log1p` | 15 heavy-tailed counts/bytes | Compresses outliers instead of deleting informative attack records |
| StandardScaler | all 38 numeric | Equalises feature influence in the RBF distance; best validation macro-F1 |
| Fit on train only, inside a Pipeline | everything | Prevents test-set and cross-validation leakage |

**Reference:** Hsu, C.-W., Chang, C.-C., & Lin, C.-J. *A Practical Guide to Support Vector Classification.*
Department of Computer Science, National Taiwan University (LIBSVM project).
```

### Step 3 — Expected output

| Cell | What you should see |
|---|---|
| 45 | `Missing values - train: 0 \| test: 0` |
| 47 | 31 rows in 15 groups (7 groups with conflicting classes) |
| 49 | `X_train (125973, 41) \| X_test (22544, 41)` |
| 51 | Label-encoded distances 1 / 2 / 1; one-hot distances all 1.414 |
| 52 | 3 + 70 + 11 = **84** one-hot columns |
| 54 | `log1p` applied to **15** features; `src_bytes` skew 190.67 → 0.31 |
| 57 | Max \|value\|: Robust raw 4,999,869 · Robust + log1p 50 · Standard + log1p 354.9 · MinMax + log1p 1.0; 26 of 38 features with IQR = 0 |
| 61 | Best: **One-hot + log1p + Standard, macro-F1 0.9071**; base paper 0.8108. Takes about **4–5 minutes** |
| 63 | `Z_train (125973, 122) \| Z_test (22544, 122)`, 0 NaN |
| 64 | Train mean 0.0 / std 1.0; test differs (e.g. `serror_rate` mean −0.407) |

---

## Step 4 — Feature Selection and Feature Derivation

> Covers the project requirement **Feature Derivation**. Mutual information, correlation and cross-validation all
> use KDDTrain+ only.

### Cell 66 — [Markdown] Step heading

```markdown
## Step 4 — Feature Selection and Feature Derivation
```

### Cell 67 — [Markdown]

```markdown
## 4.1 Feature derivation: creating new features
```

### Cell 68 — [Code] Derived features (row-wise, so they cannot leak information between sets)

```python
SERROR_GROUP  = ["serror_rate", "srv_serror_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate"]
RERROR_GROUP  = ["rerror_rate", "srv_rerror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate"]
CONTENT_GROUP = ["hot", "num_failed_logins", "num_compromised", "root_shell", "su_attempted",
                 "num_file_creations", "num_shells", "num_access_files"]

def add_derived_features(df):
    """Each new feature uses only the values of the same row, so it is computed identically for train and test."""
    out = df.copy()
    out["total_bytes"]        = out["src_bytes"] + out["dst_bytes"]                              # traffic volume
    out["src_dst_log_ratio"]  = np.log1p(out["src_bytes"]) - np.log1p(out["dst_bytes"])          # transfer direction
    out["zero_payload"]       = ((out["src_bytes"] == 0) & (out["dst_bytes"] == 0)).astype(int)  # no data at all
    out["serror_mean"]        = out[SERROR_GROUP].mean(axis=1)                                   # SYN-error evidence
    out["rerror_mean"]        = out[RERROR_GROUP].mean(axis=1)                                   # REJ-error evidence
    out["content_activity"]   = out[CONTENT_GROUP].sum(axis=1)                                   # suspicious host actions
    out["srv_host_ratio_100"] = out["dst_host_srv_count"] / (out["dst_host_count"] + 1)          # same-service vs same-host (100 conn)
    out["srv_host_ratio_2s"]  = out["srv_count"] / (out["count"] + 1)                            # same-service vs same-host (2 s)
    return out

DERIVED     = ["total_bytes", "src_dst_log_ratio", "zero_payload", "serror_mean", "rerror_mean",
               "content_activity", "srv_host_ratio_100", "srv_host_ratio_2s"]
DERIVED_LOG = ["total_bytes", "content_activity"]          # heavy-tailed counts -> log1p, like Step 3

X_train_fe = add_derived_features(X_train)
X_test_fe  = add_derived_features(X_test)
print(f"X_train_fe {X_train_fe.shape} | X_test_fe {X_test_fe.shape}  (41 original + {len(DERIVED)} derived)")
```

### Cell 69 — [Code] What the derived features look like per class

```python
derived_profile = (X_train_fe.assign(attack_class=train_df["attack_class"].values)
                   .groupby("attack_class")[DERIVED].median()
                   .loc[CLASSES])
derived_profile.round(3)
```

### Cell 70 — [Code]

```python
fig, axes = plt.subplots(2, 4, figsize=(17, 8))
for ax, col in zip(axes.ravel(), DERIVED):
    values = np.log1p(X_train_fe[col]) if col in DERIVED_LOG else X_train_fe[col]
    sns.boxplot(x=train_df["attack_class"], y=values, order=CLASSES, hue=train_df["attack_class"],
                palette=CLASS_COLORS, legend=False, showfliers=False, ax=ax)
    ax.set_title(f"log1p({col})" if col in DERIVED_LOG else col)
    ax.set_xlabel("")
    ax.set_ylabel("")
plt.suptitle("Derived features by class (train, outlier points hidden)", y=1.01)
plt.tight_layout()
plt.show()
```

### Cell 71 — [Markdown]

```markdown
## 4.2 Relevance to the target: mutual information
```

### Cell 72 — [Code] Mutual information between each feature and the class

```python
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split

ALL_NUMERIC = NUMERICAL + DERIVED
CANDIDATES  = ALL_NUMERIC + CATEGORICAL

# MI sample from KDDTrain+: every R2L/U2R row + 30,000 stratified others (full data takes much longer)
rare_idx  = np.where(np.isin(y_train, [CLASS_TO_ID["R2L"], CLASS_TO_ID["U2R"]]))[0]
major_idx = np.setdiff1d(np.arange(len(y_train)), rare_idx)
major_idx = train_test_split(major_idx, train_size=30_000, stratify=y_train[major_idx], random_state=SEED)[0]
mi_idx    = np.concatenate([major_idx, rare_idx])

X_mi = X_train_fe.iloc[mi_idx][CANDIDATES].copy()
for c in CATEGORICAL:
    X_mi[c] = X_mi[c].astype("category").cat.codes        # MI needs numbers; these columns are flagged discrete
discrete = [c in CATEGORICAL or c in BINARY or c == "zero_payload" for c in CANDIDATES]

mi = pd.Series(mutual_info_classif(X_mi, y_train[mi_idx], discrete_features=discrete, random_state=SEED),
               index=CANDIDATES).sort_values(ascending=False)
print(f"MI computed on {len(mi_idx):,} training rows")
mi.round(4).to_frame("mutual_information")
```

### Cell 73 — [Code]

```python
colors = ["#DD8452" if c in DERIVED else "#55A868" if c in CATEGORICAL else "#4C72B0" for c in mi.index]

fig, ax = plt.subplots(figsize=(16, 5))
ax.bar(mi.index, mi.values, color=colors)
ax.set_title("Mutual information with the 5-class target (train) - orange: derived, green: categorical, blue: original")
ax.set_ylabel("mutual information (nats)")
plt.xticks(rotation=80, ha="right")
plt.tight_layout()
plt.show()

print("Rank of each derived feature (out of", len(mi), "):",
      {c: int(mi.index.get_loc(c)) + 1 for c in DERIVED})
```

### Cell 74 — [Markdown]

```markdown
## 4.3 Irrelevant features: constant and near-zero information
```

### Cell 75 — [Code]

```python
MI_THRESHOLD = 0.001
low_mi = mi[mi < MI_THRESHOLD].index.tolist()

irrelevant = pd.DataFrame({
    "mutual_information": mi[low_mi].round(5),
    "non_zero_rows":      [int((X_train_fe[c] != 0).sum()) for c in low_mi],
    "aggregated_into":    ["content_activity" if c in CONTENT_GROUP else "-" for c in low_mi],
})
print(f"Features with MI < {MI_THRESHOLD}: {len(low_mi)}")
irrelevant
```

### Cell 76 — [Markdown]

```markdown
## 4.4 Redundant features: correlation groups and VIF
```

### Cell 77 — [Code] Groups of near-duplicate features (|r| > 0.95)

```python
CORR_THRESHOLD = 0.95

# correlation on the values the model actually sees (log1p applied to heavy-tailed columns)
model_view = X_train_fe[ALL_NUMERIC].copy()
for c in LOG_COLS + DERIVED_LOG:
    model_view[c] = np.log1p(model_view[c])
model_view = model_view.loc[:, model_view.std() > 0]

corr_fe = model_view.corr().abs()
upper   = corr_fe.where(np.triu(np.ones_like(corr_fe, dtype=bool), k=1)).stack()
strong  = upper[upper > CORR_THRESHOLD]

# merge overlapping pairs into groups (connected components)
groups = []
for a, b in strong.index:
    hit = [g for g in groups if a in g or b in g]
    groups = [g for g in groups if g not in hit] + [set([a, b]).union(*hit)]

redundant, rows = [], []
for g in groups:
    keep = max(g, key=lambda c: mi[c])                    # keep the most informative member
    drop = sorted(g - {keep}, key=lambda c: -mi[c])
    redundant += drop
    rows.append({"group": ", ".join(sorted(g, key=lambda c: -mi[c])), "keep": keep, "drop": ", ".join(drop)})

print(f"{len(groups)} groups of features with |r| > {CORR_THRESHOLD}; {len(redundant)} redundant features")
pd.DataFrame(rows)
```

### Cell 78 — [Code] The base paper's method: Variance Inflation Factor (VIF)

```python
def vif_table(df):
    """VIF_j = 1 / (1 - R_j^2) = j-th diagonal element of the inverse correlation matrix."""
    inv = np.linalg.pinv(np.corrcoef(df.to_numpy(), rowvar=False))
    return pd.Series(np.diag(inv), index=df.columns)

def vif_reduce(df, threshold=10.0):
    keep, removed = list(df.columns), []
    while True:
        vif = vif_table(df[keep])
        if vif.max() < threshold:
            return keep, removed
        removed.append((vif.idxmax(), round(vif.max(), 1)))
        keep.remove(vif.idxmax())

raw_view = model_view[[c for c in NUMERICAL if c in model_view.columns]]
vif_before = vif_table(raw_view).sort_values(ascending=False)
VIF_KEEP, vif_removed = vif_reduce(raw_view)

print(f"Features with VIF > 10 before reduction: {(vif_before > 10).sum()}")
print(f"Paper-style VIF reduction removes {len(vif_removed)} features (one at a time, largest VIF first):")
pd.DataFrame(vif_removed, columns=["removed_feature", "VIF_when_removed"])
```

### Cell 79 — [Markdown]

```markdown
## 4.5 Comparing feature subsets with cross-validation
```

### Cell 80 — [Code] Candidate feature sets

```python
def numeric_without(cols, exclude):
    return [c for c in cols if c not in exclude]

SELECTED_RAW = numeric_without(NUMERICAL, set(low_mi) | set(redundant) | {c for c in NUMERICAL if X_train[c].nunique() == 1})
SELECTED     = numeric_without(ALL_NUMERIC, set(low_mi) | set(redundant) | {c for c in ALL_NUMERIC if X_train_fe[c].nunique() == 1})

FEATURE_SETS = {
    "A. All 41 original":                 NUMERICAL,
    "B. All 41 + 8 derived":              ALL_NUMERIC,
    "C. Selected, original only":         SELECTED_RAW,
    "D. Selected, original + derived":    SELECTED,
    "E. Base paper: VIF < 10":            VIF_KEEP,
}
for name, cols in FEATURE_SETS.items():
    print(f"{name:34s} {len(cols):2d} numeric + {len(CATEGORICAL)} categorical")
```

### Cell 81 — [Code] 5-fold cross-validation on KDDTrain+ (takes about 2 minutes)

```python
import time
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import f1_score, recall_score

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_rows, t0 = [], time.time()
for fold, (tr_idx, va_idx) in enumerate(skf.split(X_train_fe, y_train)):
    # every rare row of the training folds + 10,000 stratified others (SVM training time grows ~quadratically)
    rare  = tr_idx[np.isin(y_train[tr_idx], [CLASS_TO_ID["R2L"], CLASS_TO_ID["U2R"]])]
    major = tr_idx[~np.isin(tr_idx, rare)]
    major = train_test_split(major, train_size=10_000, stratify=y_train[major], random_state=fold)[0]
    fit_idx = np.concatenate([major, rare])

    for name, cols in FEATURE_SETS.items():
        model = Pipeline([
            ("prep", build_preprocessor(cols, CATEGORICAL, LOG_COLS + DERIVED_LOG, scaler="standard")),
            ("svm",  SVC(kernel="rbf", C=10, gamma="scale", cache_size=1000)),
        ])
        model.fit(X_train_fe.iloc[fit_idx], y_train[fit_idx])
        pred   = model.predict(X_train_fe.iloc[va_idx])
        recall = recall_score(y_train[va_idx], pred, average=None, labels=range(len(CLASSES)))
        cv_rows.append({"feature_set": name, "fold": fold, "n_inputs": len(cols) + len(CATEGORICAL),
                        "macro_F1": f1_score(y_train[va_idx], pred, average="macro"),
                        "R2L_recall": recall[CLASS_TO_ID["R2L"]], "U2R_recall": recall[CLASS_TO_ID["U2R"]]})
    print(f"fold {fold} done ({time.time() - t0:.0f}s)", flush=True)

fs_results = (pd.DataFrame(cv_rows)
              .groupby("feature_set", sort=False)
              .agg(n_inputs=("n_inputs", "first"),
                   macro_F1_mean=("macro_F1", "mean"), macro_F1_std=("macro_F1", "std"),
                   R2L_recall=("R2L_recall", "mean"), U2R_recall=("U2R_recall", "mean"))
              .round(4))
fs_results
```

### Cell 82 — [Code]

```python
fig, ax = plt.subplots(figsize=(11, 4.5))
order = fs_results.index
ax.barh(order, fs_results["macro_F1_mean"], xerr=fs_results["macro_F1_std"], capsize=4,
        color=["#55A868" if n.startswith("D") else "#8C8C8C" for n in order])
for i, (m, n) in enumerate(zip(fs_results["macro_F1_mean"], fs_results["n_inputs"])):
    ax.text(m + 0.06, i, f"{m:.3f}  ({n} inputs)", va="center", fontsize=9)
ax.invert_yaxis()
ax.set_xlim(0.6, 1.05)
ax.set_xlabel("5-fold CV macro-F1 (mean ± std)")
ax.set_title("Feature sets compared with the same RBF-SVM (KDDTrain+ cross-validation)")
plt.tight_layout()
plt.show()
```

### Cell 83 — [Markdown]

```markdown
## 4.6 Final feature set
```

### Cell 84 — [Code]

```python
FINAL_NUMERIC     = SELECTED
FINAL_CATEGORICAL = CATEGORICAL
FINAL_LOG         = [c for c in LOG_COLS + DERIVED_LOG if c in FINAL_NUMERIC]
FINAL_FEATURES    = FINAL_NUMERIC + FINAL_CATEGORICAL

dropped = sorted(set(NUMERICAL) - set(FINAL_NUMERIC))
added   = [c for c in FINAL_NUMERIC if c in DERIVED]
print(f"Final feature set: {len(FINAL_NUMERIC)} numeric + {len(FINAL_CATEGORICAL)} categorical "
      f"= {len(FINAL_FEATURES)} features (was 41)")
print(f"  removed ({len(dropped)}): {dropped}")
print(f"  derived and kept ({len(added)}): {added}")

final_preprocessor = build_preprocessor(FINAL_NUMERIC, FINAL_CATEGORICAL, FINAL_LOG, scaler="standard")
final_preprocessor.fit(X_train_fe)            # KDDTrain+ only
print(f"Model input width after one-hot: {final_preprocessor.transform(X_train_fe.head(1)).shape[1]} columns "
      f"(was {Z_train.shape[1]} in Step 3)")
```

### Cell 85 — [Markdown] Step 4 observations

```markdown
**Observations**
**1. Feature derivation: 8 new features from domain knowledge**

| Derived feature | Formula | What it captures | Class signal (train medians) |
|---|---|---|---|
| `total_bytes` | src + dst bytes | Volume of the connection | DoS 0, Probe 1, U2R 4,446 |
| `src_dst_log_ratio` | log1p(src) − log1p(dst) | Direction of transfer: upload > 0, download < 0 | R2L **+5.81** (uploads, e.g. `warez*`) vs Normal −0.85 |
| `zero_payload` | src = 0 and dst = 0 | No data exchanged at all | DoS **1** (SYN floods), others 0 |
| `serror_mean` | mean of the 4 SYN-error rates | One summary of SYN-flood evidence | DoS **1.0**, others 0 |
| `rerror_mean` | mean of the 4 REJ-error rates | Rejected connections (scanning closed ports) | Probe highest (0.14) |
| `content_activity` | sum of 8 content counters | Suspicious actions on the host (failed logins, root shell, file creation, …) | U2R **4**, all others 0 |
| `srv_host_ratio_100` | dst_host_srv_count / (dst_host_count + 1) | Same-service vs same-host connections (last 100) | Normal ≈ 1, DoS 0.05, Probe 0.02 |
| `srv_host_ratio_2s` | srv_count / (count + 1) | Same comparison over the last 2 seconds | Normal 0.92, DoS 0.07 |

- All derived features are **row-wise** formulas with no fitted parameters, so they are computed identically for
  train and test and cannot leak information.
- `src_dst_log_ratio` uses log1p before subtracting, so a zero byte count never causes a division by zero.
- The two ratio features can exceed 1, because the numerator and denominator count different connection sets.

**2. Relevance (mutual information, MI)**
- MI measures how much knowing a feature reduces uncertainty about the class. It captures **non-linear** and
  **multi-class** relationships, which Pearson correlation (Step 2) misses.
- Derived features rank **#1 (`total_bytes`), #3 (`src_dst_log_ratio`), #5, #6** out of 49.
  `content_activity` (MI 0.062) is more informative than **any** of its 8 individual counters (largest: `hot`, 0.056).
  Aggregating rare evidence creates a denser signal.

**3. Irrelevant features (MI < 0.001):** `land`, `num_outbound_cmds`, `su_attempted`, `urgent`, `is_host_login`.
- They are non-zero in only 0 to 80 of 125,973 rows, too rare for the SVM to learn a pattern from.
- `su_attempted` is not lost: it is already included in `content_activity`.

**4. Redundant features (|r| > 0.95), keeping the most informative member of each group**
- `total_bytes` replaces `src_bytes`. `serror_mean` replaces the 4 `serror` rates. `rerror_mean` replaces the 4
  `rerror` rates. That removes **9** redundant features.
- **Why not the base paper's VIF alone?** VIF ignores the target. It removed 7 features, including `same_srv_rate`
  and `dst_host_same_srv_rate`, which are among the strongest Normal-vs-DoS signals (MI 0.47 and 0.41; r = +0.75 with
  Normal in Step 2). Our rule removes duplicates *but chooses which one to keep by relevance*.

**5. Cross-validated comparison (same RBF-SVM, 5 folds of KDDTrain+)**

| Feature set | Inputs | CV macro-F1 | U2R recall |
|---|---|---|---|
| A. All 41 original | 41 | 0.886 ± 0.049 | 0.63 |
| B. All 41 + 8 derived | 49 | 0.885 ± 0.049 | 0.63 |
| C. Selected, original only | 27 | 0.875 ± 0.043 | **0.57** |
| **D. Selected, original + derived (chosen)** | **35** | **0.885 ± 0.046** | **0.63** |
| E. Base paper: VIF < 10 | 33 | 0.877 ± 0.049 | 0.61 |

- **D matches A with 6 fewer inputs.** The difference (0.0008) is far smaller than the fold-to-fold spread (±0.05).
- **Why the derived features matter:** selecting from the original features alone (C) loses U2R recall
  (0.63 → 0.57). Adding the derived features (D) recovers it, because they keep the information of the features
  they replace.
- **Honest note:** neither derivation nor selection raises CV macro-F1 by itself. The RBF kernel can already build
  non-linear combinations of the raw inputs. The gain is a **smaller, less redundant and more interpretable** input
  space at the same performance, which also makes the SVM faster to train and tune in Step 7.
- MI was computed on training rows that are also used in this CV, a mild selection bias. It is negligible here
  because MI only removed features that are almost always zero.

**6. Final feature set: 35 features (32 numeric + 3 categorical) → 116 model inputs after one-hot**

How the selected features influence predictions, by class:
- **DoS:** `zero_payload`, `serror_mean`, high `count`, low `srv_host_ratio_2s`, `flag = S0`.
- **Probe:** `rerror_mean`, `diff_srv_rate`, `dst_host_diff_srv_rate`, `dst_host_same_src_port_rate`.
- **R2L:** `src_dst_log_ratio` (uploads), `total_bytes`, `is_guest_login`, `hot`, `service` (e.g. ftp).
- **U2R:** `content_activity`, `root_shell`, `num_file_creations`, `total_bytes`, `duration`.
- **Normal:** `same_srv_rate`, `logged_in`, `dst_host_srv_count`, `srv_host_ratio_100`.

Step 10 will check these expectations against what the trained model actually uses (permutation importance).
```

### Step 4 — Expected output

| Cell | What you should see |
|---|---|
| 68 | `X_train_fe (125973, 49) \| X_test_fe (22544, 49)` |
| 69 | e.g. DoS `zero_payload` 1.0 and `serror_mean` 1.0; U2R `content_activity` 4.0 |
| 72 | MI on 31,047 rows; `total_bytes` first (0.7877) |
| 73 | Derived ranks: `total_bytes` 1, `src_dst_log_ratio` 3, `srv_host_ratio_2s` 5, `srv_host_ratio_100` 6 |
| 75 | 5 features with MI < 0.001 |
| 77 | 3 groups, 9 redundant features (keep `total_bytes`, `serror_mean`, `rerror_mean`) |
| 78 | 10 features with VIF > 10; VIF reduction removes 7 |
| 80 | A 38 · B 46 · C 24 · D 32 · E 30 numeric features |
| 81 | A 0.8860 · B 0.8852 · C 0.8750 · **D 0.8852** · E 0.8768 macro-F1. Takes about **1–2 minutes** |
| 84 | 32 numeric + 3 categorical = **35 features**; **116** model inputs (was 122) |

---

## Step 5 — Dataset Splitting

> The official KDDTrain+ / KDDTest+ split is kept. A stratified validation split and cross-validation folds are
> carved out of KDDTrain+ only.

### Cell 86 — [Markdown] Step heading

```markdown
## Step 5 — Dataset Splitting
```

### Cell 87 — [Markdown]

```markdown
## 5.1 The official train / test split (no re-splitting)
```

### Cell 88 — [Code]

```python
n_tr, n_te = len(X_train_fe), len(X_test_fe)
print(f"KDDTrain+ : {n_tr:,} records ({n_tr / (n_tr + n_te) * 100:.1f}%)  -> used for learning and all decisions")
print(f"KDDTest+  : {n_te:,} records ({n_te / (n_tr + n_te) * 100:.1f}%)  -> used ONCE for the final evaluation")

split_mix = pd.DataFrame({
    "KDDTrain+_%": pd.Series(y_train).value_counts(normalize=True).sort_index().values * 100,
    "KDDTest+_%":  pd.Series(y_test).value_counts(normalize=True).sort_index().values * 100,
}, index=CLASSES).round(2)
split_mix
```

### Cell 89 — [Markdown]

```markdown
## 5.2 Training / validation split (stratified, fixed seed)
```

### Cell 90 — [Code]

```python
from sklearn.model_selection import train_test_split

VAL_SIZE = 0.20
TRAIN_IDX, VAL_IDX = train_test_split(np.arange(len(X_train_fe)), test_size=VAL_SIZE,
                                      stratify=y_train, random_state=SEED)

X_tr,  y_tr  = X_train_fe.iloc[TRAIN_IDX], y_train[TRAIN_IDX]
X_val, y_val = X_train_fe.iloc[VAL_IDX],   y_train[VAL_IDX]

counts = pd.DataFrame({
    "KDDTrain+ (all)":  np.bincount(y_train, minlength=5),
    "training part":    np.bincount(y_tr,    minlength=5),
    "validation part":  np.bincount(y_val,   minlength=5),
}, index=CLASSES)
shares = (counts / counts.sum() * 100).round(3).add_suffix(" %")

print(f"Training part: {len(TRAIN_IDX):,} rows | Validation part: {len(VAL_IDX):,} rows "
      f"({1 - VAL_SIZE:.0%} / {VAL_SIZE:.0%} of KDDTrain+)")
pd.concat([counts, shares], axis=1)
```

### Cell 91 — [Code] Why stratification matters for the rare classes

```python
rows = []
for seed in range(10):
    _, v_random = train_test_split(np.arange(len(y_train)), test_size=VAL_SIZE, random_state=seed)
    _, v_strat  = train_test_split(np.arange(len(y_train)), test_size=VAL_SIZE, random_state=seed, stratify=y_train)
    rows.append({"seed": seed,
                 "U2R in val (random)":     int((y_train[v_random] == CLASS_TO_ID["U2R"]).sum()),
                 "U2R in val (stratified)": int((y_train[v_strat]  == CLASS_TO_ID["U2R"]).sum())})
strat_demo = pd.DataFrame(rows).set_index("seed")
print(f"Expected U2R rows in a 20% validation set: {52 * VAL_SIZE:.1f}")
print(f"Random split     -> between {strat_demo.iloc[:, 0].min()} and {strat_demo.iloc[:, 0].max()} U2R rows")
print(f"Stratified split -> between {strat_demo.iloc[:, 1].min()} and {strat_demo.iloc[:, 1].max()} U2R rows")
strat_demo.T
```

### Cell 92 — [Markdown]

```markdown
## 5.3 Cross-validation folds for tuning
```

### Cell 93 — [Code]

```python
from sklearn.model_selection import StratifiedKFold

N_FOLDS  = 5
CV_FOLDS = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

fold_rows = []
for fold, (f_tr, f_va) in enumerate(CV_FOLDS.split(X_tr, y_tr)):
    fold_rows.append({"fold": fold, "train_rows": len(f_tr), "val_rows": len(f_va),
                      **{f"{c} in val": int((y_tr[f_va] == i).sum()) for i, c in enumerate(CLASSES)}})
print(f"{N_FOLDS}-fold stratified CV on the training part ({len(y_tr):,} rows)")
pd.DataFrame(fold_rows).set_index("fold")
```

### Cell 94 — [Markdown]

```markdown
## 5.4 Training subsample for the SVM
```

### Cell 95 — [Code] SVM training time grows faster than the data

```python
import time
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

timing = []
for n in [2_500, 5_000, 10_000, 20_000, 40_000, 80_000]:
    idx_n = train_test_split(np.arange(len(y_tr)), train_size=n, stratify=y_tr, random_state=SEED)[0]
    model = Pipeline([("prep", build_preprocessor(FINAL_NUMERIC, FINAL_CATEGORICAL, FINAL_LOG)),
                      ("svm",  SVC(kernel="rbf", C=10, gamma="scale", cache_size=1000))])
    t = time.time()
    model.fit(X_tr.iloc[idx_n], y_tr[idx_n])
    timing.append({"rows": n, "fit_seconds": round(time.time() - t, 2)})
timing = pd.DataFrame(timing)
timing["x previous"] = (timing["fit_seconds"] / timing["fit_seconds"].shift()).round(1)

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(timing["rows"], timing["fit_seconds"], "o-", color="#C44E52")
ax.set_xlabel("training rows")
ax.set_ylabel("fit time (s)")
ax.set_title("RBF-SVM training time vs number of rows")
plt.tight_layout()
plt.show()
timing
```

### Cell 96 — [Code] Sampling function: keep every rare row, sample the abundant classes

```python
RARE_CLASSES = [CLASS_TO_ID["R2L"], CLASS_TO_ID["U2R"]]

def svm_fit_sample(idx, y, n_major, seed=SEED):
    """Return positions in idx: ALL R2L/U2R rows + a stratified sample of n_major Normal/DoS/Probe rows."""
    idx   = np.asarray(idx)
    rare  = idx[np.isin(y[idx], RARE_CLASSES)]
    major = idx[~np.isin(y[idx], RARE_CLASSES)]
    if n_major < len(major):
        major = train_test_split(major, train_size=n_major, stratify=y[major], random_state=seed)[0]
    return np.concatenate([major, rare])

demo_idx = svm_fit_sample(np.arange(len(y_tr)), y_tr, n_major=20_000)
demo = pd.DataFrame({
    "training part":   np.bincount(y_tr,           minlength=5),
    "SVM sample":      np.bincount(y_tr[demo_idx], minlength=5),
}, index=CLASSES)
demo["kept_%"] = (demo["SVM sample"] / demo["training part"] * 100).round(1)
print(f"Example with n_major = 20,000 -> {len(demo_idx):,} rows "
      f"({len(demo_idx) / len(y_tr) * 100:.1f}% of the training part)")
demo
```

### Cell 97 — [Markdown]

```markdown
## 5.5 Leakage checks
```

### Cell 98 — [Code]

```python
checks = {
    "training and validation parts share no rows":
        len(np.intersect1d(TRAIN_IDX, VAL_IDX)) == 0,
    "training + validation = all of KDDTrain+":
        len(TRAIN_IDX) + len(VAL_IDX) == len(X_train_fe),
    "KDDTest+ is a separate file, never merged into training data":
        len(X_test_fe) == len(test_df) and len(X_train_fe) == len(train_df),
    "derived features are row-wise (same formula for every row, nothing learned)":
        np.allclose(add_derived_features(X_test.head(100))[DERIVED], X_test_fe.head(100)[DERIVED]),
    "Step 4 preprocessor was fitted on exactly the 125,973 KDDTrain+ rows":
        final_preprocessor.named_transformers_["num"].n_samples_seen_ == len(X_train_fe),
}
for name, ok in checks.items():
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
assert all(checks.values()), "a leakage check failed"
```

### Cell 99 — [Markdown] Step 5 observations

```markdown
**Observations**
**1. No re-splitting of the official files**
- KDDTrain+ (125,973 rows, 84.8%) and KDDTest+ (22,544 rows, 15.2%) are the split published by the dataset authors.
  We keep it, so our results are comparable with other studies.
- The test set is intentionally harder. Its class mix differs (R2L is 0.79% of train but 12.80% of test), and 17 of
  its attack types never appear in training. A random re-split would hide this and inflate the score, which is how
  random-split studies such as the base paper report ~99%.
- **KDDTest+ is used exactly once, in Step 8.** Every decision before that is made on data from KDDTrain+.

**2. Training / validation split: 80 / 20, stratified, seed 42**

| Set | Rows | Role |
|---|---|---|
| Training part | 100,778 | Fit models |
| Validation part | 25,195 | Compare models and settings |
| 5-fold CV (inside the training part) | about 80,600 train / 20,150 val per fold | Hyperparameter tuning with mean ± std |
| KDDTest+ | 22,544 | Final, one-time evaluation |

- **Why 80/20?** It leaves most of the data for learning, and the validation part still holds 199 R2L and 10 U2R
  rows, enough to measure rare-class performance.
- **Why stratified?** The class shares in both parts match the full KDDTrain+ to 3 decimal places.
- **Why a fixed seed (42)?** Re-running the notebook gives the same split and therefore the same numbers.

**3. Stratification matters for the rare classes**
- Over 10 random seeds, a **plain random** 20% split put anywhere from **8 to 18** U2R rows into validation (10.4 expected).
  A **stratified** split always put exactly **10**.
- With so few U2R rows, an unlucky split would distort every rare-class metric.

**4. 5-fold stratified cross-validation**
- The training part is cut into 5 folds. Each fold is used once as validation while the other 4 train the model,
  so every training row is validated exactly once.
- Each validation fold holds about 159 R2L and 8–9 U2R rows. One fold is a noisy measurement, but the average over
  5 folds is far more stable. That is why Step 7 tunes with CV and reports mean ± std.

**5. SVM training cost and the subsampling strategy**
- Measured RBF-SVM fit time grows about **3× every time the data doubles** (2.7× to 3.8×), i.e. faster than the
  data grows. 80,000 rows take about 15.6 s per fit.
- One fit on the full training part is affordable. But hyperparameter tuning needs many fits: e.g. 16 settings × 5
  folds = 80 fits, which would take over 20 minutes on 80k rows but about 2 minutes on a 20k sample.
- **Strategy:** tune on `svm_fit_sample` (every R2L/U2R row plus a stratified sample of Normal/DoS/Probe), then train
  the **final** model on the full training part.
- The rare classes are never subsampled: with only 42 U2R training rows, every one of them matters.

**6. Leakage checks: all passed**
- The training and validation parts share no rows, and together they make up all of KDDTrain+.
- KDDTest+ was never merged into the training data.
- The derived features are row-wise formulas (nothing is learned from data).
- The Step 4 preprocessor saw exactly the 125,973 KDDTrain+ rows.
- In Step 7 every preprocessor sits inside a `Pipeline`, so cross-validation re-fits the scaling on each training
  fold only.
```

### Step 5 — Expected output

| Cell | What you should see |
|---|---|
| 88 | KDDTrain+ 125,973 (84.8%) · KDDTest+ 22,544 (15.2%); R2L 0.79% vs 12.80% |
| 90 | Training part **100,778** · validation part **25,195**; U2R 42 / 10, R2L 796 / 199 |
| 91 | Random split: 8–18 U2R rows in validation; stratified: always 10 |
| 93 | 5 folds of about 80,622 / 20,156 rows; 8–9 U2R per validation fold |
| 95 | Fit time about 3× per doubling; about 15–16 s at 80,000 rows. Takes about **25 seconds** |
| 96 | `n_major = 20,000` → 20,838 rows; R2L and U2R kept 100% |
| 98 | 5 × `[PASS]` |

---

## Step 6 — Selection of Machine Learning Algorithms

> SVM-only: four SVM variants are selected. The 2-D plots use synthetic toy data to show the concepts; the real
> comparison is in Step 7.

### Cell 100 — [Markdown] Step heading

```markdown
## Step 6 — Selection of Machine Learning Algorithms
```

### Cell 101 — [Markdown]

```markdown
## 6.1 Candidate algorithms (SVM family)

| # | Algorithm | Role in this project |
|---|---|---|
| 1 | **Linear SVM** (`LinearSVC`) | Simple, fast baseline: can the classes be separated by straight hyperplanes? |
| 2 | **Kernel SVM** (`SVC`) with Linear / Polynomial / RBF / Sigmoid kernels | The base paper's kernel comparison, repeated for 5 classes on real data in 6.7 (Sigmoid is dropped there) |
| 3 | **Tuned, class-weighted RBF SVM** | Main model: non-linear boundaries, tuned C and γ, extra weight on rare classes |
| 4 | **Bagged RBF-SVM ensemble** (`BaggingClassifier`) | Ensemble technique: many SVMs on bootstrap samples, combined by voting |

All four are Support Vector Machines, so the comparison isolates the effect of the **boundary shape** (linear vs
kernel), **regularization and class weighting**, and **ensembling**, while the methodology stays SVM-only.

The demos in 6.2–6.4 use small **synthetic 2-D datasets** (`make_blobs`, `make_moons`) because 116-dimensional
network data cannot be drawn. They illustrate the concepts only. The real-data kernel comparison is in 6.7; the four models are trained in Step 7.
```

### Cell 102 — [Markdown]

```markdown
## 6.2 How an SVM works: maximum margin, support vectors and C
```

### Cell 103 — [Code] Plotting helper

```python
from sklearn.datasets import make_blobs, make_moons
from sklearn.svm import SVC, LinearSVC

def plot_svm(ax, model, X, y, title, show_margin=True):
    """Decision regions, the boundary (decision = 0), the margins (decision = +/-1) and the support vectors."""
    pad = 0.5
    xx, yy = np.meshgrid(np.linspace(X[:, 0].min() - pad, X[:, 0].max() + pad, 300),
                         np.linspace(X[:, 1].min() - pad, X[:, 1].max() + pad, 300))
    grid = np.c_[xx.ravel(), yy.ravel()]
    ax.contourf(xx, yy, model.predict(grid).reshape(xx.shape), alpha=0.18, cmap="coolwarm")
    if show_margin:
        ax.contour(xx, yy, model.decision_function(grid).reshape(xx.shape),
                   levels=[-1, 0, 1], linestyles=["--", "-", "--"], colors="k", linewidths=1)
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", s=14, edgecolors="none")
    if hasattr(model, "support_vectors_"):
        ax.scatter(*model.support_vectors_.T, s=55, facecolors="none", edgecolors="k", linewidths=0.8)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
```

### Cell 104 — [Code] Soft margin: the effect of C (toy data)

```python
X_toy, y_toy = make_blobs(n_samples=200, centers=2, cluster_std=1.6, random_state=6)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, C in zip(axes, [0.01, 1, 100]):
    m = SVC(kernel="linear", C=C).fit(X_toy, y_toy)
    margin = 2 / np.linalg.norm(m.coef_)
    plot_svm(ax, m, X_toy, y_toy,
             f"C = {C}: margin width {margin:.2f}, {len(m.support_)} support vectors, "
             f"train acc {m.score(X_toy, y_toy):.2f}")
plt.suptitle("Linear SVM on toy data: small C = wide margin (strong regularization), "
             "large C = narrow margin (fits training points)", y=1.02)
plt.tight_layout()
plt.show()
```

### Cell 105 — [Markdown]

```markdown
## 6.3 Kernels: from straight lines to curved boundaries
```

### Cell 106 — [Code] The four kernels of the base paper (toy data)

```python
X_moon, y_moon = make_moons(n_samples=300, noise=0.25, random_state=SEED)
X_moon = StandardScaler().fit_transform(X_moon)

KERNELS = {"linear": {}, "poly": {"degree": 3}, "rbf": {}, "sigmoid": {}}
fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))
for ax, (kernel, extra) in zip(axes, KERNELS.items()):
    m = SVC(kernel=kernel, C=1, gamma="scale", **extra).fit(X_moon, y_moon)
    plot_svm(ax, m, X_moon, y_moon, f"{kernel}: train acc {m.score(X_moon, y_moon):.2f}, "
                                    f"{len(m.support_)} SVs", show_margin=False)
plt.suptitle("Same data, same C: only the kernel changes the shape of the boundary", y=1.02)
plt.tight_layout()
plt.show()
```

### Cell 107 — [Markdown]

```markdown
## 6.4 The RBF width γ: underfitting vs overfitting
```

### Cell 108 — [Code] (toy data)

```python
Xm_tr, Xm_te, ym_tr, ym_te = train_test_split(X_moon, y_moon, test_size=0.3, stratify=y_moon, random_state=SEED)

fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))
for ax, gamma in zip(axes, [0.05, 1, 10, 200]):
    m = SVC(kernel="rbf", C=1, gamma=gamma).fit(Xm_tr, ym_tr)
    plot_svm(ax, m, Xm_tr, ym_tr, f"gamma = {gamma}: train {m.score(Xm_tr, ym_tr):.2f} | "
                                  f"unseen {m.score(Xm_te, ym_te):.2f}", show_margin=False)
plt.suptitle("RBF kernel K(x, x') = exp(-gamma * ||x - x'||^2): small gamma = smooth (may underfit), "
             "large gamma = wiggly (overfits)", y=1.02)
plt.tight_layout()
plt.show()
```

### Cell 109 — [Markdown]

```markdown
## 6.5 Multi-class strategy: one-vs-one vs one-vs-rest
```

### Cell 110 — [Code] Checked on real NSL-KDD rows

```python
k = len(CLASSES)
print(f"{k} classes -> one-vs-one: {k * (k - 1) // 2} binary SVMs | one-vs-rest: {k} binary SVMs")

demo_idx = svm_fit_sample(np.arange(len(y_tr)), y_tr, n_major=2_000)
demo_X   = final_preprocessor.transform(X_tr.iloc[demo_idx])
demo_y   = y_tr[demo_idx]

ovo = SVC(kernel="rbf", decision_function_shape="ovo").fit(demo_X, demo_y)
ovr = LinearSVC(C=1.0, max_iter=5000, random_state=SEED).fit(demo_X, demo_y)
print(f"SVC (libsvm)        : decision values per row = {ovo.decision_function(demo_X[:1]).shape[1]}  (one per class pair)")
print(f"LinearSVC (liblinear): weight matrix shape     = {ovr.coef_.shape}  (one hyperplane per class x {demo_X.shape[1]} inputs)")
```

### Cell 111 — [Markdown]

```markdown
## 6.6 Ensemble technique: bagging SVMs
```

### Cell 112 — [Code] Why bagging also makes SVMs cheaper (uses the Step 5 timings)

```python
slope, intercept = np.polyfit(np.log(timing["rows"]), np.log(timing["fit_seconds"]), 1)
print(f"Measured: SVM fit time ~ rows^{slope:.2f}  (from the Step 5 timing table)")

N = len(y_tr)
single = np.exp(intercept) * N ** slope
print(f"\nOne SVM on all {N:,} training rows: ~{single:.0f} s (estimated)")
for n_models, frac in [(5, 0.2), (10, 0.1), (20, 0.05)]:
    total = n_models * np.exp(intercept) * (frac * N) ** slope
    print(f"{n_models:2d} SVMs, each on {frac:.0%} of the rows: ~{total:5.1f} s in total "
          f"({single / total:.1f}x cheaper), and they can run in parallel")
```

### Cell 113 — [Markdown]

```markdown
## 6.7 The four kernels on real NSL-KDD data: why Sigmoid is dropped
```

### Cell 114 — [Code] Same data for every kernel, each with its own small grid (takes about 4 minutes)

```python
import time
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, recall_score

# one training sample for all kernels: every R2L/U2R row + 20,000 stratified others (from the training part only)
k_fit_idx = svm_fit_sample(np.arange(len(y_tr)), y_tr, n_major=20_000)
k_prep    = build_preprocessor(FINAL_NUMERIC, FINAL_CATEGORICAL, FINAL_LOG).fit(X_tr.iloc[k_fit_idx])
Zk_fit, yk_fit = k_prep.transform(X_tr.iloc[k_fit_idx]), y_tr[k_fit_idx]
Zk_val         = k_prep.transform(X_val)
print(f"kernel comparison: fit on {Zk_fit.shape[0]:,} rows, evaluate on the {Zk_val.shape[0]:,}-row validation part")

KERNEL_GRID = {
    "linear":  [dict(C=C) for C in [0.1, 1, 10]],
    "poly":    [dict(C=C, degree=d, gamma="scale", coef0=1) for d in [2, 3] for C in [1, 10]],
    "rbf":     [dict(C=C, gamma=g) for C in [1, 10, 100] for g in ["scale", 0.01, 0.1]],
    "sigmoid": [dict(C=C, gamma=g, coef0=0) for C in [0.1, 1, 10] for g in ["scale", 0.001]],
}

kernel_rows = []
for kernel, grid in KERNEL_GRID.items():
    for params in grid:
        t = time.time()
        m = SVC(kernel=kernel, cache_size=2000, **params).fit(Zk_fit, yk_fit)
        pred = m.predict(Zk_val)
        rec  = recall_score(y_val, pred, average=None, labels=range(len(CLASSES)))
        kernel_rows.append({"kernel": kernel, "params": str(params),
                            "val_accuracy_%": accuracy_score(y_val, pred) * 100,
                            "val_macro_F1":   f1_score(y_val, pred, average="macro"),
                            "R2L_recall": rec[CLASS_TO_ID["R2L"]], "U2R_recall": rec[CLASS_TO_ID["U2R"]],
                            "support_vectors": len(m.support_), "fit_seconds": time.time() - t})
    print(f"{kernel:8s} done", flush=True)

kernel_results = pd.DataFrame(kernel_rows)
kernel_best = (kernel_results.sort_values("val_macro_F1", ascending=False)
               .drop_duplicates("kernel").reset_index(drop=True))
kernel_best.round(4)
```

### Cell 115 — [Code]

```python
KERNEL_COLORS = {"linear": "#4C72B0", "poly": "#DD8452", "rbf": "#55A868", "sigmoid": "#C44E52"}
order = list(KERNEL_GRID)

fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
for i, k in enumerate(order):
    sub = kernel_results[kernel_results["kernel"] == k]
    axes[0].scatter(np.full(len(sub), i) + np.linspace(-0.15, 0.15, len(sub)), sub["val_macro_F1"],
                    color=KERNEL_COLORS[k], s=45)
axes[0].set_xticks(range(len(order)), order)
axes[0].set_ylabel("validation macro-F1")
axes[0].set_title("Every setting tried (one dot per setting)")

best_sorted = kernel_best.set_index("kernel").loc[order]
axes[1].bar(order, best_sorted["U2R_recall"], color=[KERNEL_COLORS[k] for k in order])
axes[1].set_ylim(0, 1)
axes[1].set_title("U2R recall of each kernel's best setting")

mean_time = kernel_results.groupby("kernel")["fit_seconds"].mean().loc[order]
axes[2].bar(order, mean_time, color=[KERNEL_COLORS[k] for k in order])
axes[2].set_ylabel("seconds")
axes[2].set_title("Average fit time per setting")
plt.tight_layout()
plt.show()
```

### Cell 116 — [Code] Is each kernel a valid (positive semi-definite) kernel on this data?

```python
from sklearn.metrics.pairwise import linear_kernel, polynomial_kernel, rbf_kernel, sigmoid_kernel

rng = np.random.default_rng(SEED)
S = Zk_fit[rng.choice(len(Zk_fit), 1500, replace=False)]
gamma_scale = 1 / (S.shape[1] * Zk_fit.var())            # what gamma="scale" means

KERNEL_MATRICES = {
    "linear":                          linear_kernel(S),
    "poly (degree 3, coef0 1)":        polynomial_kernel(S, degree=3, gamma=gamma_scale, coef0=1),
    "rbf (gamma 0.01)":                rbf_kernel(S, gamma=0.01),
    "sigmoid (gamma scale, coef0 0)":  sigmoid_kernel(S, gamma=gamma_scale, coef0=0),
    "sigmoid (gamma 0.001, coef0 0)":  sigmoid_kernel(S, gamma=0.001, coef0=0),
}
psd_rows = []
for name, K in KERNEL_MATRICES.items():
    eig = np.linalg.eigvalsh(K)
    neg = eig[eig < -1e-8 * eig.max()]
    psd_rows.append({"kernel": name, "smallest_eigenvalue": eig.min(), "largest_eigenvalue": eig.max(),
                     "negative_eigenvalues": len(neg),
                     "negative_share_of_total_|eig|_%": np.abs(neg).sum() / np.abs(eig).sum() * 100})
pd.DataFrame(psd_rows).round(4)
```

### Cell 117 — [Markdown] Why the Sigmoid kernel is dropped

```markdown
### Why the Sigmoid kernel is dropped

**Results on real data (6.7): same training sample (20,838 rows), same validation part (25,195 rows)**

| Kernel | Best setting | Val macro-F1 | Range over its settings | U2R recall | Support vectors | Avg fit time |
|---|---|---|---|---|---|---|
| **RBF** | C = 10, γ = 0.01 | **0.943** | 0.850 – 0.943 | 0.8 | 862 | 6.0 s |
| Polynomial | degree 3, C = 1, coef0 = 1 | 0.914 | 0.892 – 0.914 | 0.9 | 712 | 2.5 s |
| Linear | C = 0.1 | 0.872 | 0.858 – 0.872 | 0.7 | 1,199 | 3.6 s |
| Sigmoid | C = 10, γ = 0.001 | 0.747 | **0.536 – 0.747** | **0.4** | **2,189** | **20.2 s** |

**Compared with the earlier 4-kernel trainings**

| Kernel | Base-paper replication (binary, random split) | Old 5-class model (val macro-F1) | This notebook (val macro-F1) |
|---|---|---|---|
| Linear | 94.84% | 0.870 (chosen then; 75.31% on KDDTest+) | 0.872 |
| Polynomial | 46.54% | 0.838 | 0.914 |
| RBF | 94.45% (98.56% tuned) | 0.781 | **0.943** |
| Sigmoid | 69.28% | 0.553 | 0.747 |

Sigmoid is the weakest kernel in **all three** trainings.

**Five reasons for dropping it**
1. **Worst accuracy.** Its *best* setting (0.747) is below the *worst* setting of every other kernel (lowest: RBF at 0.850).
2. **Most unstable.** Its macro-F1 swings by 0.21 across settings, against 0.09 for RBF and about 0.02 for linear and
   polynomial. Results depend heavily on luck in choosing γ.
3. **Fails the rare classes.** It catches only 4 of 10 U2R validation rows, against 8 for RBF and 9 for polynomial.
   Rare attacks are the whole point of a 5-class model.
4. **Not a valid kernel on this data (6.7 eigenvalue check).** A valid (Mercer) kernel must give a positive
   semi-definite kernel matrix, meaning no negative eigenvalues. On 1,500 real rows, linear, polynomial and RBF had
   **0** negative eigenvalues. Sigmoid had **661** (γ = scale) and **335** even at its best γ. With such a kernel the
   SVM's optimisation problem is no longer convex, so the solver is not guaranteed to find the true maximum-margin
   solution. This explains reasons 1–3.
5. **Slowest and heaviest.** About 3.4× slower to train than RBF, and it needs 2.5× more support vectors, which also
   makes every prediction slower.

**Decision**
- **Sigmoid:** dropped.
- **RBF:** the main model, tuned in Step 7.
- **Linear:** kept as the simple baseline.
- **Polynomial:** second best (0.914, highest U2R recall). It is reported here, and RBF is preferred because it scored
  higher, has one width parameter (γ) instead of three (γ, degree, coef0), and is the standard default recommended by
  the LIBSVM guide.

**Reference:** Lin, H.-T. & Lin, C.-J. (2003). *A Study on Sigmoid Kernels for SVM and the Training of non-PSD Kernels
by SMO-type Methods.* Technical report, National Taiwan University.
```

### Cell 118 — [Markdown] Step 6 observations

```markdown
**Observations**
**1. How an SVM works (6.2)**
- An SVM separates two classes with the hyperplane that has the **largest margin**, i.e. the widest gap to the
  nearest points of each class. Only those nearest points, the **support vectors**, define the boundary. All other
  points could be removed without changing it.
- **Soft margin and C (regularization):** real data overlaps, so points may sit inside the margin at a cost.
  Training minimises ½‖w‖² + C·Σ(errors).
  - **Small C:** strong regularization, a wide margin and many support vectors (toy data: margin 3.65, 54 SVs).
  - **Large C:** weak regularization, a narrow margin that bends to fit every training point (margin 1.04, 13 SVs).
  - So C is the SVM's **regularization parameter**, and it will be tuned in Step 7.

**2. Kernels (6.3)**
- The **kernel trick** computes similarities as if the data had been mapped into a higher-dimensional space, where a
  straight hyperplane becomes a curved boundary in the original space. The mapping is never actually computed.
- On the same toy data and the same C: linear 0.86, polynomial 0.86, **RBF 0.91**, sigmoid 0.71 training accuracy.
- Sigmoid is not a valid (positive semi-definite) kernel for every γ, which makes it unstable. This matches the
  base paper's very different results for each kernel.

**3. RBF width γ (6.4)**
- γ controls how far one training point's influence reaches.

| γ | Train accuracy | Unseen accuracy | Diagnosis |
|---|---|---|---|
| 0.05 | 0.87 | 0.83 | Underfits (boundary too smooth) |
| 1 | 0.92 | 0.91 | Good |
| 10 | 0.97 | 0.93 | Good |
| 200 | 0.99 | **0.80** | Overfits (one "island" per point) |

- C and γ work together, so they must be **tuned jointly** with cross-validation (Step 7). This is why the
  LIBSVM guide recommends a grid search over both.

**4. Multi-class (6.5)**
- An SVM is a binary classifier.
- `SVC` (libsvm) trains **one-vs-one**: 10 SVMs, one per pair of classes, and the class with the most votes wins.
  Each pair model trains only on two classes' rows, which keeps the small R2L/U2R classes from being swamped.
- `LinearSVC` uses **one-vs-rest**: 5 hyperplanes (5 × 116 weights). Each weight shows how strongly an input pushes
  towards one class, which helps interpretation (Step 10).

**5. Ensemble: bagging (6.6)**
- **Bagging** (bootstrap aggregating) trains many SVMs, each on a random bootstrap sample, and combines their votes.
  Averaging many slightly different models reduces **variance**, so the result depends less on which rows happened
  to be sampled.
- Because SVM cost grows like rows^1.55 (measured), **10 SVMs on 10% each cost about 3.5× less** than one SVM on
  everything. Bagging therefore lets the SVM learn from *all* the training data at an affordable cost.

**6. The four selected algorithms**

| Algorithm | Working principle | Why it suits NSL-KDD | Assumptions / limitations |
|---|---|---|---|
| **Linear SVM** (`LinearSVC`) | Max-margin hyperplane per class (one-vs-rest), hinge loss + L2 (or L1) penalty | 116 scaled inputs; very fast on 100k rows; weights are interpretable | Assumes roughly linear class boundaries; Step 2 showed bimodal, non-linear patterns |
| **Kernel SVM**, 4 kernels (`SVC`) | Same max-margin idea in a kernel-induced feature space | Repeats the base paper's kernel comparison, now for 5 classes | Poly/sigmoid are sensitive to scaling and parameters; cost ~ rows^1.55; **Sigmoid dropped (6.7)** |
| **Tuned, class-weighted RBF SVM** | RBF kernel; C and γ tuned by CV; `class_weight` raises the error cost of rare classes | Non-linear boundaries + 1,295 : 1 imbalance + the need for good R2L/U2R recall | Needs scaled inputs (done in Step 3); C and γ must be tuned; no native probabilities (Platt scaling needed) |
| **Bagged RBF-SVM ensemble** | Many RBF-SVMs on bootstrap samples, majority vote | Uses all training rows at lower cost; reduces variance | More models to store; harder to interpret; does not fix bias or the train/test shift |

**7. Kernel comparison on real data (6.7)**
- Best validation macro-F1: **RBF 0.943**, polynomial 0.914, linear 0.872, sigmoid 0.747.
- Sigmoid is dropped: it is the least accurate, least stable and slowest kernel, it catches the fewest U2R rows,
  and its kernel matrix is not positive semi-definite on this data (see the explanation cell in 6.7).

**Shared assumptions of all SVMs, and how we meet them**
- **Features on comparable scales** → log1p + StandardScaler (Step 3).
- **Numeric inputs** → one-hot encoding (Step 3).
- **Training rows representative of test rows** → only partly true here: KDDTest+ contains 17 unseen attack types
  (Step 2). No algorithm choice can fully fix this, which limits R2L/U2R recall.

**References**
- Cortes, C. & Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20, 273–297.
- Hsu, C.-W. & Lin, C.-J. (2002). A comparison of methods for multiclass support vector machines.
  *IEEE Transactions on Neural Networks*, 13(2), 415–425.
- Chang, C.-C. & Lin, C.-J. (2011). LIBSVM: A library for support vector machines.
  *ACM Transactions on Intelligent Systems and Technology*, 2(3).
- Breiman, L. (1996). Bagging predictors. *Machine Learning*, 24, 123–140.
- Hsu, C.-W., Chang, C.-C. & Lin, C.-J. *A Practical Guide to Support Vector Classification.* National Taiwan University.
```

### Step 6 — Expected output

| Cell | What you should see |
|---|---|
| 104 | C = 0.01 / 1 / 100 → margin 3.65 / 1.30 / 1.04, support vectors 54 / 16 / 13 |
| 106 | Train accuracy: linear 0.86 · poly 0.86 · rbf 0.91 · sigmoid 0.71 |
| 108 | γ = 0.05 / 1 / 10 / 200 → unseen accuracy 0.83 / 0.91 / 0.93 / 0.80 |
| 110 | 10 one-vs-one SVMs; `LinearSVC` weights `(5, 116)` |
| 112 | Fit time ~ rows^1.55; 10 SVMs on 10% each are about 3.5× cheaper than one on everything |
| 114 | Best per kernel: rbf 0.9427 · poly 0.9138 · linear 0.8722 · sigmoid 0.7468 macro-F1. Takes about **3–4 minutes** |
| 116 | Negative eigenvalues: linear / poly / rbf **0**; sigmoid **661** (γ scale) and **335** (γ 0.001) |

The whole step runs in about 4 minutes, almost all of it in Cell 114.

---

## Step 7 — Model Implementation and Training

> Covers the project requirements **Classification, Regularization, Hyperparameter Tuning and Ensemble Techniques**.
> Training uses scikit-learn on all CPU cores; predictions run on the GPU (exact, verified in 7.6). Only KDDTrain+ is
> used. The whole step takes about **10 minutes**, most of it in the RBF grid search (Cell 131).

### Cell 119 — [Markdown] Step heading

```markdown
## Step 7 — Model Implementation and Training
```

### Cell 120 — [Markdown]

```markdown
## 7.1 Training setup
```

### Cell 121 — [Code] Tuning folds, pipeline factory and evaluation helper

```python
import time, warnings
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import BaggingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC, LinearSVC
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.utils.parallel import Parallel, delayed     # passes warning filters on to worker processes
warnings.simplefilter("ignore", ConvergenceWarning)     # L1 at larger C stops at max_iter; it is scored anyway

TUNE_N_MAJOR = 10_000      # per CV fold: every R2L/U2R row + 10,000 stratified Normal/DoS/Probe rows

# CV folds for tuning: TRAIN on a rare-preserving sample of the training folds,
# SCORE on the complete held-out fold, which has the real (natural) class mix
TUNE_SPLITS = []
for fold, (f_tr, f_va) in enumerate(CV_FOLDS.split(X_tr, y_tr)):
    TUNE_SPLITS.append((svm_fit_sample(f_tr, y_tr, n_major=TUNE_N_MAJOR, seed=fold), f_va))

# how strongly each class was sampled inside the tuning folds (1.0 = every row kept)
SAMPLE_RATIO = np.mean([np.bincount(y_tr[s], minlength=5) / np.bincount(y_tr[f], minlength=5)
                        for (s, _), (f, _) in zip(TUNE_SPLITS, CV_FOLDS.split(X_tr, y_tr))], axis=0)
FOLD_COUNTS  = np.mean([np.bincount(y_tr[s], minlength=5) for s, _ in TUNE_SPLITS], axis=0)

def make_model(estimator):
    """Preprocessing (Steps 3-4) + classifier in ONE pipeline, so each CV fold re-fits its own scaler."""
    return Pipeline([("prep", build_preprocessor(FINAL_NUMERIC, FINAL_CATEGORICAL, FINAL_LOG)),
                     ("svm",  estimator)])

def full_data_weights(class_weight):
    """Class weights for training on ALL rows that reproduce the class balance seen during tuning."""
    base = class_weight or {i: 1.0 for i in range(5)}
    return {i: float(base[i] * SAMPLE_RATIO[i]) for i in range(5)}

def evaluate(name, model, X, y):
    pred = fast_predict(model, X)
    rec  = recall_score(y, pred, average=None, labels=range(len(CLASSES)))
    return {"model": name, "accuracy_%": accuracy_score(y, pred) * 100,
            "macro_F1": f1_score(y, pred, average="macro"),
            **{f"{c}_recall": rec[i] for i, c in enumerate(CLASSES)}}

MODELS, TRAIN_LOG = {}, []
pd.DataFrame({"rows per tuning fold (train)": FOLD_COUNTS.round(0).astype(int),
              "share of the class kept":      SAMPLE_RATIO.round(3)}, index=CLASSES).T
```

### Cell 122 — [Code] GPU-accelerated prediction (training stays on scikit-learn / CPU)

```python
# scikit-learn's SVM trains on the CPU only. Prediction, however, is just kernel values between new rows and
# the support vectors, multiplied by the learned weights, so it can be computed exactly on the GPU.
try:
    import torch
    DEVICE = torch.device("cuda") if torch.cuda.is_available() else None
except ImportError:
    torch, DEVICE = None, None
print("Prediction device:", torch.cuda.get_device_name(0) if DEVICE is not None else "CPU (scikit-learn)")

def svc_predict_gpu(svc, Z, batch=4096):
    """Exact one-vs-one prediction of a fitted RBF SVC, computed on the GPU in float64 (same votes as libsvm)."""
    sv    = torch.as_tensor(svc.support_vectors_, dtype=torch.float64, device=DEVICE)
    coef  = torch.as_tensor(svc.dual_coef_, dtype=torch.float64, device=DEVICE)
    b     = torch.as_tensor(svc.intercept_, dtype=torch.float64, device=DEVICE)
    start = np.r_[0, np.cumsum(svc.n_support_)]
    n_cls, sv_sq = len(svc.classes_), (sv * sv).sum(1)
    votes = np.zeros((Z.shape[0], n_cls), dtype=np.int64)
    for lo in range(0, Z.shape[0], batch):
        x  = torch.as_tensor(np.asarray(Z[lo:lo + batch]), dtype=torch.float64, device=DEVICE)
        K  = torch.exp(-svc._gamma * ((x * x).sum(1, keepdim=True) + sv_sq[None, :] - 2.0 * x @ sv.T).clamp_min_(0))
        v, pair = torch.zeros((x.shape[0], n_cls), dtype=torch.int64, device=DEVICE), 0
        for i in range(n_cls):
            for j in range(i + 1, n_cls):
                si, sj = slice(start[i], start[i + 1]), slice(start[j], start[j + 1])
                dec = K[:, si] @ coef[j - 1, si] + K[:, sj] @ coef[i, sj] + b[pair]   # decision of pair (i, j)
                v[:, i] += dec > 0
                v[:, j] += dec <= 0
                pair += 1
        votes[lo:lo + batch] = v.cpu().numpy()
    return svc.classes_[votes.argmax(1)]

def fast_predict(model, X):
    """GPU prediction for RBF-SVM pipelines and the two bagging ensembles; anything else uses scikit-learn."""
    if DEVICE is None:
        return model.predict(X)
    if hasattr(model, "member_rows_"):                                   # rare-preserving bagging (7.5b)
        votes = np.stack([fast_predict(m, X) for m in model.estimators_], axis=1)
        return model.classes_[np.stack([(votes == c).sum(1) for c in model.classes_], axis=1).argmax(1)]
    if isinstance(model, Pipeline):
        last = model.steps[-1][1]
        if isinstance(last, SVC) and last.kernel == "rbf":
            return svc_predict_gpu(last, model[:-1].transform(X))
        if isinstance(last, BaggingClassifier) and isinstance(last.estimator_, SVC):   # standard bagging (7.5a)
            Z = model[:-1].transform(X)
            votes = np.zeros((len(Z), len(last.classes_)))
            for est, feats in zip(last.estimators_, last.estimators_features_):
                votes[np.arange(len(Z)), svc_predict_gpu(est, Z[:, feats]).astype(int)] += 1
            return last.classes_[votes.argmax(1)]
    return model.predict(X)
```

### Cell 123 — [Markdown]

```markdown
## 7.2 Model 1 — Linear SVM baseline, with L1 vs L2 regularization
```

### Cell 124 — [Code] Grid search over penalty type and C (5-fold CV)

```python
lin_search = GridSearchCV(
    make_model(LinearSVC(dual=False, tol=1e-3, max_iter=5_000, random_state=SEED)),
    param_grid=[{"svm__penalty": ["l2"], "svm__C": [0.01, 0.1, 1, 10, 100]},
                {"svm__penalty": ["l1"], "svm__C": [0.01, 0.1, 1]}],    # L1 does not converge in time for C = 10
    scoring="f1_macro", cv=TUNE_SPLITS, n_jobs=-1, return_train_score=True,
)
t = time.time()
lin_search.fit(X_tr, y_tr)
print(f"Linear SVM grid search: {len(lin_search.cv_results_['params'])} settings x {N_FOLDS} folds "
      f"in {time.time() - t:.0f}s | best: {lin_search.best_params_} | CV macro-F1 {lin_search.best_score_:.4f}")

lin_cv = pd.DataFrame({
    "penalty":        [p["svm__penalty"] for p in lin_search.cv_results_["params"]],
    "C":              [p["svm__C"] for p in lin_search.cv_results_["params"]],
    "train_macro_F1": lin_search.cv_results_["mean_train_score"],
    "cv_macro_F1":    lin_search.cv_results_["mean_test_score"],
    "cv_std":         lin_search.cv_results_["std_test_score"],
})

# how many weights each setting keeps non-zero (L1 = built-in feature selection), fitted on fold 0's sample
s0 = TUNE_SPLITS[0][0]
def count_nonzero(pen, C):
    m = make_model(LinearSVC(penalty=pen, C=C, dual=False, tol=1e-3, max_iter=5_000, random_state=SEED))
    w = m.fit(X_tr.iloc[s0], y_tr[s0]).named_steps["svm"].coef_
    return int((np.abs(w) > 1e-8).sum()), w.size
nz = Parallel(n_jobs=-1)(delayed(count_nonzero)(p, c) for p, c in zip(lin_cv["penalty"], lin_cv["C"]))
lin_cv["non_zero_weights"] = [f"{a} / {b}" for a, b in nz]
lin_cv.round(4)
```

### Cell 125 — [Code]

```python
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
for pen, color in [("l2", "#4C72B0"), ("l1", "#C44E52")]:
    sub = lin_cv[lin_cv["penalty"] == pen]
    axes[0].plot(sub["C"], sub["cv_macro_F1"], "o-", color=color, label=f"{pen.upper()} - CV")
    axes[0].plot(sub["C"], sub["train_macro_F1"], "o--", color=color, alpha=0.5, label=f"{pen.upper()} - train")
    axes[1].plot(sub["C"], [int(s.split(" / ")[0]) for s in sub["non_zero_weights"]], "o-", color=color, label=pen.upper())
for ax in axes:
    ax.set_xscale("log")
    ax.set_xlabel("C  (small C = strong regularization)")
    ax.legend()
axes[0].set_ylabel("macro-F1")
axes[0].set_title("Linear SVM: training vs cross-validated macro-F1")
axes[1].set_ylabel("non-zero weights")
axes[1].set_title("L1 drives weights to exactly zero; L2 only shrinks them")
plt.tight_layout()
plt.show()
```

### Cell 126 — [Code] Train the final Linear SVM on the full training part

```python
best_lin = {k.replace("svm__", ""): v for k, v in lin_search.best_params_.items()}
t = time.time()
linear_svm = make_model(LinearSVC(dual=False, tol=1e-3, max_iter=5_000, random_state=SEED,
                                  class_weight=full_data_weights(None), **best_lin))
linear_svm.fit(X_tr, y_tr)
MODELS["Linear SVM"] = linear_svm
TRAIN_LOG.append({"model": "Linear SVM", "params": f"penalty={best_lin['penalty']}, C={best_lin['C']}",
                  "train_rows": len(y_tr), "fit_seconds": round(time.time() - t, 1)})
print(f"Linear SVM trained on {len(y_tr):,} rows in {time.time() - t:.1f}s")
```

### Cell 127 — [Markdown]

```markdown
## 7.3 Model 2 — RBF SVM with the base paper's hyperparameters (C = 0.02, γ = 0.04)
```

### Cell 128 — [Code]

```python
PAPER_PARAMS = {"C": 0.02, "gamma": 0.04}       # Antony et al. (2026), Table 5

# Such a small C makes a large share of the rows support vectors, so training on all 100k rows takes ~10 minutes
# (measured: 591 s, 24,198 support vectors). This model is only a reference point, so it is trained on a
# tuning-style sample instead: every R2L/U2R row + 10,000 others = the same class balance the tuning folds used.
paper_idx = svm_fit_sample(np.arange(len(y_tr)), y_tr, n_major=TUNE_N_MAJOR)

t = time.time()
paper_rbf = make_model(SVC(kernel="rbf", cache_size=2000, **PAPER_PARAMS))
paper_rbf.fit(X_tr.iloc[paper_idx], y_tr[paper_idx])
MODELS["RBF SVM (paper's C, gamma)"] = paper_rbf
TRAIN_LOG.append({"model": "RBF SVM (paper's C, gamma)", "params": "C=0.02, gamma=0.04",
                  "train_rows": len(paper_idx), "fit_seconds": round(time.time() - t, 1)})
print(f"Trained on {len(paper_idx):,} rows in {time.time() - t:.1f}s | "
      f"support vectors: {paper_rbf.named_steps['svm'].n_support_.sum():,} "
      f"({paper_rbf.named_steps['svm'].n_support_.sum() / len(paper_idx):.0%} of the rows)")
```

### Cell 129 — [Markdown]

```markdown
## 7.4 Model 3 — Tuned, class-weighted RBF SVM (hyperparameter tuning)
```

### Cell 130 — [Code] Class-weight options

```python
balanced = FOLD_COUNTS.sum() / (len(CLASSES) * FOLD_COUNTS)       # sklearn's "balanced" formula

CLASS_WEIGHT_OPTIONS = {
    "none":          None,
    "sqrt_balanced": {i: float(np.sqrt(w)) for i, w in enumerate(balanced)},
    "balanced":      {i: float(w) for i, w in enumerate(balanced)},
}
pd.DataFrame({name: [1.0] * 5 if cw is None else [cw[i] for i in range(5)]
              for name, cw in CLASS_WEIGHT_OPTIONS.items()}, index=CLASSES).round(2)
```

### Cell 131 — [Code] Grid search: C x γ x class weight, 5-fold CV (takes about 3 minutes)

```python
rbf_grid = {
    "svm__C":            [1, 3, 10, 100, 1000],
    "svm__gamma":        [0.001, 0.003, 0.01, 0.03, 0.1],
    "svm__class_weight": list(CLASS_WEIGHT_OPTIONS.values()),
}
rbf_search = GridSearchCV(make_model(SVC(kernel="rbf", cache_size=1000)), rbf_grid,
                          scoring="f1_macro", cv=TUNE_SPLITS, n_jobs=-1, return_train_score=True)
t = time.time()
rbf_search.fit(X_tr, y_tr)
n_settings = len(rbf_search.cv_results_["params"])
print(f"RBF grid search: {n_settings} settings x {N_FOLDS} folds = {n_settings * N_FOLDS} fits in {time.time() - t:.0f}s")

def cw_name(cw):
    return next(n for n, v in CLASS_WEIGHT_OPTIONS.items() if v == cw)

rbf_cv = pd.DataFrame({
    "C":              [p["svm__C"] for p in rbf_search.cv_results_["params"]],
    "gamma":          [p["svm__gamma"] for p in rbf_search.cv_results_["params"]],
    "class_weight":   [cw_name(p["svm__class_weight"]) for p in rbf_search.cv_results_["params"]],
    "train_macro_F1": rbf_search.cv_results_["mean_train_score"],
    "cv_macro_F1":    rbf_search.cv_results_["mean_test_score"],
    "cv_std":         rbf_search.cv_results_["std_test_score"],
}).sort_values("cv_macro_F1", ascending=False).reset_index(drop=True)

BEST_RBF = {k.replace("svm__", ""): v for k, v in rbf_search.best_params_.items()}
print(f"Best: C={BEST_RBF['C']}, gamma={BEST_RBF['gamma']}, class_weight={cw_name(BEST_RBF['class_weight'])} "
      f"| CV macro-F1 {rbf_search.best_score_:.4f} ± {rbf_cv.loc[0, 'cv_std']:.4f}")
rbf_cv.head(10).round(4)
```

### Cell 132 — [Code] How C and γ change performance

```python
best_cw = cw_name(BEST_RBF["class_weight"])
fig, axes = plt.subplots(1, len(CLASS_WEIGHT_OPTIONS), figsize=(19, 4.5), sharey=True)
for ax, name in zip(axes, CLASS_WEIGHT_OPTIONS):
    heat = (rbf_cv[rbf_cv["class_weight"] == name]
            .pivot(index="gamma", columns="C", values="cv_macro_F1").sort_index(ascending=False))
    sns.heatmap(heat, annot=True, fmt=".3f", cmap="viridis", vmin=rbf_cv["cv_macro_F1"].min(),
                vmax=rbf_cv["cv_macro_F1"].max(), cbar=False, ax=ax)
    ax.set_title(f"class_weight = {name}" + ("   (best)" if name == best_cw else ""))
plt.suptitle("5-fold CV macro-F1 of the RBF SVM for every C (columns) and gamma (rows)", y=1.03)
plt.tight_layout()
plt.show()
```

### Cell 133 — [Code] Regularization: training vs CV score as C changes

```python
sub = (rbf_cv[(rbf_cv["gamma"] == BEST_RBF["gamma"]) & (rbf_cv["class_weight"] == best_cw)]
       .sort_values("C").assign(gap=lambda d: d.train_macro_F1 - d.cv_macro_F1))

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(sub["C"], sub["train_macro_F1"], "o--", color="#8C8C8C", label="training folds")
ax.errorbar(sub["C"], sub["cv_macro_F1"], yerr=sub["cv_std"], fmt="o-", color="#55A868", capsize=4,
            label="held-out folds (mean ± std)")
ax.set_xscale("log")
ax.set_xlabel("C  (small C = strong regularization)")
ax.set_ylabel("macro-F1")
ax.set_title(f"RBF SVM, gamma = {BEST_RBF['gamma']}, class_weight = {best_cw}: the gap shows overfitting")
ax.legend()
plt.tight_layout()
plt.show()
sub[["C", "train_macro_F1", "cv_macro_F1", "cv_std", "gap"]].round(4)
```

### Cell 134 — [Code] Train the final tuned RBF SVM on the full training part

```python
# The tuning folds kept every rare row but only ~1/8 of the abundant rows. To give the final model the SAME
# class balance it was tuned on, each class's weight is multiplied by the share of that class kept in tuning.
FULL_DATA_CW = full_data_weights(BEST_RBF["class_weight"])

t = time.time()
tuned_rbf = make_model(SVC(kernel="rbf", C=BEST_RBF["C"], gamma=BEST_RBF["gamma"],
                           class_weight=FULL_DATA_CW, cache_size=2000))
tuned_rbf.fit(X_tr, y_tr)
MODELS["Tuned RBF SVM"] = tuned_rbf
TRAIN_LOG.append({"model": "Tuned RBF SVM",
                  "params": f"C={BEST_RBF['C']}, gamma={BEST_RBF['gamma']}, class_weight={best_cw}",
                  "train_rows": len(y_tr), "fit_seconds": round(time.time() - t, 1)})
print(f"Tuned RBF SVM trained on {len(y_tr):,} rows in {time.time() - t:.1f}s | "
      f"support vectors: {tuned_rbf.named_steps['svm'].n_support_.sum():,}")
pd.Series(FULL_DATA_CW).rename(index=dict(enumerate(CLASSES))).round(3).to_frame("class weight on full data").T
```

### Cell 135 — [Markdown]

```markdown
## 7.5 Model 4 — Bagged RBF-SVM ensemble
```

### Cell 136 — [Code] (a) Standard bagging (`BaggingClassifier`)

```python
member = SVC(kernel="rbf", C=BEST_RBF["C"], gamma=BEST_RBF["gamma"], class_weight=FULL_DATA_CW, cache_size=1000)

t = time.time()
std_bagging = Pipeline([
    ("prep", build_preprocessor(FINAL_NUMERIC, FINAL_CATEGORICAL, FINAL_LOG)),   # bagging works on arrays,
    ("svm",  BaggingClassifier(estimator=member, n_estimators=10, max_samples=0.10,  # so preprocess first
                               bootstrap=True, n_jobs=-1, random_state=SEED)),
])
std_bagging.fit(X_tr, y_tr)
std_bag_seconds = time.time() - t
print(f"Standard bagging: 10 RBF-SVMs, each on a 10% bootstrap sample, trained in {std_bag_seconds:.1f}s")

# how many rows of each class does each member actually see?
seen = pd.DataFrame([np.bincount(y_tr[idx], minlength=5)
                     for idx in std_bagging.named_steps["svm"].estimators_samples_], columns=CLASSES)
seen.describe().loc[["min", "mean", "max"]].round(1)
```

### Cell 137 — [Code] (b) Rare-preserving bagging: every member sees all R2L/U2R rows

```python
def _fit_member(model, X, y):
    return model.fit(X, y)

class RareKeepingBaggedSVM(BaseEstimator, ClassifierMixin):
    """Under-bagging: each member = ALL rare-class rows + a different 1/n slice of the abundant classes.
    The slices do not overlap, so together the members use every training row. Prediction = majority vote."""

    def __init__(self, base_model, n_estimators=10, rare_classes=(3, 4), random_state=SEED, n_jobs=-1):
        self.base_model, self.n_estimators = base_model, n_estimators
        self.rare_classes, self.random_state, self.n_jobs = rare_classes, random_state, n_jobs

    def fit(self, X, y):
        y   = np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        rare = np.where(np.isin(y, self.rare_classes))[0]
        slices = [[] for _ in range(self.n_estimators)]
        for c in np.setdiff1d(np.unique(y), self.rare_classes):        # stratified split of each abundant class
            for k, part in enumerate(np.array_split(rng.permutation(np.where(y == c)[0]), self.n_estimators)):
                slices[k].extend(part)
        self.member_rows_ = [np.r_[np.array(s, dtype=int), rare] for s in slices]
        self.estimators_ = Parallel(n_jobs=self.n_jobs)(
            delayed(_fit_member)(clone(self.base_model), X.iloc[rows], y[rows]) for rows in self.member_rows_)
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        votes  = np.stack([m.predict(X) for m in self.estimators_], axis=1)
        counts = np.stack([(votes == c).sum(axis=1) for c in self.classes_], axis=1)
        return self.classes_[counts.argmax(axis=1)]

t = time.time()
rare_bagging = RareKeepingBaggedSVM(
    make_model(SVC(kernel="rbf", C=BEST_RBF["C"], gamma=BEST_RBF["gamma"],
                   class_weight=BEST_RBF["class_weight"], cache_size=1000)),   # each member looks like a tuning fold
    n_estimators=10,
).fit(X_tr, y_tr)
rare_bag_seconds = time.time() - t
print(f"Rare-preserving bagging: 10 RBF-SVMs trained in {rare_bag_seconds:.1f}s")
pd.DataFrame([np.bincount(y_tr[r], minlength=5) for r in rare_bagging.member_rows_],
             columns=CLASSES).describe().loc[["min", "mean", "max"]].round(1)
```

### Cell 138 — [Code] Pick the ensemble variant on the validation part

```python
bag_compare = pd.DataFrame([evaluate("Standard bagging", std_bagging, X_val, y_val),
                            evaluate("Rare-preserving bagging", rare_bagging, X_val, y_val)]).round(4)
display(bag_compare)

best_bag_name = bag_compare.sort_values("macro_F1", ascending=False).iloc[0]["model"]
use_std = best_bag_name == "Standard bagging"
MODELS["Bagged RBF SVM ensemble"] = std_bagging if use_std else rare_bagging
TRAIN_LOG.append({"model": "Bagged RBF SVM ensemble", "params": f"{best_bag_name}, 10 members, tuned C/gamma",
                  "train_rows": len(y_tr), "fit_seconds": round(std_bag_seconds if use_std else rare_bag_seconds, 1)})
print("Ensemble kept for Steps 8-9:", best_bag_name)
```

### Cell 139 — [Markdown]

```markdown
## 7.6 GPU prediction check: identical results, faster
```

### Cell 140 — [Code]

```python
gpu_rows = []
for name, model in MODELS.items():
    t = time.time(); p_cpu = model.predict(X_val); t_cpu = time.time() - t
    if DEVICE is not None:
        torch.cuda.synchronize()
    t = time.time(); p_gpu = fast_predict(model, X_val); t_gpu = time.time() - t
    gpu_rows.append({"model": name, "identical_predictions_%": np.mean(p_cpu == p_gpu) * 100,
                     "scikit-learn_CPU_s": t_cpu, "fast_predict_s": t_gpu, "speed-up_x": t_cpu / t_gpu})
print(f"Predicting all {len(y_val):,} validation rows, scikit-learn vs fast_predict ({'GPU' if DEVICE is not None else 'CPU'})")
pd.DataFrame(gpu_rows).round(2)
```

### Cell 141 — [Markdown]

```markdown
## 7.7 Training summary (validation part of KDDTrain+)
```

### Cell 142 — [Code]

```python
val_rows = [evaluate(name, model, X_val, y_val) for name, model in MODELS.items()]

# training-set score on a 20,000-row stratified sample of the training part (overfitting check)
chk = train_test_split(np.arange(len(y_tr)), train_size=20_000, stratify=y_tr, random_state=SEED)[0]
train_f1 = {name: f1_score(y_tr[chk], fast_predict(m, X_tr.iloc[chk]), average="macro") for name, m in MODELS.items()}

training_summary = (pd.DataFrame(TRAIN_LOG).merge(pd.DataFrame(val_rows), on="model")
                    .assign(train_macro_F1=lambda d: d["model"].map(train_f1))
                    .rename(columns={"macro_F1": "val_macro_F1", "accuracy_%": "val_accuracy_%"}))
training_summary = training_summary[["model", "params", "train_rows", "fit_seconds", "train_macro_F1",
                                     "val_macro_F1", "val_accuracy_%", "R2L_recall", "U2R_recall"]]
training_summary.round(4)
```

### Cell 143 — [Code]

```python
fig, ax = plt.subplots(figsize=(11, 4.5))
x = np.arange(len(training_summary))
ax.bar(x - 0.2, training_summary["train_macro_F1"], 0.4, label="training sample", color="#8C8C8C")
ax.bar(x + 0.2, training_summary["val_macro_F1"], 0.4, label="validation part", color="#55A868")
for i, v in enumerate(training_summary["val_macro_F1"]):
    ax.text(i + 0.2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
ax.set_xticks(x, training_summary["model"], rotation=10)
ax.set_ylim(0, 1.08)
ax.set_ylabel("macro-F1")
ax.set_title("Training vs validation macro-F1 of the four SVM models")
ax.legend(loc="lower right")
plt.tight_layout()
plt.show()
```

### Cell 144 — [Markdown] Step 7 observations

```markdown
**Observations**
**1. Training protocol (7.1)**
- Every model is a scikit-learn `Pipeline` (preprocessing + SVM), so each CV fold fits its own scaler: no leakage.
- **Tuning folds** train on a rare-preserving sample (every R2L/U2R row + 10,000 others, i.e. 12.5% of the
  Normal/DoS/Probe rows) but are **scored on the complete held-out fold with the natural class mix**. Scores are
  therefore honest about false alarms, not just about catching rare attacks.
- Final models trained on all 100,778 rows get class weights of **0.125** for Normal/DoS/Probe and **1.0** for
  R2L/U2R, which reproduces the class balance they were tuned on.
- **GPU:** training uses scikit-learn on all CPU cores (its SVM cannot use a GPU). Predictions run on the RTX 4050
  through an exact PyTorch re-implementation of the SVM decision rule (7.6).

**2. Model 1: Linear SVM and L1 vs L2 regularization (7.2)**
- Best setting: **L2, C = 10**, with CV macro-F1 **0.824 ± 0.020**. C = 100 scores lower (0.812), so the optimum lies
  inside the grid.
- **L1 performs built-in feature selection:** at C = 0.01 it keeps only **98 of 555** weights (82% exactly zero). At
  C = 1 it matches L2 (0.810 vs 0.803) with less than half the weights (251 vs 555). L2 never zeroes a weight; it only
  shrinks them.
- The final Linear SVM was trained on all rows in about 20 s. Validation macro-F1 **0.829**, but U2R recall only
  **0.5**: straight boundaries cannot isolate the rare classes.

**3. Model 2: RBF SVM with the base paper's C = 0.02, γ = 0.04 (7.3)**
- Validation macro-F1 is only **0.699**, and **U2R recall is 0**.
- 31% of the training rows became support vectors, a sign of heavy over-regularization: the paper's tiny C lets the
  model ignore the rare classes entirely. The paper tuned these settings for a *binary* problem on a random split,
  and they do not transfer to 5 classes.
- Trained on all 100,778 rows, this model needed **591 s** and 24,198 support vectors, for the same score (0.700).
  Because it is only a reference point, it is trained on the 10,838-row tuning-style sample instead: **4 s**.

**4. Model 3: tuned RBF SVM, hyperparameter tuning (7.4)**
- 75 settings (5 C × 5 γ × 3 class weights) × 5 folds = **375 fits**, run in parallel in about 6 minutes.
- **Best: C = 3, γ = 0.03, no class weight**, with CV macro-F1 **0.888 ± 0.027**. C = 1 and γ = 0.1 both score lower,
  so the optimum is inside the grid.
- **The heatmap shows a diagonal ridge:** large C with small γ (C = 1000, γ = 0.001: 0.881) performs almost as well as
  small C with larger γ. Both pairs give a similar overall model flexibility: C controls how strongly errors are
  punished, and γ controls how wiggly the boundary may be.
- **Extra class weights hurt here:** all top-10 settings use no weights, and "balanced" is the worst option (down to
  0.685). The tuning samples already keep every rare row, which itself rebalances the classes, so extra weights
  over-correct. The model then raises too many false R2L/U2R alarms on natural-mix data, and precision drops.
- **Regularization curve:** CV macro-F1 peaks at C = 3 (0.888). As C grows to 1000, the training score rises to 0.998
  while CV falls to 0.862. That widening gap is **overfitting caused by weak regularization**. (Part of the gap also
  comes from the training score being measured on the rare-enriched sample.)
- The final model was trained on all 100,778 rows in about 70 s (3,386 support vectors). Validation macro-F1
  **0.925**, R2L recall 0.960, U2R recall 0.6.

**5. Model 4: bagged RBF-SVM ensemble (7.5)**

| Variant | What each of the 10 members sees | Val macro-F1 | U2R recall |
|---|---|---|---|
| Standard bagging (`BaggingClassifier`, 10% bootstrap) | Only **2–9** U2R rows (mean 4.6) | 0.768 | **0.0** |
| **Rare-preserving bagging (kept)** | **All** 42 U2R + 796 R2L rows + a different 1/10 of the others | **0.942** | **0.8** |

- Standard bagging fails because random 10% samples of a 1,295 : 1 imbalanced set contain almost no U2R rows.
- The rare-preserving variant ("under-bagging") keeps every rare row in every member and gives each member a
  *different*, non-overlapping slice of the abundant classes. Together the members use **all** training rows, and
  majority voting averages out their individual mistakes (lower variance).
- It trains in about 4 s: 10 small SVMs in parallel are far cheaper than one large SVM, as estimated in 6.6.

**6. GPU prediction check (7.6)**
- **100% identical predictions** to scikit-learn for all four models.
- The RBF models predict **17–40× faster** on the GPU (e.g. 16.9 s → 0.4 s). The Linear SVM is a single matrix
  product and is already instant on the CPU.

**7. Summary (7.7). Validation part of KDDTrain+ (25,195 rows, never used for training or tuning)**

| Model | Training rows | Val macro-F1 | Val accuracy | R2L recall | U2R recall |
|---|---|---|---|---|---|
| Linear SVM | 100,778 | 0.829 | 98.89% | 0.910 | 0.5 |
| RBF SVM, paper's C/γ | 10,838 | 0.699 | 96.72% | 0.900 | 0.0 |
| Tuned RBF SVM | 100,778 | 0.925 | 99.62% | 0.960 | 0.6 |
| **Bagged RBF SVM ensemble** | 100,778 | **0.942** | 99.58% | **0.965** | **0.8** |

- Ranking: **ensemble > tuned RBF > linear > paper's settings**.
- Caveat: the validation part holds only 10 U2R rows, so 0.8 vs 0.6 is a difference of 2 rows.
- All four models are evaluated **once** on KDDTest+ in Step 8. KDDTest+ has 17 unseen attack types, so expect
  noticeably lower scores there than on validation.

**Project requirements covered in this step**

| Requirement | Where |
|---|---|
| Classification | 4 SVM models (7.2–7.5) |
| Regularization | C in every model; L1 vs L2 with sparsity (7.2); training-vs-CV curve (7.4) |
| Hyperparameter tuning | Two cross-validated grid searches (7.2, 7.4); heatmaps of C × γ × class weight |
| Ensemble techniques | Standard vs rare-preserving bagging (7.5) |

**References**
- Breiman, L. (1996). Bagging predictors. *Machine Learning*, 24, 123–140.
- Galar, M., Fernández, A., Barrenechea, E., Bustince, H., & Herrera, F. (2012). A review on ensembles for the class
  imbalance problem: bagging-, boosting-, and hybrid-based approaches. *IEEE Transactions on Systems, Man, and
  Cybernetics, Part C*, 42(4), 463–484.
- Hsu, C.-W., Chang, C.-C. & Lin, C.-J. *A Practical Guide to Support Vector Classification.* National Taiwan University.
```

### Step 7 — Expected output

| Cell | What you should see |
|---|---|
| 122 | `Prediction device: NVIDIA GeForce RTX 4050 Laptop GPU` |
| 124 | 8 settings × 5 folds; best `L2, C=10`, CV macro-F1 0.8244; L1 at C = 0.01 keeps 98 / 555 weights |
| 126 | Linear SVM trained on 100,778 rows in about 20 s |
| 128 | Paper's C/γ: trained on 10,838 rows in about 4 s; 3,366 support vectors (31%) |
| 131 | 375 fits in about 6 min; best `C=3, gamma=0.03, class_weight=none`, CV macro-F1 0.8881 ± 0.0272 |
| 134 | Tuned RBF on 100,778 rows in about 70 s; class weights 0.125 / 0.125 / 0.125 / 1.0 / 1.0 |
| 138 | Standard bagging 0.7677 (U2R recall 0.0) · rare-preserving bagging **0.9415** (U2R 0.8) |
| 140 | 100.0% identical predictions for all 4 models; RBF models about 17–40× faster on the GPU |
| 142 | Val macro-F1: Linear 0.8291 · paper's C/γ 0.6988 · tuned RBF 0.9251 · **bagged ensemble 0.9415** |

---

## Step 8 — Model Evaluation

> Covers the project requirement **Performance Analysis**. This is the **only** step that uses KDDTest+: all four
> models from Step 7 are evaluated on it exactly once, and nothing is changed afterwards based on these results.

### Cell 145 — [Markdown] Step heading

```markdown
## Step 8 — Model Evaluation
```

### Cell 146 — [Markdown]

```markdown
## 8.1 Evaluating all four models on KDDTest+ (used once)
```

### Cell 147 — [Code] GPU class scores (needed for ROC-AUC)

```python
from sklearn.metrics import (precision_recall_fscore_support, classification_report, confusion_matrix,
                             roc_auc_score, roc_curve)

def svc_scores_gpu(svc, Z, batch=4096):
    """scikit-learn's 'ovr' decision values of an RBF SVC (votes + scaled confidences), computed on the GPU."""
    sv    = torch.as_tensor(svc.support_vectors_, dtype=torch.float64, device=DEVICE)
    coef  = torch.as_tensor(svc.dual_coef_, dtype=torch.float64, device=DEVICE)
    b     = torch.as_tensor(svc.intercept_, dtype=torch.float64, device=DEVICE)
    start = np.r_[0, np.cumsum(svc.n_support_)]
    n_cls, sv_sq = len(svc.classes_), (sv * sv).sum(1)
    out = np.zeros((Z.shape[0], n_cls))
    for lo in range(0, Z.shape[0], batch):
        x = torch.as_tensor(np.asarray(Z[lo:lo + batch]), dtype=torch.float64, device=DEVICE)
        K = torch.exp(-svc._gamma * ((x * x).sum(1, keepdim=True) + sv_sq[None, :] - 2.0 * x @ sv.T).clamp_min_(0))
        votes = torch.zeros((x.shape[0], n_cls), dtype=torch.float64, device=DEVICE)
        conf, pair = torch.zeros_like(votes), 0
        for i in range(n_cls):
            for j in range(i + 1, n_cls):
                si, sj = slice(start[i], start[i + 1]), slice(start[j], start[j + 1])
                dec = K[:, si] @ coef[j - 1, si] + K[:, sj] @ coef[i, sj] + b[pair]
                votes[:, i] += dec >= 0
                votes[:, j] += dec < 0
                conf[:, i] += dec
                conf[:, j] -= dec
                pair += 1
        out[lo:lo + batch] = (votes + conf / (3 * (conf.abs() + 1))).cpu().numpy()
    return out

def fast_scores(model, X):
    """One score per class (higher = more likely) for ROC curves; GPU for the RBF models."""
    if hasattr(model, "member_rows_"):                                          # rare-preserving bagging
        return np.mean([fast_scores(m, X) for m in model.estimators_], axis=0)
    last = model.steps[-1][1]
    if DEVICE is not None and isinstance(last, SVC) and last.kernel == "rbf":
        return svc_scores_gpu(last, model[:-1].transform(X))
    return model.decision_function(X)

# check against scikit-learn on 2,000 test rows
chk_model = MODELS["Tuned RBF SVM"]
cpu_scores = chk_model.decision_function(X_test_fe.iloc[:2000])
gpu_scores = fast_scores(chk_model, X_test_fe.iloc[:2000])
print(f"GPU scores match scikit-learn: {np.allclose(cpu_scores, gpu_scores, atol=1e-8)} "
      f"(max difference {np.abs(cpu_scores - gpu_scores).max():.1e})")
```

### Cell 148 — [Code] Predictions and overall metrics

```python
TEST_PRED, TEST_SCORES, test_rows = {}, {}, []
for name, model in MODELS.items():
    t = time.time()
    TEST_PRED[name]   = fast_predict(model, X_test_fe)
    TEST_SCORES[name] = fast_scores(model, X_test_fe)
    secs = time.time() - t
    p, r, f, _ = precision_recall_fscore_support(y_test, TEST_PRED[name], labels=range(5), zero_division=0)
    test_rows.append({
        "model": name,
        "accuracy_%":      accuracy_score(y_test, TEST_PRED[name]) * 100,
        "macro_precision": p.mean(), "macro_recall": r.mean(), "macro_F1": f.mean(),
        "weighted_F1":     f1_score(y_test, TEST_PRED[name], average="weighted"),
        **{f"{c}_recall": r[i] for i, c in enumerate(CLASSES)},
        "predict_seconds": secs,
    })

# reference: the previous project model (linear-kernel SVM, old notebook) on the same KDDTest+
test_rows.append({"model": "Previous project model (old notebook)", "accuracy_%": 75.31,
                  "macro_precision": 0.737, "macro_recall": 0.513, "macro_F1": 0.5213, "weighted_F1": 0.716,
                  "Normal_recall": 0.931, "DoS_recall": 0.796, "Probe_recall": 0.739,
                  "R2L_recall": 0.072, "U2R_recall": 0.030, "predict_seconds": np.nan})

test_results = pd.DataFrame(test_rows).set_index("model")
print(f"KDDTest+: {len(y_test):,} records, evaluated once")
test_results.round(4)
```

### Cell 149 — [Code]

```python
plot_df = test_results[["accuracy_%", "macro_F1"]].copy()
plot_df["accuracy"] = plot_df.pop("accuracy_%") / 100

fig, axes = plt.subplots(1, 2, figsize=(17, 4.8))
plot_df[["accuracy", "macro_F1"]].plot(kind="barh", ax=axes[0], color=["#8C8C8C", "#55A868"], width=0.8)
axes[0].invert_yaxis()
axes[0].set_xlim(0, 1)
axes[0].set_title("KDDTest+: accuracy vs macro-F1")
for c in axes[0].containers:
    axes[0].bar_label(c, fmt="%.3f", fontsize=8, padding=2)

rec_cols = [f"{c}_recall" for c in CLASSES]
sns.heatmap(test_results[rec_cols].rename(columns=lambda c: c.replace("_recall", "")), annot=True, fmt=".2f",
            cmap="viridis", vmin=0, vmax=1, ax=axes[1])
axes[1].set_title("KDDTest+: recall of each class")
axes[1].set_ylabel("")
plt.tight_layout()
plt.show()
```

### Cell 150 — [Markdown]

```markdown
## 8.2 Per-class precision, recall and F1
```

### Cell 151 — [Code]

```python
BEST_VAL_MODEL = training_summary.sort_values("val_macro_F1", ascending=False).iloc[0]["model"]
print(f"Model chosen on VALIDATION in Step 7: {BEST_VAL_MODEL}\n")
print(classification_report(y_test, TEST_PRED[BEST_VAL_MODEL], labels=range(5), target_names=CLASSES,
                            digits=3, zero_division=0))

per_class_f1 = pd.DataFrame({name: precision_recall_fscore_support(y_test, pred, labels=range(5), zero_division=0)[2]
                             for name, pred in TEST_PRED.items()}, index=CLASSES).T
per_class_f1.round(3)
```

### Cell 152 — [Markdown]

```markdown
## 8.3 Confusion matrices
```

### Cell 153 — [Code]

```python
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
for ax, (name, pred) in zip(axes.ravel(), TEST_PRED.items()):
    cm   = confusion_matrix(y_test, pred, labels=range(5))
    norm = cm / cm.sum(axis=1, keepdims=True)
    annot = np.array([[f"{n:,}\n{p:.0%}" for n, p in zip(rc, rp)] for rc, rp in zip(cm, norm)])
    sns.heatmap(norm, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=1, cbar=False,
                xticklabels=CLASSES, yticklabels=CLASSES, ax=ax, annot_kws={"fontsize": 9})
    ax.set_title(f"{name}\n(count and share of each TRUE class)")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
plt.tight_layout()
plt.show()
```

### Cell 154 — [Code] Where do the misclassified R2L and U2R records go?

```python
cm_best = pd.DataFrame(confusion_matrix(y_test, TEST_PRED[BEST_VAL_MODEL], labels=range(5)),
                       index=[f"true {c}" for c in CLASSES], columns=[f"pred {c}" for c in CLASSES])
print(f"{BEST_VAL_MODEL}:")
cm_best
```

### Cell 155 — [Markdown]

```markdown
## 8.4 ROC curves and AUC (one-vs-rest)
```

### Cell 156 — [Code]

```python
auc_table = pd.DataFrame({
    name: [roc_auc_score(y_test == k, scores[:, k]) for k in range(5)]
    for name, scores in TEST_SCORES.items()
}, index=CLASSES).T
auc_table["macro_AUC"] = auc_table.mean(axis=1)
display(auc_table.round(4))

fig, ax = plt.subplots(figsize=(7.5, 6))
for k, cls in enumerate(CLASSES):
    fpr, tpr, _ = roc_curve(y_test == k, TEST_SCORES[BEST_VAL_MODEL][:, k])
    ax.plot(fpr, tpr, color=CLASS_COLORS[cls], lw=2, label=f"{cls} (AUC = {auc_table.loc[BEST_VAL_MODEL, cls]:.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1, label="random guess")
ax.set_xlabel("false positive rate")
ax.set_ylabel("true positive rate (recall)")
ax.set_title(f"ROC curves on KDDTest+ — {BEST_VAL_MODEL}")
ax.legend(loc="lower right")
plt.tight_layout()
plt.show()
```

### Cell 157 — [Markdown]

```markdown
## 8.5 Binary view: attack vs normal (comparable with the base paper)
```

### Cell 158 — [Code]

```python
y_test_attack = (y_test != CLASS_TO_ID["Normal"]).astype(int)
bin_rows = []
for name, pred in TEST_PRED.items():
    p_attack = (pred != CLASS_TO_ID["Normal"]).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test_attack, p_attack, labels=[0, 1]).ravel()
    bin_rows.append({"model": name,
                     "binary_accuracy_%":     (tp + tn) / len(y_test) * 100,
                     "detection_rate_%":      tp / (tp + fn) * 100,      # attacks flagged as any attack
                     "false_alarm_rate_%":    fp / (fp + tn) * 100,      # normal traffic flagged as attack
                     "attack_precision_%":    tp / (tp + fp) * 100,
                     "missed_attacks":        int(fn), "false_alarms": int(fp)})
binary_results = pd.DataFrame(bin_rows).set_index("model")
print(f"KDDTest+: {y_test_attack.sum():,} attack records, {(1 - y_test_attack).sum():,} normal records")
binary_results.round(2)
```

### Cell 159 — [Markdown]

```markdown
## 8.6 Seen vs unseen attack types
```

### Cell 160 — [Code]

```python
is_novel  = test_df["label"].isin(novel).to_numpy()
is_attack = y_test != CLASS_TO_ID["Normal"]

nov_rows = []
for name, pred in TEST_PRED.items():
    for group, mask in [("seen attack types", is_attack & ~is_novel), ("UNSEEN attack types", is_attack & is_novel)]:
        nov_rows.append({"model": name, "group": group, "records": int(mask.sum()),
                         "flagged_as_an_attack_%": (pred[mask] != CLASS_TO_ID["Normal"]).mean() * 100,
                         "exact_class_correct_%":  (pred[mask] == y_test[mask]).mean() * 100})
novelty = pd.DataFrame(nov_rows).pivot(index="model", columns="group",
                                       values=["flagged_as_an_attack_%", "exact_class_correct_%"])
display(novelty.round(1))

per_type = (pd.DataFrame({"label": test_df["label"].values, "true_class": test_df["attack_class"].values,
                          "detected": TEST_PRED[BEST_VAL_MODEL] != CLASS_TO_ID["Normal"]})[is_novel]
            .groupby(["true_class", "label"])
            .agg(records=("detected", "size"), detected_as_attack_pct=("detected", "mean")))
per_type["detected_as_attack_pct"] = (per_type["detected_as_attack_pct"] * 100).round(1)
print(f"\nUnseen attack types — {BEST_VAL_MODEL}:")
per_type.sort_values("records", ascending=False)
```

### Cell 161 — [Code] Validation vs test: the generalisation gap

```python
gap = pd.DataFrame({
    "val_macro_F1":  training_summary.set_index("model")["val_macro_F1"],
    "test_macro_F1": test_results["macro_F1"].drop("Previous project model (old notebook)"),
})
gap["drop"] = gap["val_macro_F1"] - gap["test_macro_F1"]
gap.round(4)
```

### Cell 162 — [Markdown] Step 8 observations

```markdown
**Observations**
**1. Why these metrics**
- **Accuracy alone is misleading:** Normal is 43% of KDDTest+, so a model can score well while missing almost every
  rare attack.
- **Macro-F1 is the main metric:** every class counts equally, so R2L and U2R matter as much as DoS.
- **Per-class precision and recall:** recall = attacks caught; precision = how many alarms are real.
- **Confusion matrix:** shows *which* classes get mixed up.
- **ROC-AUC:** ranking quality across all thresholds, independent of the default decision rule.
- **Detection rate and false-alarm rate:** the standard pair for intrusion detection systems.

**2. Results on KDDTest+ (22,544 records, used once)**

| Model | Accuracy | Macro-F1 | Macro precision | R2L recall | U2R recall |
|---|---|---|---|---|---|
| **Bagged RBF SVM ensemble** (chosen on validation) | **76.20%** | **0.581** | 0.855 | **0.103** | 0.209 |
| Linear SVM | 74.01% | 0.579 | 0.707 | 0.063 | **0.358** |
| Tuned RBF SVM | 76.14% | 0.567 | **0.874** | 0.082 | 0.164 |
| RBF SVM, paper's C/γ | 73.63% | 0.489 | 0.683 | 0.096 | 0.000 |
| Previous project model (old notebook) | 75.31% | 0.521 | 0.737 | 0.072 | 0.030 |

- **The ensemble chosen on validation is also the best model on the test set.** Compared with the previous project
  model it gains **+0.89 points accuracy and +0.060 macro-F1 (+11.5% relative)**. U2R detections rise from **2 to 14**
  of 67, R2L from **208 to 297**, and false alarms fall (Normal recall 0.93 → **0.97**). Probe recall drops
  (0.74 → 0.64).
- The base paper's settings are the worst on 5 classes: they catch **no** U2R attack.

**3. Where the errors go (8.3)**
- Almost every error is **an attack predicted as Normal**: 89% of R2L records (2,569 of 2,885), 21% of DoS,
  30% of Probe and 52 of 67 U2R.
- Only **274 of 9,711 normal records (2.8%)** are flagged as attacks, and attack-class precision is high (DoS 0.963,
  R2L 0.964, U2R 0.824).
- **The model is conservative:** when it raises an alarm it is almost always right, but when an attack looks
  unfamiliar it defaults to "Normal".

**4. The main cause: attack types never seen in training (8.6)**

| Bagged ensemble | Records | Flagged as an attack |
|---|---|---|
| Attack types **seen** in training | 9,083 | **78.6%** |
| Attack types **unseen** in training | 3,750 | **21.6%** |

- Unseen attacks that resemble a known one are caught: `saint` **95.9%**, because it behaves like the seen `satan` scan.
- Unseen attacks that look like normal traffic are missed: `processtable` (685 records) and `mailbomb` (293) **0%**;
  `snmpguess` (331) and `snmpgetattack` (178) **0–0.3%**.
- Every model has this problem; this is a property of the **data**, not of the SVM. A supervised model can only
  recognise patterns it has examples of.

**5. Validation vs test: the generalisation gap (8.6)**
- Macro-F1 drops from about 0.93 on validation to about 0.57 on KDDTest+. The flexible RBF models drop most (−0.36);
  the Linear SVM drops least (−0.25).
- **Trade-off:** the Linear SVM's simpler boundary transfers slightly better to new attacks (29.6% of unseen attacks
  flagged, U2R recall 0.36, best macro-AUC 0.897), but it raises **2.8× more false alarms** (7.8% vs 2.8%).

**6. ROC-AUC (8.4)**
- Macro-AUC is 0.85–0.90 for every model, well above random (0.5). The RBF models rank Normal best (AUC 0.94) but
  rank R2L/U2R less well (0.73/0.80), again because many test R2L/U2R types are new.
- High AUC with low recall means a lower alarm threshold could catch more attacks at the cost of more false alarms.
  We do **not** tune that threshold on KDDTest+, because that would leak the test set into model design.

**7. Binary view: attack vs normal, comparable with the base paper (8.5)**

| Model | Binary accuracy | Detection rate | False-alarm rate |
|---|---|---|---|
| Bagged RBF SVM ensemble | **77.10%** | 61.9% | **2.8%** |
| Linear SVM | 75.75% | **63.3%** | 7.8% |

- The base paper's ~99% comes from a **random split** of the training file. Our own validation part (same
  distribution) gives **99.58%**, the same level. The drop to 77% is the cost of honest testing on the official set
  with 17 unseen attack types, not of a weaker model.
- For reference, Tavallaee et al. (2009) report **69.52%** for an SVM on KDDTest+ (normal vs attack). Our ensemble
  reaches **77.10%** on the same test set.

**8. Strengths and weaknesses**

| Model | Strengths | Weaknesses |
|---|---|---|
| **Bagged RBF ensemble** | Best accuracy and macro-F1; few false alarms; best R2L recall; uses all rows cheaply | Misses unfamiliar attacks; 10 models to store |
| Tuned RBF SVM | Highest precision (0.874); single model | Lower rare-class recall than the ensemble |
| Linear SVM | Best U2R recall and macro-AUC; generalises best to new attacks; fastest; interpretable weights | 2.8× more false alarms; weakest on validation |
| RBF, paper's C/γ | Few false alarms | Detects no U2R; settings tuned for a binary random split |

**Reference:** Tavallaee, M., Bagheri, E., Lu, W., & Ghorbani, A. A. (2009). A detailed analysis of the KDD CUP 99
data set. *IEEE Symposium on Computational Intelligence for Security and Defense Applications (CISDA).*
```

### Step 8 — Expected output

| Cell | What you should see |
|---|---|
| 147 | `GPU scores match scikit-learn: True` (max difference about 1e-13) |
| 148 | Accuracy / macro-F1: Linear 74.01% / 0.5785 · paper's C/γ 73.63% / 0.4891 · tuned RBF 76.14% / 0.5667 · **bagged ensemble 76.20% / 0.5814** · previous model 75.31% / 0.5213 |
| 151 | Chosen on validation: Bagged RBF SVM ensemble; R2L recall 0.103, U2R recall 0.209 |
| 154 | 2,569 of 2,885 R2L records predicted as Normal |
| 156 | Macro-AUC: Linear 0.8972 · paper 0.8788 · tuned RBF 0.8553 · ensemble 0.8537 |
| 158 | Ensemble: binary accuracy 77.10%, detection rate 61.91%, false-alarm rate 2.82% |
| 160 | Ensemble flags 78.6% of seen vs 21.6% of unseen attack records; `saint` 95.9%, `processtable` 0.0% |
| 161 | Validation → test macro-F1 drop: Linear 0.25 · RBF models about 0.36 |

The whole step takes about 5 seconds; the GPU makes the predictions almost instant.

---

## Step 9 — Model Comparison

> Compares the four models on every axis: performance, statistical significance, false alarms, cost and
> interpretability. Uses only the KDDTest+ predictions already made in Step 8; nothing is re-trained or re-tuned.

### Cell 163 — [Markdown] Step heading

```markdown
## Step 9 — Model Comparison
```

### Cell 164 — [Markdown]

```markdown
## 9.1 Comparative summary of the four SVM models
```

### Cell 165 — [Code]

```python
def model_size(model):
    """Support vectors stored by the model (weights for the linear model)."""
    if hasattr(model, "member_rows_"):
        return f"{sum(m.named_steps['svm'].n_support_.sum() for m in model.estimators_):,} SVs (10 members)"
    last = model.steps[-1][1]
    if isinstance(last, SVC):
        return f"{last.n_support_.sum():,} SVs"
    return f"{last.coef_.size:,} weights"

PROFILE = {   # qualitative properties (explained in Step 6)
    "Linear SVM":                 {"hyperparameters_tuned": "penalty, C",              "interpretability": "high: one weight per input and class"},
    "RBF SVM (paper's C, gamma)": {"hyperparameters_tuned": "none (taken from paper)", "interpretability": "low: similarity to support vectors"},
    "Tuned RBF SVM":              {"hyperparameters_tuned": "C, gamma, class weight",  "interpretability": "low: similarity to support vectors"},
    "Bagged RBF SVM ensemble":    {"hyperparameters_tuned": "C, gamma, class weight",  "interpretability": "lowest: vote of 10 RBF SVMs"},
}

ts = training_summary.set_index("model")
comparison = pd.DataFrame({
    "val_macro_F1":       ts["val_macro_F1"],
    "test_accuracy_%":    test_results["accuracy_%"],
    "test_macro_F1":      test_results["macro_F1"],
    "test_macro_prec":    test_results["macro_precision"],
    "test_macro_recall":  test_results["macro_recall"],
    "R2L_recall":         test_results["R2L_recall"],
    "U2R_recall":         test_results["U2R_recall"],
    "detection_rate_%":   binary_results["detection_rate_%"],
    "false_alarm_rate_%": binary_results["false_alarm_rate_%"],
    "macro_AUC":          auc_table["macro_AUC"],
    "train_rows":         ts["train_rows"],
    "fit_seconds":        ts["fit_seconds"],
    "test_predict_s":     test_results["predict_seconds"],
}).loc[list(MODELS)]
comparison["model_size"] = [model_size(MODELS[m]) for m in comparison.index]
comparison = comparison.join(pd.DataFrame(PROFILE).T)
comparison.round(4)
```

### Cell 166 — [Markdown]

```markdown
## 9.2 Are the differences statistically significant?
```

### Cell 167 — [Code] McNemar's test on every pair of models (KDDTest+)

```python
from itertools import combinations
from statsmodels.stats.contingency_tables import mcnemar

names   = list(MODELS)
correct = {n: TEST_PRED[n] == y_test for n in names}
pairs   = list(combinations(names, 2))

mc_rows = []
for a, b in pairs:
    only_a = int(( correct[a] & ~correct[b]).sum())     # A right, B wrong
    only_b = int((~correct[a] &  correct[b]).sum())     # B right, A wrong
    res = mcnemar([[0, only_a], [only_b, 0]], exact=False, correction=True)
    mc_rows.append({"model_A": a, "model_B": b, "A_right_B_wrong": only_a, "B_right_A_wrong": only_b,
                    "chi2": res.statistic, "p_value": res.pvalue,
                    "p_bonferroni": min(1.0, res.pvalue * len(pairs))})
mcnemar_table = pd.DataFrame(mc_rows)
mcnemar_table["significant_at_0.05"] = mcnemar_table["p_bonferroni"] < 0.05
mcnemar_table.round(4)
```

### Cell 168 — [Code] Bootstrap 95% confidence intervals for macro-F1 (the main metric)

```python
def macro_f1_fast(y_true, y_pred, k=5):
    cm = np.bincount(y_true * k + y_pred, minlength=k * k).reshape(k, k)
    tp = np.diag(cm)
    prec = np.divide(tp, cm.sum(0), out=np.zeros(k), where=cm.sum(0) > 0)
    rec  = np.divide(tp, cm.sum(1), out=np.zeros(k), where=cm.sum(1) > 0)
    f1   = np.divide(2 * prec * rec, prec + rec, out=np.zeros(k), where=(prec + rec) > 0)
    return f1.mean()

N_BOOT = 1000
rng = np.random.default_rng(SEED)
boot_idx = rng.integers(0, len(y_test), size=(N_BOOT, len(y_test)), dtype=np.int32)      # same resamples for every model (paired)
boot = {n: np.array([macro_f1_fast(y_test[i], TEST_PRED[n][i]) for i in boot_idx]) for n in names}

ci = pd.DataFrame({n: {"macro_F1": macro_f1_fast(y_test, TEST_PRED[n]),
                       "CI_low":   np.percentile(boot[n], 2.5),
                       "CI_high":  np.percentile(boot[n], 97.5)} for n in names}).T

best = comparison["val_macro_F1"].idxmax()                                # chosen on validation in Step 7
diff = pd.DataFrame({f"{best} minus {n}": {"mean_difference": (boot[best] - boot[n]).mean(),
                                            "CI_low":  np.percentile(boot[best] - boot[n], 2.5),
                                            "CI_high": np.percentile(boot[best] - boot[n], 97.5),
                                            "share_of_resamples_best_wins": (boot[best] > boot[n]).mean()}
                     for n in names if n != best}).T
display(ci.round(4))
diff.round(4)
```

### Cell 169 — [Markdown]

```markdown
## 9.3 Trade-offs: performance, false alarms, complexity
```

### Cell 170 — [Code]

```python
MODEL_COLORS = dict(zip(names, ["#4C72B0", "#8C8C8C", "#DD8452", "#55A868"]))
fig, axes = plt.subplots(1, 3, figsize=(20, 5))

# (a) test macro-F1 with bootstrap 95% CI
y_pos = np.arange(len(names))
axes[0].barh(y_pos, ci["macro_F1"], color=[MODEL_COLORS[n] for n in names],
             xerr=[ci["macro_F1"] - ci["CI_low"], ci["CI_high"] - ci["macro_F1"]], capsize=4)
axes[0].axvline(0.5213, color="black", ls="--", lw=1, label="previous project model (0.521)")
axes[0].set_yticks(y_pos, names)
axes[0].invert_yaxis()
axes[0].set_xlim(0.4, 0.65)
axes[0].set_xlabel("KDDTest+ macro-F1 (95% bootstrap CI)")
axes[0].legend(loc="lower right", fontsize=8)

# (b) detection rate vs false-alarm rate (binary view)
for n in names:
    axes[1].scatter(comparison.loc[n, "false_alarm_rate_%"], comparison.loc[n, "detection_rate_%"],
                    s=160, color=MODEL_COLORS[n], label=n)
axes[1].set_xlabel("false-alarm rate % (lower is better)")
axes[1].set_ylabel("attack detection rate % (higher is better)")
axes[1].set_title("Attack vs normal operating points")
axes[1].legend(fontsize=8)

# (c) prediction cost vs macro-F1
for n in names:
    axes[2].scatter(comparison.loc[n, "test_predict_s"], comparison.loc[n, "test_macro_F1"],
                    s=160, color=MODEL_COLORS[n])
    axes[2].annotate(n, (comparison.loc[n, "test_predict_s"], comparison.loc[n, "test_macro_F1"]),
                     textcoords="offset points", xytext=(6, 6), fontsize=8)
axes[2].set_xlabel("seconds to score all 22,544 test records (GPU)")
axes[2].set_ylabel("KDDTest+ macro-F1")
axes[2].set_title("Cost vs performance")
plt.tight_layout()
plt.show()
```

### Cell 171 — [Markdown]

```markdown
## 9.4 Comparison with the base paper and the previous project model
```

### Cell 172 — [Code]

```python
best_bin = binary_results.loc[best]
context = pd.DataFrame([
    ["Base paper (Antony et al., 2026)",  "binary, random 80:20 split of KDDTrain+", "~99% (reported)",                   "-"],
    ["This notebook, best model",         "5-class, validation part of KDDTrain+", f"{ts.loc[best, 'val_accuracy_%']:.2f}%", f"{ts.loc[best, 'val_macro_F1']:.3f}"],
    ["Tavallaee et al. (2009), SVM",      "binary, official KDDTest+",             "69.52%",                            "-"],
    ["This notebook, best model",         "binary view, official KDDTest+",        f"{best_bin['binary_accuracy_%']:.2f}%", "-"],
    ["Previous project model",            "5-class, official KDDTest+",            "75.31%",                            "0.521"],
    ["This notebook, best model",         "5-class, official KDDTest+",            f"{comparison.loc[best, 'test_accuracy_%']:.2f}%", f"{comparison.loc[best, 'test_macro_F1']:.3f}"],
], columns=["result", "task and evaluation data", "accuracy", "macro-F1"])
context
```

### Cell 173 — [Markdown]

```markdown
## 9.5 Final model choice
```

### Cell 174 — [Code]

```python
FINAL_MODEL_NAME = best
FINAL_MODEL      = MODELS[FINAL_MODEL_NAME]

row = comparison.loc[FINAL_MODEL_NAME]
print(f"Final model: {FINAL_MODEL_NAME}  (selected on the VALIDATION part in Step 7, before KDDTest+ was used)")
print(f"  validation macro-F1 {row['val_macro_F1']:.3f} | KDDTest+ accuracy {row['test_accuracy_%']:.2f}% | "
      f"macro-F1 {row['test_macro_F1']:.3f} (95% CI {ci.loc[FINAL_MODEL_NAME, 'CI_low']:.3f}-{ci.loc[FINAL_MODEL_NAME, 'CI_high']:.3f})")
print(f"  false-alarm rate {row['false_alarm_rate_%']:.2f}% | detection rate {row['detection_rate_%']:.2f}% | "
      f"size {row['model_size']} | scores 22,544 records in {row['test_predict_s']:.2f}s")
```

### Cell 175 — [Markdown] Step 9 observations

```markdown
**Observations**
**1. Comparative summary (9.1)**

| | Linear SVM | RBF, paper's C/γ | Tuned RBF SVM | **Bagged RBF ensemble** |
|---|---|---|---|---|
| Validation macro-F1 | 0.829 | 0.699 | 0.925 | **0.942** |
| KDDTest+ accuracy | 74.01% | 73.63% | 76.14% | **76.20%** |
| KDDTest+ macro-F1 | 0.579 | 0.489 | 0.567 | **0.581** |
| Macro precision | 0.707 | 0.683 | **0.874** | 0.855 |
| Detection rate | **63.3%** | 56.3% | 61.8% | 61.9% |
| False-alarm rate | 7.8% | **2.5%** | 2.8% | 2.8% |
| Macro-AUC | **0.897** | 0.879 | 0.855 | 0.854 |
| Model size | 580 weights | 3,366 SVs | 3,386 SVs | 7,567 SVs (10 members) |
| Score 22,544 records (GPU) | **0.08 s** | 0.39 s | 0.41 s | 1.65 s |
| Interpretability | **High** | Low | Low | Lowest |

**2. Statistical significance (9.2)**
- **McNemar's test** (the base paper's own test) compares *which records* two models get right. With a Bonferroni
  correction for 6 comparisons:
  - Ensemble and tuned RBF are **significantly more accurate** than both the Linear SVM and the paper's settings
    (p < 0.0001).
  - **Ensemble vs tuned RBF is not significant** (76 vs 89 disagreements, p = 0.35). They are equally accurate.
  - Linear vs paper's settings is not significant after correction (p = 0.17).
- **Bootstrap (1,000 resamples) for macro-F1:**
  - Ensemble 0.581, 95% CI **0.555–0.606**. The previous project model (0.521) lies **below** this interval.
  - Ensemble vs tuned RBF: **+0.015** (CI 0.002–0.030), better in 99.5% of resamples. Small but real.
  - Ensemble vs Linear SVM: **+0.003** (CI −0.028 to +0.033). **A tie on macro-F1.**
  - Ensemble vs paper's settings: **+0.092** (CI 0.066–0.117).

**3. Trade-offs (9.3)**
- **Performance:** ensemble ≈ Linear SVM on macro-F1. The ensemble is **significantly more accurate** and raises
  **2.8× fewer false alarms**. The Linear SVM detects slightly more attacks and more U2R (0.36 vs 0.21).
- **False alarms matter in practice:** at 7.8%, a network with 1 million normal connections a day would produce
  about **78,000** false alerts with the Linear SVM, against about **28,000** with the ensemble.
- **Complexity and cost:** the ensemble stores the most support vectors and is the slowest to score. On the GPU that
  is still 1.65 s for 22,544 records, i.e. about 13,700 records per second.
- **Interpretability:** the Linear SVM gives one weight per input and class. The RBF models and the ensemble are
  black boxes and need permutation importance (Step 10).

**4. Against the base paper and the previous model (9.4)**
- On data from the **same distribution** as training, our best model reaches **99.58%**, the same level as the
  paper's reported ~99%.
- On the **official** test set: **77.10%** binary accuracy, against 69.52% for the SVM in Tavallaee et al. (2009),
  and **76.20% / 0.581 macro-F1** for 5 classes, against 75.31% / 0.521 for the previous project model.

**5. Final model (9.5): Bagged RBF SVM ensemble (rare-preserving)**
- It was chosen **on the validation part, before KDDTest+ was used**, and KDDTest+ confirmed the choice: it has the
  best test accuracy and macro-F1.
- It is significantly better than the tuned RBF on macro-F1, and it ties the Linear SVM on macro-F1 while being
  significantly more accurate with 2.8× fewer false alarms.
- **When the Linear SVM would be preferable:** if interpretability or catching the most U2R attacks mattered more than
  false alarms, the Linear SVM is the better choice. That is a legitimate operating decision, not a mistake.
```

### Step 9 — Expected output

| Cell | What you should see |
|---|---|
| 165 | One row per model; ensemble 0.9415 validation / 0.5814 test macro-F1; sizes 580 weights · 3,366 · 3,386 · 7,567 SVs |
| 167 | 6 pairs; ensemble vs tuned RBF `p_bonferroni = 1.0` (not significant); both RBF models vs Linear/paper significant |
| 168 | Ensemble macro-F1 0.5814 (CI 0.5551–0.6063); ensemble − Linear +0.0032 (CI −0.028 to 0.033); ensemble − tuned RBF +0.0146 |
| 172 | Context table: paper ~99% (random split) · ours 99.58% (validation) · Tavallaee SVM 69.52% · ours 77.10% binary on KDDTest+ |
| 174 | `Final model: Bagged RBF SVM ensemble`, macro-F1 0.581 (95% CI 0.555–0.606), false-alarm rate 2.82% |

The whole step takes about 20 seconds (McNemar and 1,000 bootstrap resamples).

---

## Step 10 — Feature Importance and Result Interpretation

> Explains **what the final model has learned**: permutation importance (GPU), per-class drivers, Linear SVM
> weights, agreement between importance views, and explanations of individual test predictions. It ends with the
> real-world meaning of the patterns and the association-vs-causation caveat.

### Cell 176 — [Markdown] Step heading

```markdown
## Step 10 — Feature Importance and Result Interpretation
```

### Cell 177 — [Markdown]

```markdown
## 10.1 Permutation importance of the final model
```

### Cell 178 — [Code] Shuffle one feature at a time and measure the drop in macro-F1 (takes about 2 minutes)

```python
# Permutation importance works for any model, including our RBF ensemble (which has no coefficients):
# if shuffling a feature destroys performance, the model relies on it. Measured on the VALIDATION part
# (never used for training), with GPU predictions.
PI_REPEATS = 3
base_pred = fast_predict(FINAL_MODEL, X_val)
base_f1_per_class = precision_recall_fscore_support(y_val, base_pred, labels=range(5), zero_division=0)[2]

rng, pi_rows, t = np.random.default_rng(SEED), [], time.time()
for feat in FINAL_FEATURES:
    for r in range(PI_REPEATS):
        X_perm = X_val.copy()
        X_perm[feat] = rng.permutation(X_perm[feat].to_numpy())
        f1_cls = precision_recall_fscore_support(y_val, fast_predict(FINAL_MODEL, X_perm),
                                                 labels=range(5), zero_division=0)[2]
        pi_rows.append({"feature": feat, "repeat": r,
                        "macro_F1_drop": base_f1_per_class.mean() - f1_cls.mean(),
                        **{c: base_f1_per_class[i] - f1_cls[i] for i, c in enumerate(CLASSES)}})
print(f"{len(FINAL_FEATURES)} features x {PI_REPEATS} repeats = {len(pi_rows)} predictions of "
      f"{len(y_val):,} rows in {time.time() - t:.0f}s | baseline macro-F1 {base_f1_per_class.mean():.4f}")

pi_all = pd.DataFrame(pi_rows)
pi = (pi_all.groupby("feature")
      .agg(macro_F1_drop=("macro_F1_drop", "mean"), std=("macro_F1_drop", "std"), **{c: (c, "mean") for c in CLASSES})
      .sort_values("macro_F1_drop", ascending=False))
pi["type"] = ["derived" if f in DERIVED else "categorical" if f in CATEGORICAL else "original" for f in pi.index]
pi.head(15).round(4)
```

### Cell 179 — [Code]

```python
top = pi.head(20)
type_colors = {"derived": "#DD8452", "categorical": "#55A868", "original": "#4C72B0"}

fig, ax = plt.subplots(figsize=(10, 7))
ax.barh(top.index, top["macro_F1_drop"], xerr=top["std"], capsize=3, color=[type_colors[t] for t in top["type"]])
ax.invert_yaxis()
ax.set_xlabel("drop in validation macro-F1 when the feature is shuffled")
ax.set_title(f"Permutation importance — {FINAL_MODEL_NAME}\n(orange: derived, green: categorical, blue: original)")
plt.tight_layout()
plt.show()

print("Features whose shuffling changes macro-F1 by less than 0.001:",
      pi.index[pi["macro_F1_drop"].abs() < 0.001].tolist())
```

### Cell 180 — [Markdown]

```markdown
## 10.2 Which features drive each class
```

### Cell 181 — [Code]

```python
top15 = pi.head(15).index
fig, ax = plt.subplots(figsize=(9, 8))
sns.heatmap(pi.loc[top15, CLASSES], annot=True, fmt=".3f", cmap="Reds", vmin=0, ax=ax)
ax.set_title("Drop in each class's F1 when the feature is shuffled (validation)")
ax.set_xlabel("class")
ax.set_ylabel("")
plt.tight_layout()
plt.show()

print("Most important feature for each class:")
pd.DataFrame({"feature": pi[CLASSES].idxmax(), "F1_drop": pi[CLASSES].max().round(4)})
```

### Cell 182 — [Markdown]

```markdown
## 10.3 Linear SVM weights: an interpretable cross-check
```

### Cell 183 — [Code]

```python
lin       = MODELS["Linear SVM"]
lin_names = lin.named_steps["prep"].get_feature_names_out()
lin_coef  = pd.DataFrame(lin.named_steps["svm"].coef_, index=CLASSES, columns=lin_names)

fig, axes = plt.subplots(1, 5, figsize=(24, 5))
for ax, cls in zip(axes, CLASSES):
    w = lin_coef.loc[cls].sort_values(ascending=False).head(8)[::-1]
    ax.barh(w.index, w.values, color=CLASS_COLORS[cls])
    ax.set_title(f"{cls}: strongest positive weights")
    ax.tick_params(axis="y", labelsize=8)
plt.suptitle("Linear SVM (one-vs-rest): inputs that push a record TOWARDS each class "
             "(inputs are standardized, so weights are comparable)", y=1.03)
plt.tight_layout()
plt.show()
```

### Cell 184 — [Markdown]

```markdown
## 10.4 Do the three views agree?
```

### Cell 185 — [Code] Permutation importance vs mutual information (Step 4) vs Linear SVM weights

```python
from scipy.stats import spearmanr

def original_feature(col):
    """Map a one-hot column such as 'service_http' back to 'service'."""
    return next((c for c in CATEGORICAL if col.startswith(c + "_")), col)

lin_strength = lin_coef.abs().max(axis=0).groupby(original_feature).max()      # strongest weight in any class

views = pd.DataFrame({
    "permutation_rank": pi["macro_F1_drop"].rank(ascending=False),
    "MI_rank":          mi[FINAL_FEATURES].rank(ascending=False),
    "linear_rank":      lin_strength.reindex(FINAL_FEATURES).rank(ascending=False),
}).astype(int).sort_values("permutation_rank")
views["type"] = pi["type"]

rho_mi,  p_mi  = spearmanr(views["permutation_rank"], views["MI_rank"])
rho_lin, p_lin = spearmanr(views["permutation_rank"], views["linear_rank"])
print(f"Rank agreement with permutation importance (Spearman): MI rho = {rho_mi:.2f} (p = {p_mi:.3f}) | "
      f"Linear SVM weights rho = {rho_lin:.2f} (p = {p_lin:.3f})")
views.head(15)
```

### Cell 186 — [Markdown]

```markdown
## 10.5 Explaining individual test predictions
```

### Cell 187 — [Code] What-if analysis: which single feature changes the model's decision?

```python
num_final = [c for c in FINAL_FEATURES if c not in CATEGORICAL]

def typical(class_id):
    """Typical training record of a class: median for numeric features, most frequent value for categorical ones."""
    rows = X_train_fe[y_train == class_id]
    return {**rows[num_final].median().to_dict(), **{c: rows[c].mode()[0] for c in CATEGORICAL}}

TYPICAL = {i: typical(i) for i in range(5)}
final_test_pred = TEST_PRED[FINAL_MODEL_NAME]
rng = np.random.default_rng(SEED)

def what_if(idx, swap_to):
    """Replace each feature, one at a time, by the typical value of class `swap_to`; return features that flip the prediction."""
    rec  = X_test_fe.iloc[[idx]]
    grid = pd.concat([rec] * len(FINAL_FEATURES), ignore_index=True)
    grid[num_final] = grid[num_final].astype(float)      # medians may be non-integer
    for k, f in enumerate(FINAL_FEATURES):
        grid.loc[k, f] = TYPICAL[swap_to][f]
    new = fast_predict(FINAL_MODEL, grid)
    flips = [f for k, f in enumerate(FINAL_FEATURES) if new[k] != final_test_pred[idx]]
    return ", ".join(f"{f}: {rec.iloc[0][f]} -> {TYPICAL[swap_to][f]}" for f in flips[:4]) or "no single feature"

explain_rows = []
for cls in ["DoS", "Probe", "R2L", "U2R"]:
    k = CLASS_TO_ID[cls]
    hit  = np.where((y_test == k) & (final_test_pred == k))[0]
    miss = np.where((y_test == k) & (final_test_pred == CLASS_TO_ID["Normal"]))[0]
    for outcome, pool, swap in [("detected", hit, CLASS_TO_ID["Normal"]), ("missed (called Normal)", miss, k)]:
        if len(pool) == 0:
            continue
        i = rng.choice(pool)
        explain_rows.append({
            "true class": cls, "attack": test_df["label"].iloc[i],
            "seen in training": test_df["label"].iloc[i] not in novel,
            "outcome": outcome,
            "features that flip the decision": what_if(i, swap),
            "flip means": "-> no longer this attack" if outcome == "detected" else f"-> now detected as {cls}",
        })
pd.set_option("display.max_colwidth", 120)
pd.DataFrame(explain_rows)
```

### Cell 188 — [Markdown] Step 10 observations

```markdown
**Observations**
**1. What the final ensemble relies on (permutation importance, 10.1)**
- **Method:** each feature is shuffled on the validation part, which breaks its link to the class while keeping its
  distribution, and the drop in macro-F1 is measured. This works for any model, including our RBF ensemble, which has
  no coefficients. 105 GPU predictions took 103 s.

| Rank | Feature | Macro-F1 drop | Mainly needed for | Type |
|---|---|---|---|---|
| 1 | `dst_host_same_src_port_rate` | 0.101 | R2L (0.30), U2R | original |
| 2 | `hot` | 0.071 | R2L (0.21), U2R | original |
| 3 | `content_activity` | 0.070 | R2L (0.21), U2R | **derived** |
| 4 | `duration` | 0.065 | R2L (0.30) | original |
| 5 | `root_shell` | 0.054 | **U2R (0.27)** | original |
| 6 | `src_dst_log_ratio` | 0.053 | U2R (0.22) | **derived** |
| 7 | `serror_mean` | 0.046 | **DoS (0.13)**, Normal | **derived** |
| 8 | `diff_srv_rate` | 0.043 | **Probe (0.11)** | original |

- **3 of the top 7 features are derived features from Step 4.** That is direct evidence that feature derivation
  helped the model.
- `zero_payload`, `protocol_type`, `flag` and `srv_diff_host_rate` barely matter (drop < 0.001). This is not because
  they carry no information (`flag = S0` is 98.5% DoS, Step 2), but because their information is **already present
  in other features**. For example `serror_mean` captures the same SYN-error pattern as `flag = S0`, so shuffling one
  of them costs little.

**2. The most important feature for each class (10.2)**

| Class | Key feature | Real-world meaning |
|---|---|---|
| DoS | `serror_mean` | Floods of half-open SYN connections that never complete |
| Probe | `diff_srv_rate` | One source touching many different services: scanning |
| R2L | `dst_host_same_src_port_rate` | Repeated connections from the same source port: scripted login attempts and file transfers |
| U2R | `root_shell` | A root shell obtained on the host: privilege escalation |
| Normal | `serror_mean` (low) | Normal traffic completes its connections |

These match how each attack works, which supports the model being trustworthy: it uses sensible evidence, not
artefacts.

**3. Linear SVM weights (10.3)**
- The interpretable model points to the same domain logic:
  - **R2L:** `service_login`, `service_imap4`, `service_ftp_data` (remote login and file-transfer services)
  - **U2R:** `service_telnet`, `service_ftp` (interactive sessions)
  - **DoS:** `flag_S0`, `zero_payload`, `wrong_fragment`, `protocol_type_icmp` (floods and malformed packets)
  - **Probe:** `flag_RSTOS0` (the connection was reset by the scanner itself)
- These are one-vs-rest weights: they show what separates a class from all the others *for a linear boundary*, not
  stand-alone evidence.

**4. Do the three views agree? (10.4)**
- Only partly: Spearman ρ = −0.19 with mutual information and −0.26 with the linear weights (neither significant).
- They answer **different questions**:
  - **Mutual information:** how much a feature says about the class *on its own*. This is dominated by the large
    classes (Normal and DoS make up 90% of rows).
  - **Permutation importance:** how much *this model* loses without the feature, measured by macro-F1, where each rare
    class counts 20%. It therefore favours R2L/U2R indicators (`hot`, `root_shell`, `content_activity`) that MI
    ranked low because they are rare.
  - **Redundancy:** features with high MI but many substitutes (`flag`, `service`) score low in permutation importance.
- **Lesson:** feature importance depends on the model, the metric and the redundancy among features. No single
  ranking is "the truth".

**5. Explaining individual test predictions (10.5)**
- **Detected `neptune` (DoS) and `satan` (Probe):** no single feature flips the decision. The evidence is spread over
  many features, so the decision is robust.
- **Detected `buffer_overflow` (U2R):** resetting `root_shell` (1 → 0) or `num_compromised` (2 → 0) alone turns it
  into "not U2R". The model's U2R decision hinges on exactly the host-level signs of privilege escalation.
- **Missed `apache2` (unseen DoS):** it would be detected if `duration`, `dst_host_srv_count`,
  `dst_host_same_srv_rate` or `rerror_mean` looked like a typical DoS. This attack holds long connections to one
  web service, unlike the SYN floods the model learned DoS from.
- **Missed `mscan`, `xterm` (unseen) and `guess_passwd` (seen, but only 53 training rows):** no single feature would
  expose them. They resemble normal traffic in many features at once, which is why they are missed (Step 8).

**6. Are the patterns meaningful in the real world?**
- Yes. The features the model relies on correspond to the actual mechanics of each attack family: SYN floods for DoS,
  service sweeps for Probe, scripted logins and file transfers for R2L, root shells for U2R. This agrees with the
  domain description of NSL-KDD's attack categories (Step 1) and with the EDA (Step 2).
- **Limitation:** the model can only recognise attacks that *look like* the training attacks. Attacks that imitate
  normal traffic (`processtable`, `mailbomb`, `snmpgetattack`) stay invisible to all four models.

**7. Association is not causation**
- Permutation importance and model weights show which features the model **uses** to predict. They do not show that a
  feature **causes** an attack, or that changing it would stop one. For example, a high `hot` count is *associated*
  with R2L in this dataset; it is a symptom recorded during attacks, not their cause.
- The what-if analysis (10.5) changes inputs to the **model**, not to real network behaviour. It explains the model's
  decision rule, not how attacks work.
- All patterns are learned from a 1998–1999 simulated network (DARPA / KDD'99 lineage). Modern traffic, which is
  encrypted, cloud-based and IoT-heavy, may relate differently to these features (Tavallaee et al., 2009).
```

### Step 10 — Expected output

| Cell | What you should see |
|---|---|
| 178 | `35 features x 3 repeats = 105 predictions` in about 100 s; baseline macro-F1 0.9415; top feature `dst_host_same_src_port_rate` (0.1014) |
| 179 | Near-zero importance: `zero_payload`, `protocol_type`, `flag`, `srv_diff_host_rate` |
| 181 | Key feature per class: Normal/DoS `serror_mean`, Probe `diff_srv_rate`, R2L `dst_host_same_src_port_rate`, U2R `root_shell` |
| 183 | 5 bar charts; e.g. R2L led by `service_login` / `service_imap4`, Probe by `flag_RSTOS0` |
| 185 | Spearman: MI rho = −0.19, linear rho = −0.26; derived features at permutation ranks 3, 6, 7 |
| 187 | 8 explained test records; e.g. detected `buffer_overflow` flips on `root_shell: 1 -> 0` |

The whole step takes about 2 minutes, almost all of it in Cell 178.

---


