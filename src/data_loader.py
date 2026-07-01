"""
data_loader.py
==============
Downloads the Marquette NFP dataset (Fehring et al., 2012) from the public
e-Publications repository, cleans it, and returns one row per cycle with the
columns needed for peak day prediction.

Reference
---------
Fehring, R. J. (2012). Menstrual Cycle Data. Randomized Comparison of Two
Internet-Supported Methods of Natural Family Planning. Dataset 7.
https://epublications.marquette.edu/data_nfp/7
"""

import os
import requests
import pandas as pd
import numpy as np

# Public direct download URL for the CSV additional file
DATA_URL = (
    "https://epublications.marquette.edu/cgi/viewcontent.cgi"
    "?filename=0&article=1007&context=data_nfp&type=additional"
)

# Columns we will rename to friendlier names
RENAME_MAP = {
    "ClientID":                 "subject_id",
    "CycleNumber":              "cycle_num",
    "Group":                    "study_group",
    "CycleWithPeakorNot":       "has_peak",
    "ReproductiveCategory":     "repro_cat",
    "LengthofCycle":            "cycle_length",
    "MeanCycleLength":          "mean_cycle_length",
    "EstimatedDayofOvulation":  "peak_day",
    "LengthofLutealPhase":      "luteal_length",
    "FirstDayofHigh":           "first_high_day",
    "Age":                      "age",
}

# Minimum usable cycle requirements
MIN_CYCLE_LENGTH = 15
MAX_CYCLE_LENGTH = 50
MIN_PEAK_DAY     = 5
MAX_PEAK_DAY     = 40
MIN_LUTEAL       = 5
MAX_LUTEAL       = 25


def download_csv(data_dir: str, force: bool = False) -> str:
    """
    Download the dataset CSV to data_dir/FedCycleData.csv unless it already
    exists. Returns the local file path.

    Parameters
    ----------
    data_dir : str
        Directory where the CSV will be saved.
    force : bool
        If True, re-download even if file already exists.

    Returns
    -------
    str
        Absolute path to the local CSV file.
    """
    os.makedirs(data_dir, exist_ok=True)
    local_path = os.path.join(data_dir, "FedCycleData.csv")

    if os.path.exists(local_path) and not force:
        print(f"[data_loader] Using cached dataset at {local_path}")
        return local_path

    print(f"[data_loader] Downloading dataset from Marquette e-Publications ...")
    response = requests.get(DATA_URL, timeout=60)
    response.raise_for_status()

    with open(local_path, "wb") as f:
        f.write(response.content)

    print(f"[data_loader] Saved to {local_path} ({len(response.content) // 1024} KB)")
    return local_path


def load_and_clean(data_dir: str, force_download: bool = False) -> pd.DataFrame:
    """
    Load the raw CSV, rename columns, cast types, and apply quality filters.

    Keeps only cycles where:
      - A peak day was identified (has_peak == 1)
      - Cycle length is in [15, 50]
      - Peak day is in [5, 40]
      - Luteal phase length is in [5, 25]

    Returns a DataFrame with one row per usable cycle.

    Parameters
    ----------
    data_dir : str
        Directory to store / read the CSV.
    force_download : bool
        If True, re-download even if already cached.

    Returns
    -------
    pd.DataFrame
        Cleaned cycle level dataset.
    """
    csv_path = download_csv(data_dir, force=force_download)

    # The CSV has a BOM; use encoding="utf-8-sig" to strip it
    raw = pd.read_csv(csv_path, encoding="utf-8-sig", low_memory=False)

    # Keep only the columns we need
    cols_to_keep = list(RENAME_MAP.keys())
    available    = [c for c in cols_to_keep if c in raw.columns]
    df = raw[available].copy()
    df = df.rename(columns=RENAME_MAP)

    # Coerce numeric columns; non-numeric entries become NaN
    numeric_cols = [
        "cycle_num", "has_peak", "repro_cat",
        "cycle_length", "mean_cycle_length",
        "peak_day", "luteal_length",
        "first_high_day", "age",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Derive follicular phase length for later use
    # follicular = peak_day - 1  (day 1 of cycle to day of peak)
    df["follicular_length"] = df["peak_day"] - 1

    # Sort by subject and cycle number
    df = df.sort_values(["subject_id", "cycle_num"]).reset_index(drop=True)

    n_raw = len(df)

    # Filter: only cycles with a identified peak
    df = df[df["has_peak"] == 1]

    # Filter: plausible ranges
    df = df[
        df["cycle_length"].between(MIN_CYCLE_LENGTH, MAX_CYCLE_LENGTH) &
        df["peak_day"].between(MIN_PEAK_DAY, MAX_PEAK_DAY) &
        df["luteal_length"].between(MIN_LUTEAL, MAX_LUTEAL)
    ]

    # Drop rows still missing any of the core three columns
    df = df.dropna(subset=["cycle_length", "peak_day", "luteal_length"])

    n_clean = len(df)
    n_subjects = df["subject_id"].nunique()
    print(
        f"[data_loader] Raw rows: {n_raw} | After cleaning: {n_clean} cycles "
        f"across {n_subjects} subjects"
    )

    return df.reset_index(drop=True)


def build_subject_split(
    df: pd.DataFrame,
    test_fraction: float = 0.20,
    min_cycles_per_subject: int = 2,
    random_seed: int = 42,
) -> tuple[list, list]:
    """
    Split subjects into train and test groups.

    Only subjects with at least min_cycles_per_subject usable cycles are
    eligible. The split is random (seeded) at the subject level so no subject
    appears in both sets, preventing temporal leakage.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned cycle dataset from load_and_clean().
    test_fraction : float
        Fraction of subjects to hold out for testing.
    min_cycles_per_subject : int
        Minimum number of clean cycles a subject must have to be included.
    random_seed : int
        Random seed for reproducibility.

    Returns
    -------
    tuple[list, list]
        (train_subjects, test_subjects) lists of subject_id values.
    """
    # Count usable cycles per subject
    cycle_counts = df.groupby("subject_id")["cycle_num"].count()
    eligible = cycle_counts[cycle_counts >= min_cycles_per_subject].index.tolist()

    rng = np.random.default_rng(random_seed)
    rng.shuffle(eligible)

    n_test = max(1, int(len(eligible) * test_fraction))
    test_subjects  = eligible[:n_test]
    train_subjects = eligible[n_test:]

    print(
        f"[data_loader] Subject split: {len(train_subjects)} train | "
        f"{len(test_subjects)} test (seed={random_seed})"
    )
    return list(train_subjects), list(test_subjects)
