import pandas as pd
import numpy as np
from typing import Dict, Any


def split_sub_data(
    resampled_data: pd.DataFrame,
   # substation_name: str,
    normal_flag: pd.Series = None,
    train_frac: float = 0.8,
) -> Dict[str, Any]:
    """
    Temporal split of normal data + all abnormal goes to test.

    Logic:
        Case 1 — normal_flag provided:
            1. Extract all normal-flagged rows (temporally ordered)
            2. First 80% normal → TRAIN
            3. Last 20% normal + ALL abnormal → TEST (sorted by time)

        Case 2 — no normal_flag (all data assumed normal):
            1. All data treated as normal
            2. First 80% → TRAIN
            3. Last 20% → TEST

    Parameters:
    -----------
    resampled_data : pd.DataFrame
        Full resampled data with DatetimeIndex.
    substation_name : str
        Target substation.
    normal_flag : pd.Series, optional
        Boolean flag (True=normal, False=abnormal).
        If None, all data is assumed normal.
    train_frac : float
        Fraction of normal data for training (default 0.8).

    Returns:
    --------
    Dict with:
        - train_data     : first 80% of normal data
        - test_data      : last 20% normal + all abnormal (sorted by index)
        - test_flag      : normal flag for test rows (all True if assumed normal)
        - assumed_normal : bool indicating if all data was assumed normal
    """

    # ── Case 2: No normal flag → assume all data is normal ────
    if normal_flag is None:
        print(f"   No normal flag provided for {substation_name}.")

        n_normal = len(resampled_data)
        cutoff_idx = int(n * train_frac)

        train_data = resampled_data.iloc[:cutoff_idx]
        test_data  = resampled_data.iloc[cutoff_idx:]

        print(f"  {substation_name}:")
        print(f"    Train               : {len(train_data)} rows")
        print(f"    Test                : {len(test_data)} rows (all normal)")

        return {
            "train_data"     : train_data,
            "test_data"      : test_data,
        }

    # ── Case 1: Normal flag provided ──────────────────────────
    normal_data   = resampled_data[normal_flag == True]
    abnormal_data = resampled_data[normal_flag == False]

    # ── Temporal split of normal data ─────────────────────────
    n_normal   = len(normal_data)
    cutoff_idx = int(n_normal * train_frac)

    train_data  = normal_data.iloc[:cutoff_idx]
    test_normal = normal_data.iloc[cutoff_idx:]

    # ── Combine test: held-out normal + all abnormal ──────────
    test_data = pd.concat([test_normal, abnormal_data]).sort_index()
    test_flag = normal_flag[test_data.index]

    # ── Diagnostics ───────────────────────────────────────────
    n_test_normal   = len(test_normal)
    n_test_abnormal = len(abnormal_data)
    n_test_total    = len(test_data)

    
    print(f"    Assumed normal only : False")
    print(f"    Train               : {len(train_data)} rows (normal only)")
    print(f"    Test total          : {n_test_total} rows")
    print(f"      - Normal          : {n_test_normal} ({n_test_normal/n_test_total*100:.1f}%)")
    print(f"      - Abnormal        : {n_test_abnormal} ({n_test_abnormal/n_test_total*100:.1f}%)")

    return {
        "train_data"     : train_data,
        "test_data"      : test_data,
        "test_flag"      : test_flag,
    }