"""Detect column types and convert values based on naming convention."""

import numpy as np
import pandas as pd
from typing import Dict, List


def detect_column_types(
    df: pd.DataFrame,
    timestamp_col: str = "time_stamp",
) -> Dict[str, List[str]]:
    """
    Auto-detect column types using standardized naming convention.
    
    Rules:
        - Ends with "_st_sp"              → BINARY (state setpoint)
        - Contains "_mode"                → MODE (categorical)
        - Contains "mtr_energy" or "mtr_vol" → COUNTER (cumulative)
        - Everything else                 → SENSOR (continuous)
    
    Parameters:
    -----------
    df : pd.DataFrame
        Raw operational data.
    timestamp_col : str
        Timestamp column to exclude from detection.
    
    Returns:
    --------
    Dict with keys: "counter", "binary", "mode", "sensor"
    """
    counters = []
    binary   = []
    mode     = []
    sensors  = []

    for col in df.columns:
        if col == timestamp_col:
            continue

        col_lower = col.lower()

        if col_lower.endswith("_st_sp"):
            binary.append(col)
        elif "_mode" in col_lower:
            mode.append(col)
        elif "mtr_energy" in col_lower or "mtr_vol" in col_lower:
            counters.append(col)
        else:
            sensors.append(col)

    result = {
        "counter": counters,
        "binary":  binary,
        "mode":    mode,
        "sensor":  sensors,
    }

    total = sum(len(v) for v in result.values())
    print(f"  Column Types Detected ({total} columns):")
    for ctype, cols in result.items():
        print(f"    {ctype.upper():>8} ({len(cols):>2}): {cols}")

    return result


def convert_column_values(
    df: pd.DataFrame,
    col_types: Dict[str, List[str]],
) -> pd.DataFrame:
    """
    Convert string/bool values to numeric based on column type.
    
    Only maps if values are strings/booleans — skips if already numeric.
    
    Mappings:
        MODE columns: {'Nacht': -1, 'Standby': 0, 'Tag': 1}
        BINARY columns: {False: 0, True: 1} / {'AUS': 0, 'EIN': 1}
    
    Parameters:
    -----------
    df : pd.DataFrame
        Operational data with detected column types.
    col_types : dict
        Output from detect_column_types().
    
    Returns:
    --------
    pd.DataFrame with converted values.
    """
    df = df.copy()

    mode_map       = {"Nacht": -1, "Standby": 0, "Tag": 1}
    binary_map_str = {"AUS": 0, "EIN": 1}

    # ── MODE columns ──────────────────────────────────────────
    for col in col_types["mode"]:
        if col not in df.columns:
            continue

        if df[col].dtype in ["int64", "int32", "float64"]:
            continue

        df[col] = df[col].map(mode_map).astype("Int32")
        print(f"  {col}: mapped mode → Int32")

    # ── BINARY columns ────────────────────────────────────────
    for col in col_types["binary"]:
        if col not in df.columns:
            continue

        if df[col].dtype in ["int64", "int32", "float64"]:
            continue

        if df[col].dtype == "bool":
            df[col] = df[col].astype("int64")
            print(f"   {col}: bool → int64")
            continue

        unique_vals = set(df[col].dropna().unique())

        if unique_vals.issubset({True, False}):
            df[col] = df[col].map({False: 0, True: 1}).astype("Int32")
            print(f"   {col}: True/False → Int32")
        elif unique_vals.issubset({"EIN", "AUS"}):
            df[col] = df[col].map(binary_map_str).astype("Int32")
            print(f"   {col}: EIN/AUS → Int32")
        else:
            print(f"   {col}: unexpected values {unique_vals}")

    return df