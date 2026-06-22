"""Smart resampling based on detected column types."""

import numpy as np
import pandas as pd
from typing import Dict, List


def resample(
    df: pd.DataFrame,
    col_types: Dict[str, List[str]],
    freq: str = "10min",
) -> pd.DataFrame:
    """
    Resample with correct aggregation per column type.
    
    Rules:
        sensor  → mean (average reading in window)
        counter → last (end-of-window cumulative value)
        binary  → max  (ON at any point → ON for window)
        mode    → mode (most frequent state in window)
    
    Parameters:
    -----------
    df : pd.DataFrame
        Operational data with DatetimeIndex.
    col_types : dict
        Output from detect_column_types().
    freq : str
        Resample frequency (default "10min").
    
    Returns:
    --------
    pd.DataFrame resampled at specified frequency.
    """
    agg_dict = {}
    agg_dict.update({col: "mean" for col in col_types["sensor"] if col in df.columns})
    agg_dict.update({col: "last" for col in col_types["counter"] if col in df.columns})
    agg_dict.update({col: "max"  for col in col_types["binary"] if col in df.columns})

    # Mode requires lambda
    for col in col_types["mode"]:
        if col in df.columns:
            agg_dict[col] = lambda x, c=col: (
                x.mode().iloc[0]
                if len(x) > 0 and len(x.mode()) > 0
                else np.nan
            )

    df_resampled = df.resample(freq).agg(agg_dict)

    print(f"  Resampled: {df.shape} → {df_resampled.shape} @ {freq}")

    return df_resampled