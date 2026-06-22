"""Main orchestrator class for substation data preparation."""

import pandas as pd
from typing import Dict, Any, Optional

from substation_workflow.column_handler import detect_column_types, convert_column_values
from substation_workflow.resampler import resample
from substation_workflow.create_labels import create_normal_flag
from substation_workflow.data_split import split_sub_data
from predist_database import PredistDB, Device, Substation, SystemMetaData, Manufacturer, Operator
from substation_workflow.get_db_data import DBData

class SubstationDataPreparer:
    """
    Orchestrates data preparation for any substation.
    
    Accepts pre-filtered incident and maintenance DataFrames
    (output of SubstationData.scan()).
    
    Parameters:
    -----------
    db : database connection object
    df_incidents : pd.DataFrame
        Filtered incident report (from SubstationData.scan()).
    df_maintenance : pd.DataFrame
        Filtered maintenance report (from SubstationData.scan()).
    resample_freq : str
        Resample frequency (default "10min").
    inc_before_hours : int
        Hours before incident to mark abnormal (default 48).
    inc_after_hours : int
        Hours after incident to mark abnormal (default 24).
    task_before_hours : int
        Hours before maintenance to mark abnormal (default 24).
    task_after_hours : int
        Hours after maintenance to mark abnormal (default 4).
    train_frac : float
        Fraction of normal data for training (default 0.8).
    
    Usage:
    ------
    >>> # After scanning
    >>> scanner = SubstationData(df_inc, df_mnt, op_ranges)
    >>> df_summary, df_inc_filt, df_mnt_filt = scanner.scan()
    >>>
    >>> # Prepare any substation
    >>> preparer = SubstationDataPreparer(db, df_inc_filt, df_mnt_filt)
    >>> result = preparer.prepare("FUG7053")
    >>> result["train_data"]   # → feed to preprocessor + autoencoder
    >>> result["test_data"]    # → feed to preprocessor + scoring
    """

    def __init__(
        self,
        db_data,
        substation_name=str,
        df_incidents: Optional[pd.DataFrame]=None,
        df_maintenance: Optional[pd.DataFrame]=None,
        resample_freq: Optional[str] = "10min",
        inc_before_hours: int = 48,
        inc_after_hours: int = 24,
        task_before_hours: int = 24,
        task_after_hours: int = 4,
        train_frac: float = 0.8,
    ):
        self.db_data = db_data
        self.substation_name  = substation_name 
        self.df_incidents     = df_incidents if df_incidents is not None else pd.DataFrame()
        self.df_maintenance   = df_maintenance  if df_maintenance is not None else pd.DataFrame()
        self.resample_freq    = resample_freq
        self.inc_before_hours = inc_before_hours
        self.inc_after_hours  = inc_after_hours
        self.task_before_hours = task_before_hours
        self.task_after_hours  = task_after_hours
        self.train_frac       = train_frac

    def prepare(self) -> Dict[str, Any]:
        """
        Prepare data for a single substation.
        
        Steps:
            1. Load operational data from DB instance
            2. Detect column types (naming convention)
            3. Convert values (strings → numeric)
            4. Set index + resample
            5. Create normal flag (filters per substation internally)
            6. Train/test split (80/20 normal + all abnormal to test)
        
        Parameters:
        -----------
        substation_name : str
            Name of the substation (e.g., "FUG7053").
        
        Returns:
        --------
        Dict with:
            - train_data: normal data for training (first 80% of normal)
            - test_data: last 20% normal + all abnormal (sorted by time)
            - test_flag: normal flag for test rows
            - normal_flag: full normal flag
            - resampled_data: full resampled data
            - col_types: detected column types
            - split_method: description of split
        """
        print(f"\n{'='*60}")
        print(f"  Preparing: {self.substation_name}")
        print(f"{'='*60}")

       

        print("\n── Step 1: Loading operational data")
        op_data = self.db_data.get_operational_data(self.substation_name)

        if len(op_data) == 0:
            raise ValueError(f"No operational data for {self.substation_name.substation_name}")

        print(f"  Shape: {op_data.shape}")

        # ── 2. Detect column types ────────────────────────────
        print("\n── Step 2: Detecting column types")
        col_types = detect_column_types(op_data, timestamp_col="time_stamp")

        # ── 3. Convert values ─────────────────────────────────
        print("\n── Step 3: Converting values")
        op_data = convert_column_values(op_data, col_types)

        # ── 4. Set index + resample ───────────────────────────
        print("\n── Step 4: Resampling")
        op_data = op_data.set_index("time_stamp")
        #op_data.index.name = "time_stamp"
        # ── 4. Resample (OPTIONAL) ───────────────────────────
        if self.resample_freq is not None:
            print(f"\n── Step 4: Resampling @ {self.resample_freq}")
            processed_data = resample(op_data, col_types, freq=self.resample_freq)
        else:
            print("\n── Step 4: Resampling SKIPPED (resample_freq=None)")
            processed_data = op_data
            col_types = col_types  # still return detected types

        # ── 5. Create normal flag ─────────────────────────────
        print("\n── Step 5: Creating normal flag")
        normal_flag = create_normal_flag(
            data              = processed_data,
            incidents         = self.df_incidents,
            tasks             = self.df_maintenance,
            substation_name   = self.substation_name,
            inc_before_hours  = self.inc_before_hours,
            inc_after_hours   = self.inc_after_hours,
            task_before_hours = self.task_before_hours,
            task_after_hours  = self.task_after_hours,
        )

        # ── 6. split ─────────────────────────────────
        print("\n── Step 6: Train/test split")
        split_result = split_sub_data(
            resampled_data = processed_data,
            normal_flag    = normal_flag,
            train_frac     = self.train_frac,
        )

        # ── Summary ───────────────────────────────────────────
        print(f"\n── Summary ─────────────────────────────────────────")
        print(f"  Train data shape : {split_result['train_data'].shape}")
        print(f"  Test data shape  : {split_result['test_data'].shape}")
        print(f"{'='*60}\n")

        return {
            "train_data":      split_result["train_data"],
            "test_data":       split_result["test_data"],
            "test_flag":       split_result["test_flag"],
            "normal_flag":     normal_flag,
        
        }