"""Create normal/abnormal flags based on incident and maintenance windows."""

import pandas as pd
from typing import Optional
import numpy as np
from typing import Optional


def create_normal_flag(
    data: pd.DataFrame,
    incidents: Optional[pd.DataFrame]=None,
    tasks:  Optional[pd.DataFrame]=None,
    substation_name: str= None,   # ✅ now REQUIRED
    substation_col: str = "Objekt_clean",
    incident_time_col: str = "Meldungseingang",
    task_time_col: str = "Durchgeführt am",
    inc_before_hours: int = 48,
    inc_after_hours: int = 24,
    task_before_hours: int = 24,
    task_after_hours: int = 4,
) -> pd.Series:
    """
    Create boolean normal flag for ONE substation (safe version).

    REQUIREMENT:
        substation_id must be provided to avoid cross-substation contamination.

    Returns:
        pd.Series (True = normal, False = abnormal)
    """

    # ─────────────────────────────────────────────
    # 0. Safety check (CRITICAL ✅)
    # ─────────────────────────────────────────────
    if substation_name is None:
        raise ValueError(
            "substation_name must be provided — incidents/tasks contain multiple substations"
        )

    # ─────────────────────────────────────────────
    # 1. Filter incidents & tasks PER substation ✅
    # ─────────────────────────────────────────────
    # ─────────────────────────────────────────────
# 1. Filter incidents & tasks PER substation ✅
# ─────────────────────────────────────────────
    if incidents is not None and len(incidents) > 0:
        incidents = incidents[incidents[substation_col] == substation_name].copy()
    else:
        incidents = pd.DataFrame()

    if tasks is not None and len(tasks) > 0:
        tasks = tasks[tasks[substation_col] == substation_name].copy()
    else:
        tasks = pd.DataFrame()
    # ─────────────────────────────────────────────
    # 2. Ensure datetime format ✅
    # ─────────────────────────────────────────────
    if len(incidents) > 0:
        incidents[incident_time_col] = pd.to_datetime(incidents[incident_time_col])

    if len(tasks) > 0:
        tasks[task_time_col] = pd.to_datetime(tasks[task_time_col])

    # ─────────────────────────────────────────────
    # 3. Define windows
    # ─────────────────────────────────────────────
    INC_BEFORE  = pd.Timedelta(hours=inc_before_hours)
    INC_AFTER   = pd.Timedelta(hours=inc_after_hours)
    TASK_BEFORE = pd.Timedelta(hours=task_before_hours)
    TASK_AFTER  = pd.Timedelta(hours=task_after_hours)

    # ─────────────────────────────────────────────
    # 4. Initialize flag
    # ─────────────────────────────────────────────
    normal_flag = pd.Series(True, index=data.index)

    # ─────────────────────────────────────────────
    # 5. Incident masking
    # ─────────────────────────────────────────────
    n_inc_masked = 0

    if len(incidents) > 0 and incident_time_col in incidents.columns:
        for t in incidents[incident_time_col].dropna():
            start = t - INC_BEFORE
            end   = t + INC_AFTER

            mask = (data.index >= start) & (data.index <= end)
            n_mask = mask.sum()

            if n_mask > 0:
                normal_flag[mask] = False
                n_inc_masked += n_mask

    # ─────────────────────────────────────────────
    # 6. Maintenance masking
    # ─────────────────────────────────────────────
    n_mnt_masked = 0

    if len(tasks) > 0 and task_time_col in tasks.columns:
        for t in tasks[task_time_col].dropna():
            start = t - TASK_BEFORE
            end   = t + TASK_AFTER

            mask = (data.index >= start) & (data.index <= end)
            n_mask = mask.sum()

            if n_mask > 0:
                normal_flag[mask] = False
                n_mnt_masked += n_mask

    # ─────────────────────────────────────────────
    # 7. Diagnostics
    # ─────────────────────────────────────────────
    if normal_flag.all():
        print(f"⚠️ {substation_name}: No rows masked — all data labeled normal")

    n_total = len(normal_flag)
    n_normal = normal_flag.sum()
    n_abnormal = (~normal_flag).sum()

    print(
        f"{substation_name} → "
        f"{n_normal} normal ({n_normal/n_total*100:.1f}%), "
        f"{n_abnormal} abnormal ({n_abnormal/n_total*100:.1f}%) | "
        f"inc_masked={n_inc_masked}, mnt_masked={n_mnt_masked}"
    )

    return normal_flag