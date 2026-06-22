import pandas as pd
from typing import Set, Tuple, Dict, Any
from tqdm import tqdm


import pandas as pd
from typing import Tuple
from tqdm import tqdm


class SubstationData:
    """
    Scan substations for incident/maintenance coverage.
    """

    def __init__(
        self,
        df_incidents: pd.DataFrame,
        df_maintenance: pd.DataFrame,
        op_ranges: pd.DataFrame,  # output of DBData.get_operational_ranges()
        incident_time_col: str = "Meldungseingang",       # report time
        maintenance_time_col: str = "Durchgeführt am",     # task completed time
        substation_col: str = "Objekt_clean",              # clean substation name
    ):
        self.df_incidents = df_incidents
        self.df_maintenance = df_maintenance
        self.op_ranges = op_ranges.set_index("substation_name")
        self.incident_time_col = incident_time_col
        self.maintenance_time_col = maintenance_time_col
        self.substation_col = substation_col

        # Pre-group once (important for performance)
        self._inc_dict = {k: v for k, v in df_incidents.groupby(substation_col)}
        self._mnt_dict = {k: v for k, v in df_maintenance.groupby(substation_col)}

    def scan(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Scan all substations with operational data and return:
          - summary DataFrame (includes substations with no incidents, no
            maintenance, or neither — flagged via has_incidents/has_maintenance)
          - filtered incident report
          - filtered maintenance report
        """

        subs_to_scan = list(self.op_ranges.index)  # all substations with op data

        results = []
        kept_substations = []

        for sub_name in tqdm(subs_to_scan, desc="Scanning substations", unit="sub"):

            inc_sub = self._inc_dict.get(sub_name, pd.DataFrame())
            mnt_sub = self._mnt_dict.get(sub_name, pd.DataFrame())

            try:
                op_start = self.op_ranges.loc[sub_name, "op_start"]
                op_end = self.op_ranges.loc[sub_name, "op_end"]
                op_days = (op_end - op_start).days

                # Incident coverage
                inc_ts = inc_sub[self.incident_time_col] if not inc_sub.empty else pd.Series(dtype="datetime64[ns]")
                n_inc_total = len(inc_ts)
                n_inc_in = int(((inc_ts >= op_start) & (inc_ts <= op_end)).sum())
                inc_in_pct = round((n_inc_in / n_inc_total) * 100, 1) if n_inc_total else 0.0

                # Maintenance coverage
                mnt_ts = mnt_sub[self.maintenance_time_col] if not mnt_sub.empty else pd.Series(dtype="datetime64[ns]")
                n_mnt_total = len(mnt_ts)
                n_mnt_in = int(((mnt_ts >= op_start) & (mnt_ts <= op_end)).sum())
                mnt_in_pct = round((n_mnt_in / n_mnt_total) * 100, 1) if n_mnt_total else 0.0

                kept_substations.append(sub_name)

                results.append({
                    "substation": sub_name,
                    "op_start": op_start,
                    "op_end": op_end,
                    "op_days": op_days,
                    "n_inc_total": n_inc_total,
                    "n_inc_in": n_inc_in,
                    "inc_in_pct": inc_in_pct,
                    "n_mnt_total": n_mnt_total,
                    "n_mnt_in": n_mnt_in,
                    "mnt_in_pct": mnt_in_pct,
                    "has_incidents": n_inc_total > 0,
                    "has_maintenance": n_mnt_total > 0,
                })

            except Exception as e:
                tqdm.write(f"Skipping {sub_name}: {e}")

        # ── Final outputs ──────────────────────────────────────
        df_summary = (
            pd.DataFrame(results)
            .sort_values(
                by=["inc_in_pct", "mnt_in_pct"],
                ascending=[False, False],
            )
            .reset_index(drop=True)
        )

        df_incidents_filtered = self.df_incidents[
            self.df_incidents[self.substation_col].isin(kept_substations)
        ].copy()

        df_maintenance_filtered = self.df_maintenance[
            self.df_maintenance[self.substation_col].isin(kept_substations)
        ].copy()

        return df_summary, df_incidents_filtered, df_maintenance_filtered