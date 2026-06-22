from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
import pandas as pd#
from predist_database import PredistDB, Device, Substation, SystemMetaData, Manufacturer, Operator


class DBData:
    def __init__(self, db):
        self.db = db

    def get_valid_substations(self):
        smd = SystemMetaData(self.db)
        return set(smd.get_substations()["substation_name"])

    def get_operational_data(self, substation_name: str, **kwargs) -> pd.DataFrame:

        return Substation(self.db, substation_name=substation_name).get_operational_data(**kwargs)

    def get_operational_ranges(
        self,
        max_workers: int = 8,
    ) -> pd.DataFrame:
        valid_subs = self.get_valid_substations()

        def _range(sub):
            df = self.get_operational_data(sub,columns_to_select=["time_stamp"])
            return None if df.empty else {
                "substation_name": sub,
                "op_start": df["time_stamp"].min(),
                "op_end": df["time_stamp"].max(),
            }

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            records = [r for r in ex.map(_range, valid_subs) if r is not None]

        return pd.DataFrame(records)