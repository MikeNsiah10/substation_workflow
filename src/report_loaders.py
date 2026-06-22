import re
import pandas as pd
from pathlib import Path


class ReportLoader:
    """Load and clean incident/maintenance reports with shared substation logic."""

    @staticmethod
    def clean_objekt(value):
        if pd.isna(value):
            return None
        text = str(value).strip().upper()
        text = re.sub(r"[^A-Z0-9]", "", text)
        if text.startswith("HA"):
            text = "FUG" + text[2:]
        if not text.startswith("FUG"):
            return None
        digits = text[3:]
        if not digits.isdigit():
            return None
        digits = digits.zfill(4) if len(digits) < 4 else digits[-4:]
        return "FUG" + digits

    @classmethod
    def _extract_fug(cls, value):
        if pd.isna(value):
            return None
        match = re.search(r'FUG\d+', str(value).upper())
        return cls.clean_objekt(match.group()) if match else None

    @staticmethod
    def _read_excel(path):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        return pd.read_excel(path)

    @staticmethod
    def _summary(df, clean_col, label):
        print(f"{df[clean_col].isna().sum()} rows could not be mapped")
        print(f"{df[clean_col].nunique()} unique substations")
        print(f"{label} loaded: {len(df)} rows, {df[clean_col].nunique()} substations")

    @classmethod
    def load_incident_report(
        cls,
        path,
        timestamp_col="Meldungseingang",
        substation_col="Objekt",
        fehlmeldung_col="Fehlmeldung",
        clean_substation_col="Objekt_clean",
        verbose=True,
    ):
        df = cls._read_excel(path)

        if fehlmeldung_col not in df.columns:
            raise KeyError(f"Column '{fehlmeldung_col}' not found. Available: {df.columns.tolist()}")
        df = df[df[fehlmeldung_col] == "Nein"].copy()

        if timestamp_col not in df.columns:
            raise KeyError(f"Timestamp column '{timestamp_col}' not found. Available: {df.columns.tolist()}")
        df[timestamp_col] = pd.to_datetime(df[timestamp_col], errors="coerce")

        if substation_col not in df.columns:
            raise KeyError(f"Substation column '{substation_col}' not found. Available: {df.columns.tolist()}")
        df[clean_substation_col] = df[substation_col].apply(cls.clean_objekt)

        n_before = len(df)
        df = df.dropna(subset=[timestamp_col, clean_substation_col]).copy()
        if verbose:
            print(f"Dropped {n_before - len(df)} rows with missing timestamp or substation")
            cls._summary(df, clean_substation_col, "Incident report")

        return df

    @classmethod
    def load_maintenance_report(
        cls,
        path,
        timestamp_col="Durchgeführt am",
        substation_col="Bezeichnung",
        status_col="Status",
        status_value="Durchgeführt",
        clean_substation_col="Objekt_clean",
        verbose=True,
    ):
        df = cls._read_excel(path)

        if status_col not in df.columns:
            raise KeyError(f"Status column '{status_col}' not found. Available: {df.columns.tolist()}")
        df = df[df[status_col] == status_value].copy()
        if verbose:
            print(f"After keeping completed tasks: {len(df):,}")

        if timestamp_col not in df.columns:
            raise KeyError(f"Timestamp column '{timestamp_col}' not found. Available: {df.columns.tolist()}")
        df[timestamp_col] = pd.to_datetime(df[timestamp_col], errors="coerce")

        if substation_col not in df.columns:
            raise KeyError(f"Substation column '{substation_col}' not found. Available: {df.columns.tolist()}")
        df[clean_substation_col] = df[substation_col].apply(cls._extract_fug)

        n_before = len(df)
        df = df.dropna(subset=[clean_substation_col]).copy()
        if verbose:
            print(f"{n_before - len(df)} rows could not be mapped")
            cls._summary(df, clean_substation_col, "Maintenance report")

        return df