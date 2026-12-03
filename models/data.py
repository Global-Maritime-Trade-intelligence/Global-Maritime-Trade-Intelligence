"""Loaders for the cleaned datasets. Every function returns a fresh DataFrame."""
from pathlib import Path

import pandas as pd

PROCESSED = Path(__file__).resolve().parent.parent / "Datasets" / "processed"

PORTWATCH_COLUMNS = ["portid", "portname", "date", "portcalls", "portcalls_container", "portcalls_dry_bulk",
                     "portcalls_general_cargo", "portcalls_tanker", "portcalls_roro"]


def _csv(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(PROCESSED / name, low_memory=False, **kw)


def load_seaborne() -> pd.DataFrame:
    """Seaborne trade (UNCTAD) with the cargo type split into cargo + flow.

    Columns: Year, Economy, Cargo_type, Trade_thousand_tonnes, cargo, flow, Mt
    """
    df = _csv("SeaborneTrade_Cleaned.csv")
    parts = df.Cargo_type.str.extract(r"^(.*?)\s+(loaded|discharged)$")
    df["cargo"] = parts[0]
    df["flow"] = parts[1]
    df["Mt"] = df.Trade_thousand_tonnes / 1000.0  # million tonnes
    return df.dropna(subset=["cargo", "flow"]).reset_index(drop=True)


def load_teu_all() -> pd.DataFrame:
    """Container throughput for the world, groupings and countries (has `level` and `Code`)."""
    return _csv("TEU_clean.csv")


def load_teu_country() -> pd.DataFrame:
    df = _csv("TEU_country_cleaned.csv")
    return df.dropna(subset=["TEU", "ISO3"]).reset_index(drop=True)


def load_lsci() -> pd.DataFrame:
    df = _csv("LSCI_quarterly_cleaned.csv", parse_dates=["Date"])
    return df.dropna(subset=["LSCI", "ISO3"]).reset_index(drop=True)


def load_fleet_country() -> pd.DataFrame:
    df = _csv("fleet_country.csv")
    df["DWT_k"] = pd.to_numeric(df.DWT_k, errors="coerce")
    return df[df.level == "country"].reset_index(drop=True)


def load_cppi() -> pd.DataFrame:
    return _csv("CPPI_cleaned.csv")


def load_cppi_long() -> pd.DataFrame:
    return _csv("CPPI_long.csv")


def load_chokepoints() -> pd.DataFrame:
    return _csv("chokepoints_cleaned.csv", parse_dates=["date"])


def load_portcalls() -> pd.DataFrame:
    return _csv("portcalls_clean.csv")


def load_ports() -> pd.DataFrame:
    return _csv("portwatch_ports.csv")


def load_portwatch() -> pd.DataFrame:
    """Daily port calls per port (large file, needs pyarrow). Only the columns the models use are read."""
    df = pd.read_parquet(PROCESSED / "portwatch_cleaned.parquet", columns=PORTWATCH_COLUMNS)
    df["date"] = pd.to_datetime(df["date"])
    return df
