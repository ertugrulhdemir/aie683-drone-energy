"""Load the CMU DJI Matrice 100 flights and build a per-timestep modelling table.

Source: Rodrigues et al. (2021), Scientific Data 8:155, https://doi.org/10.1184/R1/12683453
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

# Take-off mass without payload, from Rodrigues et al. (2021): airframe 1831 g, battery 600 g,
# anemometer 136 g, computer and sensors 1113 g.
BASE_MASS_KG = 3.680
G = 9.81
CLIMB_SPEED_MS = 0.3  # |vertical speed| marking take-off and the final descent


def load_parameters() -> pd.DataFrame:
    p = pd.read_csv(RAW / "parameters.csv")
    p["altitude"] = p["altitude"].astype(str)
    return p


def main_flights(params: pd.DataFrame) -> pd.DataFrame:
    """Flights used in the main study: the R1 delivery route with the 0/250/500 g payload design.

    Excluded: the hover/idle calibration recordings (speed 0), the short R2-R7/H routes, the single
    750 g flight and the mixed-altitude flights, which do not fit the factorial design.
    """
    keep = (
        (params["route"] == "R1")
        & params["payload"].isin([0.0, 250.0, 500.0])
        & params["speed"].isin([4.0, 6.0, 8.0, 10.0, 12.0])
        & params["altitude"].isin(["25", "50", "75", "100"])
    )
    return params[keep].copy()


def _flight_rows(df: pd.DataFrame, flight: int, payload_g: float) -> pd.DataFrame:
    # The airborne window runs from the first climb sample to the last descent sample. GPS altitude
    # drifts by several metres after touch-down (motors already off), so an altitude threshold
    # would keep motors-off rows; the INS vertical speed does not drift.
    z = df["position_z"].to_numpy()
    v_up = df["velocity_z"].to_numpy()
    climbing = np.flatnonzero(v_up > CLIMB_SPEED_MS)
    descending = np.flatnonzero(v_up < -CLIMB_SPEED_MS)
    if len(climbing) == 0 or len(descending) == 0:
        return pd.DataFrame()
    first, last = climbing[0], descending[-1]
    df = df.iloc[first : last + 1].copy()
    h = pd.Series(z[first : last + 1] - z[0], index=df.index)

    out = pd.DataFrame(
        {
            "flight": flight,
            "time": df["time"] - df["time"].iloc[0],
            "power_w": df["battery_voltage"] * df["battery_current"],  # target
            "voltage": df["battery_voltage"],
            "mass_kg": BASE_MASS_KG + payload_g / 1000.0,
            "payload_g": payload_g,
            "height_m": h,
            "v_up": df["velocity_z"],
            "v_hor": np.hypot(df["velocity_x"], df["velocity_y"]),
            "airspeed": df["wind_speed"],  # anemometer on the drone: relative airspeed
            "wind_angle_sin": np.sin(np.deg2rad(df["wind_angle"])),
            "wind_angle_cos": np.cos(np.deg2rad(df["wind_angle"])),
            "specific_force": np.sqrt(
                df["linear_acceleration_x"] ** 2
                + df["linear_acceleration_y"] ** 2
                + df["linear_acceleration_z"] ** 2
            ),
            "rate_norm": np.sqrt(df["angular_x"] ** 2 + df["angular_y"] ** 2 + df["angular_z"] ** 2),
        }
    )
    out["dt"] = out["time"].diff().fillna(out["time"].diff().median())
    return out


def build_table(force: bool = False) -> pd.DataFrame:
    """Return one row per synchronised sample (~5 Hz) of every main-study flight."""
    PROCESSED.mkdir(parents=True, exist_ok=True)
    cache = PROCESSED / "timesteps.parquet"
    if cache.exists() and not force:
        return pd.read_parquet(cache)

    params = main_flights(load_parameters())
    parts = []
    with zipfile.ZipFile(RAW / "flights.zip") as z:
        for row in params.itertuples():
            df = pd.read_csv(z.open(f"flights/{row.flight}.csv"))
            part = _flight_rows(df, row.flight, row.payload)
            part["speed_cmd"] = row.speed
            part["altitude_cmd"] = float(row.altitude)
            parts.append(part)
    table = pd.concat(parts, ignore_index=True)
    table.to_parquet(cache, index=False)
    return table


def flight_energy(df: pd.DataFrame, power_col: str) -> pd.Series:
    """Energy per flight in kJ, integrating power over each sample's time step."""
    return (df[power_col] * df["dt"]).groupby(df["flight"]).sum() / 1000.0
