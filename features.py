import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "speed_kmh",
    "rpm",
    "direction_sin",
    "direction_cos",
    "delta_t_seconds",
    "acceleration_mps2",
    "jerk_mps3",
    "heading_change_deg",
    "distance_delta_m",
    "gps_speed_kmh",
]


@dataclass(frozen=True)
class FeatureConfig:
    window_points: int
    speed_to_kmh_scale: float


def load_properties(path="safer.properties"):
    properties = {}

    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line or line.startswith("#"):
                continue

            key, value = line.split("=", 1)
            properties[key.strip()] = value.strip()

    return properties

def load_properties_fuel(path="fuel.properties"):
    properties = {}

    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line or line.startswith("#"):
                continue

            key, value = line.split("=", 1)
            properties[key.strip()] = value.strip()

    return properties


def numeric_or_nan(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return np.nan

    if not np.isfinite(result):
        return np.nan

    return result


def parse_route(value):
    if value is None:
        return None

    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None

    if not isinstance(value, list) or not value:
        return None

    rows = []

    for point in value:
        if not isinstance(point, dict):
            continue

        try:
            dt = float(point["dt"])
        except (KeyError, TypeError, ValueError):
            continue

        rows.append(
            {
                "dt": dt,
                "lat": numeric_or_nan(point.get("lat")),
                "lon": numeric_or_nan(point.get("lon")),
                "rpm": numeric_or_nan(point.get("rpm")),
                "speed": numeric_or_nan(point.get("speed")),
                "direction": numeric_or_nan(point.get("direction")),
                "speed_limit": numeric_or_nan(point.get("speed_limit")),
            }
        )

    if not rows:
        return None

    route = pd.DataFrame(rows)

    route = route.sort_values("dt")
    route = route.drop_duplicates("dt", keep="last")
    route = route.reset_index(drop=True)

    return route


def split_route_on_gaps(route, max_gap_seconds):
    if route is None or route.empty:
        return []

    gaps = route["dt"].diff()

    group = gaps.gt(max_gap_seconds).cumsum()

    return [
        segment.reset_index(drop=True)
        for _, segment in route.groupby(group)
        if not segment.empty
    ]


def haversine_distance_m(lat1, lon1, lat2, lon2):
    earth_radius_m = 6371008.8

    lat1 = math.radians(lat1)
    lon1 = math.radians(lon1)
    lat2 = math.radians(lat2)
    lon2 = math.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        math.sin(dlat / 2.0) ** 2
        + math.cos(lat1)
        * math.cos(lat2)
        * math.sin(dlon / 2.0) ** 2
    )

    return 2.0 * earth_radius_m * math.asin(math.sqrt(a))


def calculate_distance_delta(lat, lon):
    result = np.full(len(lat), np.nan, dtype=np.float64)

    for i in range(1, len(lat)):
        if not (
            np.isfinite(lat[i - 1])
            and np.isfinite(lon[i - 1])
            and np.isfinite(lat[i])
            and np.isfinite(lon[i])
        ):
            continue

        result[i] = haversine_distance_m(
            lat[i - 1],
            lon[i - 1],
            lat[i],
            lon[i],
        )

    return result


def calculate_heading_change(direction_sin, direction_cos):
    result = np.full(len(direction_sin), np.nan, dtype=np.float64)

    angle = np.arctan2(direction_sin, direction_cos)

    for i in range(1, len(angle)):
        if not np.isfinite(angle[i - 1]) or not np.isfinite(angle[i]):
            continue

        delta = angle[i] - angle[i - 1]

        delta = math.atan2(
            math.sin(delta),
            math.cos(delta),
        )

        result[i] = math.degrees(delta)

    return result


def calculate_delta(values, times):
    values = np.asarray(values, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)

    result = np.full(values.shape, np.nan, dtype=np.float64)

    for i in range(1, len(values)):
        if not (
            np.isfinite(values[i - 1])
            and np.isfinite(values[i])
            and np.isfinite(times[i - 1])
            and np.isfinite(times[i])
        ):
            continue

        delta_t = times[i] - times[i - 1]

        if delta_t <= 0:
            continue

        result[i] = (
            values[i] - values[i - 1]
        ) / delta_t

    return result


def calculate_time_delta(times):
    times = np.asarray(times, dtype=np.float64)

    result = np.full(times.shape, np.nan, dtype=np.float64)

    for i in range(1, len(times)):
        delta = times[i] - times[i - 1]

        if delta > 0:
            result[i] = delta

    return result


def build_features(route, config):
    if route is None or route.empty:
        return None

    times = route["dt"].to_numpy(dtype=np.float64)

    speed_raw = route["speed"].to_numpy(dtype=np.float64)
    speed_kmh = speed_raw * config.speed_to_kmh_scale
    speed_mps = speed_kmh / 3.6

    rpm = route["rpm"].to_numpy(dtype=np.float64).copy()
    rpm[rpm <= 0] = np.nan

    direction_deg = route["direction"].to_numpy(dtype=np.float64)
    direction_rad = np.radians(direction_deg)

    direction_sin = np.sin(direction_rad)
    direction_cos = np.cos(direction_rad)

    lat = route["lat"].to_numpy(dtype=np.float64)
    lon = route["lon"].to_numpy(dtype=np.float64)

    delta_t_seconds = calculate_time_delta(times)

    acceleration_mps2 = calculate_delta(
        speed_mps,
        times,
    )

    jerk_mps3 = calculate_delta(
        acceleration_mps2,
        times,
    )

    heading_change_deg = calculate_heading_change(
        direction_sin,
        direction_cos,
    )

    distance_delta_m = calculate_distance_delta(
        lat,
        lon,
    )

    gps_speed_kmh = np.full(
        len(route),
        np.nan,
        dtype=np.float64,
    )

    valid = (
        np.isfinite(distance_delta_m)
        & np.isfinite(delta_t_seconds)
        & (delta_t_seconds > 0)
    )

    gps_speed_kmh[valid] = (
        distance_delta_m[valid]
        / delta_t_seconds[valid]
        * 3.6
    )

    return {
        "speed_kmh": speed_kmh,
        "rpm": rpm,
        "direction_sin": direction_sin,
        "direction_cos": direction_cos,
        "delta_t_seconds": delta_t_seconds,
        "acceleration_mps2": acceleration_mps2,
        "jerk_mps3": jerk_mps3,
        "heading_change_deg": heading_change_deg,
        "distance_delta_m": distance_delta_m,
        "gps_speed_kmh": gps_speed_kmh,
        "raw_points": int(len(route)),
        "raw_duration": float(times[-1] - times[0]),
    }


def build_sequence(route, config):
    if len(route) != config.window_points:
        return None

    features = build_features(
        route,
        config,
    )

    if features is None:
        return None

    return {
        **{
            feature: features[feature].tolist()
            for feature in FEATURE_COLUMNS
        },
        "raw_points": features["raw_points"],
        "raw_duration": features["raw_duration"],
    }


def sequence_to_array(sequence):
    return np.column_stack([
        np.asarray(
            sequence[feature],
            dtype=np.float32,
        )
        for feature in FEATURE_COLUMNS
    ])