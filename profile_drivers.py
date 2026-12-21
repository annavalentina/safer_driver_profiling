import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from sqlalchemy.engine import URL

from features import (
    FEATURE_COLUMNS,
    FeatureConfig,
    build_features,
    build_sequence,
    calculate_distance_delta,
    load_properties,
    parse_route,
    sequence_to_array,
    split_route_on_gaps,
)
from tcn_model import TCNClassifier

MODEL_UNSAFE_LABELS = ["hardAcceleration", "hardBraking", "hardCornering"]

PROFILE_EVENT_LABELS = [*MODEL_UNSAFE_LABELS, "overspeed"]


@dataclass(frozen=True)
class Config:
    drivers_csv: Path | None
    database_url: str | URL | None
    source_table: str | None
    daily_table: str | None
    model_dir: Path
    features: FeatureConfig
    stride: int
    max_gap_seconds: float
    max_gps_speed_kmh: float
    unsafe_threshold: float
    batch_size: int
    overspeed_margin: float


def load_config(path="safer.properties"):
    properties = load_properties(path)

    return Config(
        drivers_csv=(
            Path(properties["driver.csv"]) if "driver.csv" in properties else None
        ),
        database_url=URL.create(
            "mysql+pymysql",
            username=properties["db.user"],
            password=properties["db.password"],
            host=properties["db.host"],
            port=int(properties.get("db.port") or 3306),
            database=properties["db.database"],
            query={"charset": "utf8mb4"},
        ),
        source_table=properties.get("profile.source.table"),
        daily_table=properties.get("profile.daily.table"),
        model_dir=Path(properties.get("tcn.model.dir", "models/tcn_10pt")),

        features=FeatureConfig(
            window_points=int(properties["window.points"]),
            speed_to_kmh_scale=float(properties["speed.to.kmh.scale"]),
        ),
        stride=int(properties.get("profile.stride", 5)),
        max_gap_seconds=float(properties.get("profile.max.gap.seconds", 300)),
        max_gps_speed_kmh=float(properties.get("profile.max.gps.speed.kmh", 180)),
        unsafe_threshold=float(properties.get("profile.unsafe.threshold", 0.80)),
        batch_size=int(properties.get("profile.batch.size", 2048)),
        overspeed_margin=float(properties.get("profile.overspeed.margin", 0.20)),
    )


def database_table(name):
    schema, separator, table = name.partition(".")
    return (schema, table) if separator else (None, name)


def load_drivers(config):
    if not config.source_table:
        if config.drivers_csv is None:
            raise ValueError("Configure profile.source.table or driver.csv")
        return pd.read_csv(config.drivers_csv)

    from sqlalchemy import create_engine, text

    schema, table = database_table(config.source_table)
    engine = create_engine(config.database_url)
    try:
        # Identifier quoting is handled by the SQLAlchemy dialect.
        preparer = engine.dialect.identifier_preparer
        identifier = (
                         preparer.quote_schema(schema) + "." if schema else ""
                     ) + preparer.quote(table)
        # Yesterday according to the MySQL session date; supports DATE and DATETIME.
        with engine.connect() as conn:
            print("Loading only yesterday\'s database rows (MySQL session date).")
            return pd.read_sql_query(
                text(
                    f"SELECT organization_id, vehicle_id, driver_id, dt, data FROM {identifier} "
                    "WHERE dt >= CURRENT_DATE - INTERVAL 1 DAY "
                    "AND dt < CURRENT_DATE"
                ),
                conn,
            )
    finally:
        engine.dispose()


def persist_daily(config, daily):
    if not config.daily_table or daily.empty:
        return

    from sqlalchemy import (
        BigInteger,
        Date,
        MetaData,
        Table,
        create_engine,
        inspect,
        tuple_,
    )

    schema, table_name = database_table(config.daily_table)
    keys = ["organization_id", "vehicle_id", "driver_id", "date"]
    if daily.duplicated(keys).any():
        raise ValueError(
            "Duplicate daily profiles for the same organization/vehicle/driver/date"
        )

    data = daily.copy()
    data["date"] = pd.to_datetime(data["date"]).dt.date
    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.astype(object).where(pd.notna(data), None)

    engine = create_engine(config.database_url)
    try:
        with engine.begin() as conn:
            if inspect(conn).has_table(table_name, schema=schema):
                table = Table(table_name, MetaData(), schema=schema, autoload_with=conn)
                missing = set(data.columns) - set(table.columns.keys())
                if missing:
                    raise ValueError(
                        f"Daily results table is missing columns: {sorted(missing)}"
                    )

                # Delete matching keys and insert replacement rows atomically.
                # Batch to avoid exceeding parameter limits (notably SQLite).
                for start in range(0, len(data), 100):
                    batch = data.iloc[start: start + 100]
                    key_values = list(batch[keys].itertuples(index=False, name=None))
                    conn.execute(
                        table.delete().where(
                            tuple_(*(table.c[key] for key in keys)).in_(key_values)
                        )
                    )

            data.to_sql(
                table_name,
                con=conn,
                schema=schema,
                if_exists="append",
                index=False,
                chunksize=500,
                dtype={
                    "organization_id": BigInteger(),
                    "vehicle_id": BigInteger(),
                    "driver_id": BigInteger(),
                    "date": Date(),
                },
            )
    finally:
        engine.dispose()


def normalize(X, mean, std):
    X = (X - mean) / std

    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def load_model(config, device):
    metrics = json.loads(
        (config.model_dir / "metrics.json").read_text(encoding="utf-8")
    )

    classes = metrics["classes"]

    required_classes = set(MODEL_UNSAFE_LABELS + ["safeDriving"])
    missing_classes = required_classes.difference(classes)

    if missing_classes:
        raise RuntimeError(
            "TCN model is missing required classes: "
            + ", ".join(sorted(missing_classes))
        )

    if "overspeed" in classes:
        raise RuntimeError(
            "TCN model still contains the overspeed class. "
            "Retrain the model using only hardAcceleration, hardBraking, "
            "hardCornering and safeDriving."
        )

    normalization = np.load(config.model_dir / "normalization.npz")

    model = TCNClassifier(
        input_features=len(FEATURE_COLUMNS), num_classes=len(classes)
    ).to(device)
    model.load_state_dict(
        torch.load(config.model_dir / "tcn.pt", map_location=device, weights_only=True)
    )

    model.eval()

    return (model, classes, normalization["mean"], normalization["std"])


def predict_probabilities(model, X, mean, std, batch_size, device):
    X = normalize(X, mean, std)

    result = []

    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            batch = torch.from_numpy(X[start: start + batch_size]).to(device)

            probabilities = torch.softmax(model(batch), dim=1)

            result.append(probabilities.cpu().numpy())

    return np.concatenate(result)


def percentile(values, q):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan

    return float(np.percentile(values, q))


def segment_distance_km(segment, max_speed_kmh):
    lat = segment["lat"].to_numpy(dtype=np.float64)
    lon = segment["lon"].to_numpy(dtype=np.float64)
    times = segment["dt"].to_numpy(dtype=np.float64)

    distances = calculate_distance_delta(lat, lon)

    delta_t = np.diff(times, prepend=np.nan)

    implied_speed_kmh = distances / delta_t * 3.6

    valid = (
            np.isfinite(distances)
            & np.isfinite(delta_t)
            & (delta_t > 0)
            & (implied_speed_kmh <= max_speed_kmh)
    )

    return float(np.sum(distances[valid]) / 1000.0)


def segment_driving_hours(segment):
    times = segment["dt"].to_numpy(dtype=np.float64)

    if len(times) < 2:
        return 0.0

    return float((times[-1] - times[0]) / 3600.0)


def build_windows(segment, config):
    arrays = []
    metadata = []

    window_points = config.features.window_points

    for start in range(0, len(segment) - window_points + 1, config.stride):
        window = segment.iloc[start: start + window_points]

        sequence = build_sequence(window, config.features)

        if sequence is None:
            continue

        arrays.append(sequence_to_array(sequence))

        metadata.append(
            {
                "start_dt": int(window["dt"].iloc[0]),
                "end_dt": int(window["dt"].iloc[-1]),
                "anchor_dt": int(window["dt"].iloc[len(window) // 2]),
            }
        )

    if not arrays:
        return None, []

    return np.stack(arrays), metadata


def extract_events(window_rows, threshold):
    events = []
    current = []

    def finish_event():
        if not current:
            return

        scores = {
            label: np.mean([row[f"p_{label}"] for row in current])
            for label in MODEL_UNSAFE_LABELS
        }

        label = max(scores, key=scores.get)

        events.append(
            {
                "label": label,
                "start_dt": current[0]["anchor_dt"],
                "end_dt": current[-1]["anchor_dt"],
                "window_count": len(current),
                "peak_unsafe_probability": max(
                    row["unsafe_probability"] for row in current
                ),
                "class_probability": float(scores[label]),
            }
        )

    for row in window_rows:
        if row["unsafe_probability"] < threshold:
            continue

        if current and row["start_dt"] > current[-1]["end_dt"]:
            finish_event()
            current = []

        current.append(row)

    finish_event()

    return events


def extract_overspeed_events(segment, speed_to_kmh_scale, margin=0.20):
    speed_kmh = segment["speed"].to_numpy(dtype=np.float64) * speed_to_kmh_scale
    speed_limit_kmh = segment["speed_limit"].to_numpy(dtype=np.float64)

    times = segment["dt"].to_numpy(dtype=np.float64)

    valid = (
            np.isfinite(speed_kmh) & np.isfinite(speed_limit_kmh) & (speed_limit_kmh > 0)
    )

    threshold_kmh = speed_limit_kmh * (1.0 + margin)

    speeding = valid & (speed_kmh > threshold_kmh)

    excess_kmh = speed_kmh - speed_limit_kmh

    events = []
    start = None

    for i, is_speeding in enumerate(speeding):
        if is_speeding and start is None:
            start = i

        last_point = i == len(speeding) - 1

        if start is not None and (not is_speeding or last_point):
            end = i if is_speeding else i - 1

            values = excess_kmh[start: end + 1]

            events.append(
                {
                    "label": "overspeed",
                    "start_dt": int(times[start]),
                    "end_dt": int(times[end]),
                    "window_count": 0,
                    "peak_unsafe_probability": np.nan,
                    "class_probability": np.nan,
                    "max_excess_kmh": float(np.nanmax(values)),
                    "mean_excess_kmh": float(np.nanmean(values)),
                    "point_count": int(end - start + 1),
                }
            )

            start = None

    overspeed_points = int(np.sum(speeding))
    speed_limit_points = int(np.sum(valid))

    return events, {
        "overspeed_points": overspeed_points,
        "speed_limit_points": speed_limit_points,
        "overspeed_point_ratio": (
            float(overspeed_points / speed_limit_points)
            if speed_limit_points
            else np.nan
        ),
        "overspeed_max_excess_kmh": (
            float(np.nanmax(excess_kmh[speeding])) if overspeed_points else 0.0
        ),
        "overspeed_mean_excess_kmh": (
            float(np.nanmean(excess_kmh[speeding])) if overspeed_points else 0.0
        ),
    }


def process_day(row, config, model, classes, mean, std, device):
    route = parse_route(row["data"])

    if route is None:
        return None, [], []

    if "speed_limit" not in route.columns:
        raise RuntimeError(
            "Parsed driver telemetry does not contain 'speed_limit'. "
            "Update features.parse_route() to preserve the speed-limit field."
        )

    segments = split_route_on_gaps(route, config.max_gap_seconds)

    identity = {
        "organization_id": int(row["organization_id"]),
        "vehicle_id": int(row["vehicle_id"]),
        "driver_id": int(row["driver_id"]),
        "date": str(row["dt"]),
    }

    safe_index = classes.index("safeDriving")

    unsafe_indices = [
        index for index, label in enumerate(classes) if label != "safeDriving"
    ]

    window_rows = []
    event_rows = []

    distance_km = 0.0
    driving_hours = 0.0
    segment_count = 0
    telemetry_points = 0

    accelerations = []
    jerks = []
    heading_changes = []
    overspeed_points = 0
    speed_limit_points = 0
    overspeed_max_excesses = []
    overspeed_excess_sum = 0.0

    for segment_index, segment in enumerate(segments):

        if len(segment) < 2:
            continue

        overspeed_events, overspeed_stats = extract_overspeed_events(
            segment, config.features.speed_to_kmh_scale, config.overspeed_margin
        )

        overspeed_points += overspeed_stats["overspeed_points"]

        speed_limit_points += overspeed_stats["speed_limit_points"]

        if overspeed_stats["overspeed_points"]:
            overspeed_max_excesses.append(overspeed_stats["overspeed_max_excess_kmh"])

            overspeed_excess_sum += (
                    overspeed_stats["overspeed_mean_excess_kmh"]
                    * overspeed_stats["overspeed_points"]
            )

        for event in overspeed_events:
            event_rows.append(
                {
                    **identity,
                    "segment": segment_index,
                    **event,
                    "dominant_class": "overspeed",
                    "number_of_windows": 0,
                    "duration_seconds": max(0, event["end_dt"] - event["start_dt"]),
                }
            )

        segment_count += 1
        telemetry_points += len(segment)

        distance_km += segment_distance_km(segment, config.max_gps_speed_kmh)

        driving_hours += segment_driving_hours(segment)

        features = build_features(segment, config.features)

        if features is not None:
            acceleration = np.asarray(features["acceleration_mps2"])

            jerk = np.asarray(features["jerk_mps3"])

            heading_change = np.asarray(features["heading_change_deg"])

            accelerations.extend(acceleration[np.isfinite(acceleration)])

            jerks.extend(jerk[np.isfinite(jerk)])

            heading_changes.extend(heading_change[np.isfinite(heading_change)])

        X, metadata = build_windows(segment, config)

        if X is None:
            continue

        probabilities = predict_probabilities(
            model, X, mean, std, config.batch_size, device
        )

        segment_windows = []

        for metadata_row, probability in zip(metadata, probabilities):
            unsafe_index = max(unsafe_indices, key=lambda index: probability[index])

            safe_probability = float(probability[safe_index])

            result = {
                **identity,
                "segment": segment_index,
                **metadata_row,
                "unsafe_label": classes[unsafe_index],
                "unsafe_class_probability": float(probability[unsafe_index]),
                "safe_probability": safe_probability,
                "unsafe_probability": 1.0 - safe_probability,
            }

            for index, label in enumerate(classes):
                result[f"p_{label}"] = float(probability[index])

            segment_windows.append(result)

        window_rows.extend(segment_windows)

        for event in extract_events(segment_windows, config.unsafe_threshold):
            event_rows.append(
                {
                    **identity,
                    "segment": segment_index,
                    **event,
                    "dominant_class": event["label"],
                    "number_of_windows": event["window_count"],
                    "duration_seconds": max(0, event["end_dt"] - event["start_dt"]),
                }
            )

    event_counts = {label: 0 for label in PROFILE_EVENT_LABELS}

    for event in event_rows:
        event_counts[event["label"]] += 1

    unsafe_probabilities = np.asarray(
        [window["unsafe_probability"] for window in window_rows], dtype=np.float64
    )

    daily = {
        **identity,
        "segments": segment_count,
        "valid_segments": segment_count,
        "telemetry_points": telemetry_points,
        "distance_km": distance_km,
        "valid_distance_km": distance_km,
        "driving_hours": driving_hours,
        "driving_duration_hours": driving_hours,
        "windows": len(window_rows),
        "model_windows": len(window_rows),
    }

    unsafe_events = sum(event_counts.values())

    for label in PROFILE_EVENT_LABELS:
        count = event_counts[label]

        daily[f"{label}_events"] = count

        daily[f"{label}_per_100km"] = (
            count / distance_km * 100.0 if distance_km > 0 else np.nan
        )

    daily["unsafe_events"] = unsafe_events

    daily["unsafe_events_per_100km"] = (
        unsafe_events / distance_km * 100.0 if distance_km > 0 else np.nan
    )

    daily["overspeed_margin"] = config.overspeed_margin
    daily["speed_limit_points"] = speed_limit_points
    daily["overspeed_points"] = overspeed_points
    daily["overspeed_point_ratio"] = (
        overspeed_points / speed_limit_points if speed_limit_points > 0 else np.nan
    )
    daily["overspeed_max_excess_kmh"] = max(overspeed_max_excesses, default=0.0)
    daily["overspeed_mean_excess_kmh"] = (
        overspeed_excess_sum / overspeed_points if overspeed_points > 0 else 0.0
    )

    if len(unsafe_probabilities):
        daily["non_safe_probability_mean"] = float(np.mean(unsafe_probabilities))

        daily["non_safe_probability_p95"] = float(
            np.percentile(unsafe_probabilities, 95)
        )

        daily["unsafe_window_ratio"] = float(
            np.mean(unsafe_probabilities >= config.unsafe_threshold)
        )
    else:
        daily["non_safe_probability_mean"] = np.nan
        daily["non_safe_probability_p95"] = np.nan
        daily["unsafe_window_ratio"] = np.nan

    daily["acceleration_p95"] = percentile(accelerations, 95)

    braking = [abs(value) for value in accelerations if value < 0]

    daily["braking_p95"] = percentile(braking, 95)

    daily["jerk_abs_p95"] = percentile(np.abs(jerks), 95)

    daily["heading_change_abs_p95"] = percentile(np.abs(heading_changes), 95)

    return daily, window_rows, event_rows


def weighted_mean(group, column, weight_column="windows", default=np.nan):
    values = group[column].to_numpy(dtype=np.float64)

    weights = group[weight_column].to_numpy(dtype=np.float64)

    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)

    if not np.any(valid):
        return default

    return float(np.average(values[valid], weights=weights[valid]))


#
# def build_weekly_profiles(daily):
#     if daily.empty:
#         return pd.DataFrame()
#
#     daily = daily.copy()
#     daily["date"] = pd.to_datetime(daily["date"])
#
#     daily["week_start"] = (
#         daily["date"]
#         .dt.to_period("W-SUN")
#         .apply(lambda period: period.start_time.date())
#     )
#
#     rows = []
#
#     for (organization_id, driver_id, week_start), group in daily.groupby(
#         ["organization_id", "driver_id", "week_start"]
#     ):
#         distance_km = float(group["distance_km"].sum())
#
#         result = {
#             "organization_id": int(organization_id),
#             "driver_id": int(driver_id),
#             "week_start": week_start,
#             "days": int(group["date"].nunique()),
#             "vehicles": ",".join(
#                 str(value) for value in sorted(group["vehicle_id"].dropna().unique())
#             ),
#             "distance_km": distance_km,
#             "driving_hours": float(group["driving_hours"].sum()),
#             "windows": int(group["windows"].sum()),
#         }
#
#         unsafe_events = 0
#
#         for label in PROFILE_EVENT_LABELS:
#             count = int(group[f"{label}_events"].sum())
#
#             unsafe_events += count
#
#             result[f"{label}_events"] = count
#
#             result[f"{label}_per_100km"] = (
#                 count / distance_km * 100.0 if distance_km > 0 else np.nan
#             )
#
#         result["unsafe_events"] = unsafe_events
#
#         result["unsafe_events_per_100km"] = (
#             unsafe_events / distance_km * 100.0 if distance_km > 0 else np.nan
#         )
#
#         speed_limit_points = int(group["speed_limit_points"].sum())
#         overspeed_points = int(group["overspeed_points"].sum())
#
#         result["overspeed_margin"] = float(group["overspeed_margin"].iloc[0])
#         result["speed_limit_points"] = speed_limit_points
#         result["overspeed_points"] = overspeed_points
#         result["overspeed_point_ratio"] = (
#             overspeed_points / speed_limit_points if speed_limit_points > 0 else np.nan
#         )
#         result["overspeed_max_excess_kmh"] = float(
#             group["overspeed_max_excess_kmh"].max()
#         )
#
#         result["overspeed_mean_excess_kmh"] = weighted_mean(
#             group, "overspeed_mean_excess_kmh", "overspeed_points", default=0.0
#         )
#
#         result["non_safe_probability_mean"] = weighted_mean(
#             group, "non_safe_probability_mean"
#         )
#
#         result["unsafe_window_ratio"] = weighted_mean(group, "unsafe_window_ratio")
#
#         for column in [
#             "acceleration_p95",
#             "braking_p95",
#             "jerk_abs_p95",
#             "heading_change_abs_p95",
#         ]:
#             values = group[column].dropna()
#
#             result[column] = float(values.median()) if not values.empty else np.nan
#
#         rows.append(result)
#
#     return pd.DataFrame(rows)


def main():
    config = load_config()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, classes, mean, std = load_model(config, device)

    print(f"Device: {device}")
    print(f"Classes: {classes}")
    print(f"Window points: {config.features.window_points}")
    print(f"Stride: {config.stride}")
    print(f"Max gap: {config.max_gap_seconds}s")
    print(f"Unsafe threshold: {config.unsafe_threshold}")
    print(f"Overspeed margin: {config.overspeed_margin:.0%}")

    drivers = load_drivers(config)

    print()
    print(f"Driver-day rows: {len(drivers):,}")
    print(f"Drivers: {drivers['driver_id'].nunique():,}")

    daily_rows = []
    window_rows = []
    event_rows = []

    for _, row in tqdm(drivers.iterrows(), total=len(drivers), desc="Profiling"):

        daily, windows, events = process_day(
            row, config, model, classes, mean, std, device
        )

        if daily is None:
            continue

        daily_rows.append(daily)
        window_rows.extend(windows)
        event_rows.extend(events)

    daily = pd.DataFrame(daily_rows)
    windows = pd.DataFrame(window_rows)
    events = pd.DataFrame(event_rows)

    daily = daily.round(3)
    windows = windows.round(3)
    events = events.round(3)

    persist_daily(config, daily)

    print()
    print("=" * 80)
    print("PROFILE SUMMARY")
    print("=" * 80)

    print(f"Daily profiles:  {len(daily):,}")
    print(f"Windows:         {len(windows):,}")
    print(f"Events:          {len(events):,}")


if __name__ == "__main__":
    main()
