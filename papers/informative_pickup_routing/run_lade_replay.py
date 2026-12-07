"""Replay early-visit policies on verified LaDe-P parcel pickup events."""

import argparse
import csv
from collections import Counter
from datetime import date
from hashlib import file_digest
from math import isfinite
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

from run_bikeshare_replay import replay


ARCHIVE = (
    "https://huggingface.co/datasets/Cainiao-AI/LaDe/resolve/"
    "be2cec02775cafc8d52230303f32134382bcc50b/pickup/pickup_jl.csv"
)
SHA256 = "ac5b9f76605b544bd19d79703d137c8656c5395dfaeeb297e3b10ea6b30c3eb1"
COMMIT = "be2cec02775cafc8d52230303f32134382bcc50b"
# Pinned LaDe-P pickup files (Hugging Face commit above). Hashes equal papers/pickcast/code/data_pins.json.
# box = (lng_min, lng_max, lat_min, lat_max): the footprint outside which a coordinate is treated as a
# data error. Jilin keeps its original box. The other cities use the 0.1-99.9 percentile range of order
# coordinates rounded outward to 0.1 degree (phase 2).
CITIES = {
    "jl": {"sha256": SHA256, "box": (126, 128, 43, 46)},
    "yt": {"sha256": "00c049925a41d92112795718021f348da07f1adb84002de3f5707aef6ac01e91",
           "box": (119.9, 121.7, 36.7, 37.9)},
    "sh": {"sha256": "ebc564f1b6235e09ccca7cf4ccfe8a2014c91e99d973516e69350da9f7424db9",
           "box": (121.1, 121.9, 30.8, 31.6)},
    "hz": {"sha256": "390b80be91d9b1ff80594c29d5206633db2759d54ccd4dff3d9f6f80513ab3e2",
           "box": (119.0, 120.6, 29.5, 30.5)},
    "cq": {"sha256": "d58248d1aca9cf155bd202f311dff73f8562174d4e4041160a3996878143b056",
           "box": (105.9, 109.7, 28.9, 31.5)},
}
# The source omits the year. Use a placeholder to index May–October
# and avoid day-of-week calculations on it.
YEAR = 2000


def pickup_regions(path, first_split, *, limit, minimum_areas=1, city="jl"):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        with urlopen(ARCHIVE.replace("pickup_jl", f"pickup_{city}") + "?download=true", timeout=60) as source, partial.open("wb") as dest:
            copyfileobj(source, dest)
        partial.replace(path)
    with path.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != CITIES[city]["sha256"]:
            raise ValueError("The pickup archive does not match the published file checksum")

    arrivals, locations, training_regions = Counter(), {}, Counter()
    training_areas = {}
    with path.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            time = row["pickup_time"]
            region, area = row["region_id"], row["aoi_id"]
            if not (region and area.isdigit() and "06" <= time[6:8] < "12"):
                continue
            if not (row["lat"] and row["lng"]):
                continue
            try:
                day = date.fromisoformat(f"{YEAR}-{time[:5]}")
                lat, lon = float(row["lat"]), float(row["lng"])
            except ValueError:
                continue
            if not (isfinite(lat) and isfinite(lon)):
                continue
            key = region, area
            day_label = day.isoformat()
            arrivals[day_label, key] += 1
            if key not in locations or day_label < locations[key][0]:
                locations[key] = day_label, lat, lon
            if day < first_split:
                training_regions[region] += 1
                training_areas.setdefault(region, set()).add(area)

    eligible = [r for r, _ in training_regions.most_common()
                if len(training_areas[r]) >= minimum_areas]
    for region in eligible[:limit]:
        counts = Counter({(day, area): count for (day, (r, area)), count in arrivals.items() if r == region})
        coordinates = {area: location for (r, area), location in locations.items() if r == region}
        yield region, counts, coordinates


def load_pickups(path, first_split, city="jl"):
    region, counts, coordinates = next(pickup_regions(path, first_split, limit=1, city=city))
    print(f"Region {region}: {sum(counts.values())} eligible pickups across {len(coordinates)} areas.")
    return counts, coordinates


def main(path, city="jl"):
    start = date(YEAR, 5, 1)
    splits = ((date(YEAR, 8, 1), date(YEAR, 10, 1)), (date(YEAR, 10, 1), date(YEAR, 11, 1)))
    pickups, coordinates = load_pickups(path, splits[0][0], city)
    replay(pickups, coordinates, start, splits, weekday_labels=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path, help="Path to the public Jilin pickup CSV")
    parser.add_argument("--city", choices=sorted(CITIES), default="jl")
    arguments = parser.parse_args()
    main(arguments.csv, arguments.city)
