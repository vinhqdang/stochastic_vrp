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
# The source omits the year. Use a placeholder to index May–October
# and avoid day-of-week calculations on it.
YEAR = 2000


def pickup_regions(path, first_split, *, limit, minimum_areas=1):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        with urlopen(ARCHIVE + "?download=true", timeout=60) as source, partial.open("wb") as dest:
            copyfileobj(source, dest)
        partial.replace(path)
    with path.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != SHA256:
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


def load_pickups(path, first_split):
    region, counts, coordinates = next(pickup_regions(path, first_split, limit=1))
    print(f"Region {region}: {sum(counts.values())} eligible pickups across {len(coordinates)} areas.")
    return counts, coordinates


def main(path):
    start = date(YEAR, 5, 1)
    splits = ((date(YEAR, 8, 1), date(YEAR, 10, 1)), (date(YEAR, 10, 1), date(YEAR, 11, 1)))
    pickups, coordinates = load_pickups(path, splits[0][0])
    replay(pickups, coordinates, start, splits, weekday_labels=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path, help="Path to the public Jilin pickup CSV")
    main(parser.parse_args().csv)
