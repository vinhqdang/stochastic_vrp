# Divvy daily pickups (real-data proxy for TEMPO)

Source: Divvy system data (Lyft Bikes and Scooters / City of Chicago),
https://divvy-tripdata.s3.amazonaws.com/, monthly trip files 2024-04 to
2024-10, used under the Divvy Data License Agreement
(https://divvybikes.com/data-license-agreement). Downloaded 2026-11-29.

- `pickups_station_day.csv`: number of trips started at each station on
  each day (214 days, 2024-04-01 .. 2024-10-31), for the 458 stations
  with at least one trip on 90% of days and a mean of at least 5 per day.
- `stations.csv`: station latitude and longitude (median of trip start
  coordinates).

Used by `ev/replay.py` to replay real day-to-day and place-to-place
variation of pickup volumes on the benchmark plans.
