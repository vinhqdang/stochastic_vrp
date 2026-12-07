import pandas as pd
import pytest


def raw_pickup(rows):
    cols = ["order_id", "region_id", "city", "courier_id", "accept_time", "time_window_start",
            "time_window_end", "lng", "lat", "aoi_id", "aoi_type", "pickup_time", "pickup_gps_time",
            "pickup_gps_lng", "pickup_gps_lat", "accept_gps_time", "accept_gps_lng", "accept_gps_lat", "ds"]
    return pd.DataFrame(rows, columns=cols, dtype=str)


def pk_row(oid, region, courier, accept, aoi, lng, lat, ds, agl=("120.0", "30.0"), pickup=None):
    return [oid, region, "X", courier, accept, accept, accept, lng, lat, aoi, "1",
            pickup or accept, accept, lng, lat, accept, agl[0], agl[1], ds]


def raw_delivery(rows):
    cols = ["order_id", "region_id", "city", "courier_id", "lng", "lat", "aoi_id", "aoi_type",
            "accept_time", "accept_gps_time", "accept_gps_lng", "accept_gps_lat", "delivery_time",
            "delivery_gps_time", "delivery_gps_lng", "delivery_gps_lat", "ds"]
    return pd.DataFrame(rows, columns=cols, dtype=str)


def dl_row(oid, region, courier, aoi, lng, lat, ds, accept="01-01 07:00:00", agl=("120.0", "30.0")):
    return [oid, region, "X", courier, lng, lat, aoi, "1", accept, accept, agl[0], agl[1],
            "01-01 12:00:00", "01-01 12:00:00", lng, lat, ds]
