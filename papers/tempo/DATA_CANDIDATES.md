# Public datasets with real tours where load rises and falls (checked 2026-12-13)

Scope: candidates for TEMPO (pooled day-factor estimation, mid-route handoff). Small files only were downloaded, to the scratchpad `data_check/` folder. Items marked UNCONFIRMED were not verified.

## Ranking
1. Meituan-INFORMS-TSL challenge data (best)
2. Ele.me / Tianchi route dataset (arXiv 2507.11584)
3. Amazon Last Mile 2021 (deliveries only, so only a contrast/delivery-side check)
4. Others (nothing usable found)

## 1. Meituan-INFORMS-TSL (github.com/meituan/Meituan-INFORMS-TSL-Research-Challenge; the URL .../meituan_informs_data returns 404)
- Provider: Meituan, for the INFORMS TSL Data-Driven Research Challenge. Companion paper: Wang et al. 2025, PDF in the repo.
- Licence: CC BY-NC 4.0, academic/non-commercial use. Publication is explicitly allowed, with the acknowledgment "This research was supported by data provided by Meituan." Redistribution to third parties without permission is forbidden, so do not commit the raw data to the repo. Compatible with a journal paper (verify the journal accepts NC-licensed data; the paper itself is not the data).
- Files: `all_waybill_info_meituan_0322.csv.zip` (37 MB zipped, 116 MB CSV), `courier_wave_info_meituan.csv`, `dispatch_rider_meituan.csv`, `dispatch_waybill_meituan.csv`, background PDF, data report PDF.
- Verified from the waybill file (downloaded and parsed): 654,343 waybills, 8 days (2022-10-17 to 2022-10-24), 4,955 distinct couriers (about 3,660 active per day), about 82k orders per day, 4,962 restaurants (poi_id). One city (coordinates are obfuscated: lng/lat x 1e6 with an offset; city name not stated, UNCONFIRMED).
- Waybill fields: dt, order_id, waybill_id, courier_id, da_id (zone), is_courier_grabbed, is_weekend, estimate_arrived_time, is_prebook, poi_id, sender_lng/lat (pickup location), recipient_lng/lat (drop-off), grab_lng/lat, dispatch_time, grab_time, fetch_time (actual pickup), arrive_time (actual delivery), estimate_meal_prepare_time, order_push_time, platform_order_time. fetch_time and arrive_time are nonzero for 86.9% of waybills; the rest were never grabbed or completed.
- `courier_wave_info` (dt, courier_id, wave_id, wave_start_time, wave_end_time, order_ids list) gives waves directly. Only a 3 MB prefix was read, so I could not confirm its full size or day count beyond that sample. `dispatch_rider` gives rider position and the courier's assigned waybills at each dispatch time.
- Onboard count: reconstructible. I built it from fetch_time (+1) and arrive_time (-1) per courier-day: the per-courier-day peak load has median 3, 90th percentile 6, 99th percentile 8, max 14 orders. So load does rise and fall.
- Courier capacity: NOT in the data. A bag-size limit (e.g. 6 orders) would have to be assumed or calibrated from the peak distribution. Loads are order counts (unit size), not volumes.
- (a) yes, order-count net changes at pickup and delivery events; stops are restaurants and customers, with coordinates. (b) only 8 days, one week, so day-factor variation is thin (7 weekdays plus weekend flag). (c) yes, thousands of couriers per day in one city. (d) no, must be assumed. (e) CC BY-NC, publication allowed. (f) low to medium.

## 2. Ele.me Beijing route dataset (arXiv 2507.11584, "Deciphering Delivery Mobility")
- Figshare DOI 10.6084/m9.figshare.29314796.v1 (found in the paper text; I did not download the file). Code: github.com/Nicholas0027/ODIDMobTraj. Licence CC BY 4.0. Derived from the 2020 Alibaba Tianchi Smart Logistics release (the source terms are UNCONFIRMED).
- Beijing, 1-28 Feb 2020 (early COVID period), 79,648 waves, 267,529 orders, 986 couriers (about 2,800 waves per day). GeoJSON with route lines and action points.
- Route fields: Route_id, courier_id, date, no_act, act_lst (ASSIGN/PICKUP/DELIVERY order), r_time_lst (source timestamps), r_dis_lst, r_dur_all. Point features carry the action type (Table S2, details not read). Coordinates of points are obfuscated or real, UNCONFIRMED.
- Per paper: 60.6% of waves have multiple pickups before the first delivery; 78% of multi-order waves are not simple alternations. So onboard count rises and falls and is reconstructible from act_lst.
- (a) yes (unit orders). (b) yes, 28 days. (c) 986 couriers over 28 days, so a few hundred per day, fewer than Meituan. (d) no. (e) CC BY 4.0, best licence. (f) low. Waves only, no travel before assignment.
- Caveat: a wave is a courier assignment batch, not a full shift; the paper says each route is limited to one wave.

## 3. Amazon Last Mile Routing Challenge 2021 (s3://amazon-last-mile-challenges/, doi 10.1287/trsc.2022.1173)
- Confirmed from MIT-CAVE/rc-cli templates/data_structures.md: package dimensions (depth_cm, height_cm, width_cm) and vehicle capacity (`executor_capacity_cm3`) ARE included, plus time windows, planned service time, scan_status, stop type, zone_id, travel times, actual stop sequences, departure time, station_code, date.
- Pickups/returns: none. Stop `type` is only Station or Dropoff; the vehicle loads all packages at the station. So load only falls. Not a two-way dataset (my belief confirmed).
- Licence: CC BY-NC 4.0 (UNCONFIRMED here; check the S3 licence file). Multiple days per station, many routes per day (US cities, 2018 summer). Useful only for realised-versus-planned sequences and a real capacity in volume.

## 4. Other searches (arXiv, Zenodo, Figshare, Kaggle, data portals)
Nothing found that records per-stop quantities picked up and dropped off on real tours:
- Bike-share rebalancing: no open truck logs found; research reconstructs rebalancing from Citi Bike trips or uses station status (INFORMS MSOM 2025 data set), inferred rather than recorded.
- Zenodo "Delivering Data" (pharma 3PL, Data in Brief): deliveries only, locations withheld.
- Statistics Netherlands freight diaries: not open (UNCONFIRMED).
- Planned vs driven last-mile routes data descriptor: content unverified; not checked.
- Reverse-logistics benchmark generators are synthetic. No open data for beverage/linen/waste/paratransit tours confirmed.

## Recommendation: Meituan, with Ele.me as the replication check
Meituan has the most couriers per day and exact fetch/arrive timestamps. Its weakness is 8 days only. Ele.me has 28 days and a cleaner licence but fewer couriers and waves only. A defensible design: develop on Meituan, validate day-to-day variation on Ele.me.

Mapping of a Meituan courier-wave to TEMPO's route:
- Route = one courier-wave (courier_wave_info order_ids), or a courier-day split at gaps.
- Stops = the restaurant (sender) and customer (recipient) points of each order; visit order = sorted fetch_time / arrive_time (realised sequence).
- Per-stop net load change = +1 per order picked up at a restaurant (fetch_time), -1 per order delivered (arrive_time). Pickup and delivery are paired, so an order must be picked up before delivery (precedence); this is a PDP rather than SVRPSPD with independent pickups, a modelling gap to state.
- Capacity Q = assumed bag capacity (e.g. 6 orders; roughly the 90th percentile of observed peaks), stated as an assumption.
- Planned = dispatch_time order set with the dispatch plan (dispatch_rider/dispatch_waybill) or a nearest-sequence plan built from recipients and senders; realised = recorded sequence. The "planned demand" per stop is a model prior (unit orders), so the stochasticity TEMPO needs lies in which orders arrive and the timing, not in sizes.
- Day factor = per-day, per-zone (da_id) order-arrival or prep-time multiplier, pooled across the thousands of couriers, estimated from pickups/deliveries recorded so far in the day.
- Candid limit: loads are unit orders, so "demand uncertainty" is order count and timing, not quantity; this does not match SVRPSPD's continuous demands.
