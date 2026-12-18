# G1 helpers (SEQ_MODEL.md section 6)

Cities: jl, yt, sh, hz, cq.  Evaluation days: all 92 (08-01..10-31); snapshots 08:00 and 10:00; six regions per city; H = 20 min; p50 capacity; uniform prior.

Denominator: all cells (>= 1 courier with >= 1 pending task).  Second column: among cells with >= 2 couriers.
95 % intervals are Wilson intervals, descriptive only (no day-cluster bootstrap at this stage).

| City | Cells | Cells with helper | Share | 95 % CI | Cells >= 2 couriers | Share among >= 2 | 95 % CI |
|---|---:|---:|---:|---|---:|---:|---|
| jl | 867 | 3 | 0.35 % | [0.12 %, 1.01 %] | 704 | 0.43 % | [0.15 %, 1.25 %] |
| yt | 892 | 0 | 0.00 % | [0.00 %, 0.43 %] | 768 | 0.00 % | [0.00 %, 0.50 %] |
| sh | 822 | 0 | 0.00 % | [0.00 %, 0.47 %] | 686 | 0.00 % | [0.00 %, 0.56 %] |
| hz | 855 | 0 | 0.00 % | [0.00 %, 0.45 %] | 607 | 0.00 % | [0.00 %, 0.63 %] |
| cq | 612 | 0 | 0.00 % | [0.00 %, 0.62 %] | 536 | 0.00 % | [0.00 %, 0.71 %] |
| pooled | 4048 | 3 | 0.07 % | [0.03 %, 0.22 %] | 3301 | 0.09 % | [0.03 %, 0.27 %] |

**Verdict:** NO-GO for couriers as primary help (pooled share < 20 %): on-demand drivers are the primary help; couriers a secondary case.

Runtime (seconds): jl build 6.8, check 0.0; yt build 32.3, check 0.2; sh build 37.1, check 0.2; hz build 53.4, check 0.2; cq build 29.7, check 0.1
