"""Tests for seq_dp.py (SEQ_MODEL.md section 6, module 3).  Run from this directory: python -m pytest test_seq_dp.py -q

The brute force below is written from the definitions, separately from seq_dp: plain dicts and lists, no bitmasks, no
memo, no time rounding.  It is the definitional recursion over information states (route so far, observed area values,
set of rows consistent with them): at each information state the minimum over actions of the expectation over the
consistent rows.  Enumerating literal policy tables is infeasible even for 3 tasks (the action tables multiply over
information states), so the naive recursion is the independent reference.
"""

import numpy as np
import pytest

import run_lade_appointment_audit as A
import seq_cells as S
import seq_dp as D
from seq_cells import Task

BOX = (126.0, 43.0)


def point(dx, dy):
    return (BOX[0] + dx, BOX[1] + dy)


def toy_instance(seed, n_rows=5, n_tasks=3, t0=600.0):
    rng = np.random.default_rng(seed)
    prior = rng.integers(0, 4, size=(n_rows, 2)).astype(float)
    n_area = [int(rng.integers(1, 4)), int(rng.integers(1, 4))]
    tasks = []
    for k in range(n_tasks):
        aoi = rng.choice(["A", "B", None], p=[0.4, 0.4, 0.2])
        stop = point(float(rng.uniform(-0.15, 0.15)), float(rng.uniform(-0.15, 0.15)))
        opened = t0 + float(rng.uniform(-10, 30))
        due = opened + float(rng.uniform(5, 60))
        tasks.append(Task(id=f"c-{k}", aoi=None if aoi is None else str(aoi), stop=stop, opened=opened, due=due,
                          accepted=0.0, picked=t0 + 500.0))
    return D.Instance(city="jl", region="R", day_label="08-01", hour=8, courier_id="c",
                      planning=t0, position=point(float(rng.uniform(-0.1, 0.1)), float(rng.uniform(-0.1, 0.1))),
                      depot=point(float(rng.uniform(-0.05, 0.05)), float(rng.uniform(-0.05, 0.05))),
                      capacity=float(rng.integers(2, 5)), tasks=tasks, areas=["A", "B"], n_area=n_area, prior=prior)


# ----- independent reference (definitions only) ------------------------------------------------------------------
def ref_km(p, q):
    return A.minutes(p, q) * A.VEHICLE_SPEED / 60.0


def ref_visit(inst, loc_pt, time, load, j, v):
    """Visit task j from point loc_pt at time with load; overflow per the spec, written out step by step."""
    task = inst.tasks[j]
    dep = inst.depot
    arrive = time + A.minutes(loc_pt, task.stop)
    start = max(arrive, task.opened)
    late = 1.5 if start > task.due else 0.0
    km = ref_km(loc_pt, task.stop)
    detour_time = 0.0
    Q = inst.capacity
    if load + v > Q:
        need = v - (Q - load)            # first pickup fills the vehicle
        trips = 1
        while need > Q:
            need -= Q
            trips += 1
        load_after = need
        km += trips * 2 * ref_km(task.stop, dep)
        detour_time = trips * (2 * A.minutes(task.stop, dep) + D.UNLOAD_TIME)
    else:
        load_after = load + v
    return 0.1 * km + late, start + D.SERVE + detour_time, load_after


def ref_driver(inst, unvisited, time):
    dep = inst.depot
    order = sorted(unvisited, key=lambda j: (inst.tasks[j].due, A.minutes(dep, inst.tasks[j].stop), j))
    t, here, km, late = time, dep, 0.0, 0
    for j in order:
        task = inst.tasks[j]
        km += ref_km(here, task.stop)
        start = max(t + A.minutes(here, task.stop), task.opened)
        if start > task.due:
            late += 1
        t = start + D.SERVE
        here = task.stop
    km += ref_km(here, dep)
    return 8.0 + 1.2 * 0.10 * km + 1.5 * late


def ref_value(inst, rows, obs, visited, loc_pt, loc_id, time, load, last_return):
    """min over actions at this information state of the expectation over the consistent rows."""
    dep = inst.depot
    n = len(inst.tasks)
    unvisited = [j for j in range(n) if j not in visited]
    back = 0.1 * ref_km(loc_pt, dep)
    if not unvisited:
        return back
    best = back + ref_driver(inst, unvisited, time)                 # (c) hand all unvisited tasks over
    if not last_return and loc_id != "depot":                        # (b) preemptive return
        best = min(best, back + ref_value(inst, rows, obs, visited, dep, "depot",
                                          time + A.minutes(loc_pt, dep), 0.0, True))
    for j in unvisited:                                              # (a) visit j
        task = inst.tasks[j]
        if task.aoi is None or task.aoi in obs:
            v = 1.0 if task.aoi is None else 1.0 + obs[task.aoi] / inst.n_area[inst.areas.index(task.aoi)]
            c, comp, ln = ref_visit(inst, loc_pt, time, load, j, v)
            value = c + ref_value(inst, rows, obs, visited | {j}, task.stop, j, comp, ln, False)
        else:
            col = inst.areas.index(task.aoi)
            value = 0.0
            for r in rows:
                x = float(inst.prior[r, col])
                v = 1.0 + x / inst.n_area[col]
                c, comp, ln = ref_visit(inst, loc_pt, time, load, j, v)
                rows_r = [q for q in rows if float(inst.prior[q, col]) == x]
                obs_r = dict(obs)
                obs_r[task.aoi] = x
                value += (c + ref_value(inst, rows_r, obs_r, visited | {j}, task.stop, j, comp, ln, False)) / len(rows)
        best = min(best, value)
    return best


def ref_total(inst):
    rows = list(range(inst.prior.shape[0]))
    return ref_value(inst, rows, {}, frozenset(), inst.position, "start", inst.planning, 0.0, False)


def ref_perfect(inst, r):
    """Deterministic optimum for a known row: the same recursion with a single row."""
    return ref_value(inst, [r], {a: float(inst.prior[r, i]) for i, a in enumerate(inst.areas)}, frozenset(),
                     inst.position, "start", inst.planning, 0.0, False)


# ----- tests -------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(12))
def test_dp_matches_naive_definitional_recursion(seed):
    inst = toy_instance(seed)
    out = D.solve_instance(inst)
    assert out["V_DP"] == pytest.approx(ref_total(inst), abs=1e-9)


@pytest.mark.parametrize("seed", range(12))
def test_perfect_information_matches_single_row_reference(seed):
    inst = toy_instance(seed)
    s = D._Solver(inst)
    per_row = [s.perfect_information_row(r) for r in range(inst.prior.shape[0])]
    for r, value in enumerate(per_row):
        assert value == pytest.approx(ref_perfect(inst, r), abs=1e-9)
    out = D.solve_instance(inst)
    assert out["V_PI"] == pytest.approx(np.mean(per_row), abs=1e-9)


@pytest.mark.parametrize("seed", range(40))
def test_ordering_on_random_toy_instances(seed):
    out = D.solve_instance(toy_instance(seed))
    tol = 1e-9
    assert out["V_PI"] <= out["V_DP"] + tol
    assert out["V_DP"] <= out["V_FIX"] + tol
    assert out["V_DP"] <= out["V_FV"] + tol
    assert out["V_FIX"] <= out["V_FV"] + tol
    assert out["viol_pi_dp"] == out["viol_dp_fix"] == out["viol_dp_fv"] == out["viol_fix_fv"] == 0


@pytest.mark.parametrize("seed", range(10))
def test_deterministic_prior_gives_pi_dp_fix(seed):
    inst = toy_instance(seed)
    row = inst.prior[0].copy()
    inst.prior = np.tile(row, (inst.prior.shape[0], 1))
    out = D.solve_instance(inst)
    assert out["V_PI"] == pytest.approx(out["V_DP"], abs=1e-9)
    assert out["V_FIX"] == pytest.approx(out["V_DP"], abs=1e-9)


def test_overflow_arithmetic_hand_example():
    inst = toy_instance(0)
    s = D._Solver(inst)
    j = 0
    Q = s.Q
    dep_min = A.minutes(inst.tasks[j].stop, inst.depot)
    # Hand example with Q = 5: load 3 + volume 4 = 7 > 5 -> fill 2, go to depot, come back, carry the remaining 2.
    s.Q = 5.0
    cost, comp, load = s.visit(s.START, 100.0, 3.0, j, 4.0)
    assert load == pytest.approx(2.0)
    one_trip_km = 2 * s.K[j][s.D]
    travel = A.minutes(inst.position, inst.tasks[j].stop)
    expected_km = s.K[s.START][j] + one_trip_km
    late = 1.5 if (100.0 + travel) > inst.tasks[j].due else 0.0
    assert cost == pytest.approx(0.1 * expected_km + late)
    assert comp == pytest.approx(max(100.0 + travel, inst.tasks[j].opened) + D.SERVE + 2 * dep_min + D.UNLOAD_TIME)
    # Load 0, volume 12, Q = 5: fill 5, trip, fill 5, trip, carry 2 -> two depot trips.
    _, _, load = s.visit(s.START, 100.0, 0.0, j, 12.0)
    assert load == pytest.approx(2.0)
    # Load 0, volume 10, Q = 5: fill 5, one trip, carry 5 (exactly Q, no second trip).
    _, _, load = s.visit(s.START, 100.0, 0.0, j, 10.0)
    assert load == pytest.approx(5.0)
    # No overflow: load 1 + volume 3 <= 5.
    _, comp_nov, load = s.visit(s.START, 100.0, 1.0, j, 3.0)
    assert load == pytest.approx(4.0)
    assert comp_nov == pytest.approx(max(100.0 + travel, inst.tasks[j].opened) + D.SERVE)
    s.Q = Q


def test_split_partitions_the_set():
    inst = toy_instance(3)
    s = D._Solver(inst)
    full = s.full
    for j in range(s.n):
        groups = s.split(full, j)
        union = 0
        total = 0
        for g, _ in groups:
            assert union & g == 0
            union |= g
            total += g.bit_count()
        assert union == full
        assert total == s.R


def test_state_limit_guard(monkeypatch):
    inst = toy_instance(1)
    monkeypatch.setattr(D, "STATE_LIMIT", 3)
    with pytest.raises(D.StateLimitExceeded):
        D.solve_instance(inst)


def test_make_instances_eligibility():
    prior = np.arange(92 * 4, dtype=float).reshape(92, 4)
    def task(i, aoi):
        return Task(id=f"c-{i}", aoi=aoi, stop=(126.0, 43.0), opened=0.0, due=100.0, accepted=0.0, picked=200.0)
    couriers = [
        S.Courier("ok", (126.0, 43.0), [task(0, "A"), task(1, None), task(2, "B")], 5),        # eligible
        S.Courier("two", (126.0, 43.0), [task(0, "A"), task(1, "B")], 5),                     # too few tasks
        S.Courier("eight", (126.0, 43.0), [task(i, "A") for i in range(8)], 5),                # too many tasks
        S.Courier("four_areas", (126.0, 43.0), [task(0, "A"), task(1, "B"), task(2, "C"), task(3, "D")], 5),
        S.Courier("unknown_ok", (126.0, 43.0), [task(0, None), task(1, None), task(2, "D")], 5),  # eligible
    ]
    cell = S.Cell("jl", "R", "08-01", 8, couriers, ["A", "B", "C", "D"], {"A": 2, "B": 1, "C": 1, "D": 3},
                  prior, np.zeros(4), 0.0)
    got = list(D.make_instances(cell, {"R": (126.0, 43.0)}))
    assert [g.courier_id for g in got] == ["ok", "unknown_ok"]
    assert got[0].areas == ["A", "B"]
    assert got[0].prior.shape == (92, 2)
    assert np.array_equal(got[0].prior, prior[:, [0, 1]])
    assert got[0].n_area == [2, 1]
    assert got[1].areas == ["D"] and got[1].prior.shape == (92, 1)
