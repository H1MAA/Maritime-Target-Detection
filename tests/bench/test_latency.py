import pytest

from mtd.bench.latency import latency_stats, time_fn


def test_latency_stats_percentiles_and_fps():
    s = latency_stats([10.0] * 9 + [20.0])
    assert s["n"] == 10
    assert s["mean_ms"] == pytest.approx(11.0)
    assert s["p50_ms"] == pytest.approx(10.0)
    assert s["p99_ms"] == pytest.approx(19.1)
    assert s["fps"] == pytest.approx(1000 / 11.0)


def test_latency_stats_rejects_empty():
    with pytest.raises(ValueError):
        latency_stats([])


def test_time_fn_skips_warmup_and_syncs_before_each_stop():
    ticks = iter(range(0, 1000, 5))          # fake clock: +5 s per reading
    calls, syncs = [], []
    times = time_fn(lambda: calls.append(1), warmup=3, iters=4,
                    sync=lambda: syncs.append(1), clock=lambda: next(ticks))
    assert len(calls) == 7                   # 3 warm-up + 4 timed
    assert len(times) == 4 and all(t == pytest.approx(5000.0) for t in times)  # ms
    assert len(syncs) >= 4
