"""augment.sum_snapshot checks the cluster's own velocity models (not the Korean pair whatever the cluster)."""
from types import SimpleNamespace

import pandas as pd

from pipeline.core import augment


def _fake_sum(path):
    return pd.DataFrame(dict(id=[1, 2], time=[0.0, 1.0], lat=[33.8, 33.9], lon=[-118.4, -118.5], depth=[16.0, 15.0]))


def test_snapshot_uses_the_clusters_models(monkeypatch):
    seen = []
    monkeypatch.setattr(augment.config, "sum_file", lambda cfg, vm: seen.append(vm) or f"{vm}.sum")
    monkeypatch.setattr(augment.sumio, "read_sum", _fake_sum)
    cfg = SimpleNamespace(velocity_models=(SimpleNamespace(name="scsn_hk"),))
    snap = augment.sum_snapshot(cfg)
    assert list(snap) == ["scsn_hk"] and seen == ["scsn_hk"] and len(snap["scsn_hk"]) == 2


def test_legacy_clusters_keep_the_korean_pair(monkeypatch):
    monkeypatch.setattr(augment.config, "sum_file", lambda cfg, vm: f"{vm}.sum")
    monkeypatch.setattr(augment.sumio, "read_sum", _fake_sum)
    assert list(augment.sum_snapshot(SimpleNamespace(velocity_models=()))) == ["kim1983", "kim2011"]
    assert list(augment.sum_snapshot(SimpleNamespace())) == ["kim1983", "kim2011"]
