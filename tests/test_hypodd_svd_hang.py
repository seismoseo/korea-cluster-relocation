"""An SVD hypoDD run that hangs falls back to LSQR, as one that overflows MAXDATA0 does; a healthy SVD run is untouched.

A stand-in `hypoDD` on PATH plays the binary: with ISOLV=1 and HANG set it finishes iteration 1 and then never
returns (HypoDD's svd.f has no iteration cap, so NaN in the matrix loops forever); otherwise it writes three
iterations and a hypoDD.reloc."""
import os
import stat
import textwrap

import pytest

from pipeline.config import HypoDDInp
from pipeline.core import hypodd

FAKE = textwrap.dedent("""\
    #!/usr/bin/env python3
    import os, sys, time
    lines = open("hypoDD.inp").read().splitlines()
    k = next(i for i, l in enumerate(lines) if "solution control" in l.lower())
    isolv = int(lines[k + 1].split()[1])
    open("hypoDD.log", "w").write("1D ray tracing\\n")
    for it in range(1, 4):
        open(f"hypoDD.reloc.001.{it:03d}", "w").write("1\\n")
        if isolv == 1 and os.environ.get("HANG"):
            time.sleep(3600)
        time.sleep(0.2)
    open("hypoDD.reloc", "w").write(f"1 solver {isolv}\\n")
    print(f"done isolv={isolv}")
""")


@pytest.fixture
def fake_hypodd(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    exe = bin_dir / "hypoDD"
    exe.write_text(FAKE)
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(hypodd, "_SVD_STALL_FLOOR_S", 1.0)
    monkeypatch.setattr(hypodd, "_SVD_STALL_FACTOR", 2.0)
    run = tmp_path / "run"
    run.mkdir()
    return run


INP = HypoDDInp(isolv=1, iter_sets=((3, -9, -9, -9, -9, 1, 0.5, 10, -9, 8),),
                nlay=2, ratio=1.73, top=(0.0, 10.0), vel=(5.5, 6.3))


def test_hung_svd_falls_back_to_lsqr(fake_hypodd, monkeypatch):
    monkeypatch.setenv("HANG", "1")
    reloc = hypodd._exec_hypodd(str(fake_hypodd), INP, adapt_damping=False)
    assert open(reloc).read().split()[-1] == "2"                         # relocated by LSQR
    assert (fake_hypodd / "hypoDD.inp_svd_attempt").exists()             # the SVD inp kept
    kept = fake_hypodd / "reloc_svd_attempt"
    assert sorted(os.listdir(kept)) == ["hypoDD.log", "hypoDD.reloc.001.001", "hypoDD.sum"]
    assert "killed: SVD iteration 2" in (kept / "hypoDD.sum").read_text()


def test_healthy_svd_is_unchanged(fake_hypodd):
    reloc = hypodd._exec_hypodd(str(fake_hypodd), INP, adapt_damping=False)
    assert open(reloc).read().split()[-1] == "1"                         # SVD result kept
    assert not (fake_hypodd / "hypoDD.inp_svd_attempt").exists()
    assert not (fake_hypodd / "reloc_svd_attempt").exists()
    assert sorted(os.listdir(fake_hypodd / "reloc")) == [f"hypoDD.reloc.001.{i:03d}" for i in (1, 2, 3)]


@pytest.mark.parametrize("cc_file", [None, "dt.cc"])
@pytest.mark.parametrize("isolv", [1, 2])
def test_solver_is_read_with_and_without_a_cc_file(tmp_path, cc_file, isolv):
    inp = HypoDDInp(isolv=isolv, cc_file=cc_file, iter_sets=INP.iter_sets, nlay=2, top=(0.0, 10.0), vel=(5.5, 6.3))
    (tmp_path / "hypoDD.inp").write_text(hypodd.build_hypodd_inp(inp))
    assert hypodd.getattr_isolv_is_svd(str(tmp_path)) is (isolv == 1)
