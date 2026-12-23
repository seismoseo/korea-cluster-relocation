"""A one-letter network code (the Swiss school network "S") keeps the columns of the HYPOINVERSE station file and
gives one HypoDD station label without a blank in station.dat, the .pha file and dt.cc.

Before, write_sta wrote the network unpadded: every later column of that line moved one place to the left,
HYPOINVERSE stopped with "ERROR READING STATION FILE" and located nothing (Les Diablerets 2026, stations S.GBERN and
S.KSBRG, 2026-12-23). Lines of two-letter networks are unchanged."""
import shutil
import subprocess

import pytest

from pipeline.core import hypodd, hypoinverse, xcorr

TWO = ("AIGLE", "CH", 46.34176, 6.95295)
ONE = ("GBERN", "S", 46.9591, 7.4295)


def old_line(sta, net, la, lo):
    """The line as written before the fix (two-letter networks must stay byte-identical)."""
    lat = "{:2} {:7.4f}{}".format(int(la), 60 * (la - int(la)), "N")
    lon = "{:3} {:7.4f}{}".format(int(lo), 60 * (lo - int(lo)), "E")
    return "{:<5} {}  HHZ  {}{}{:4}\n".format(sta, net, lat, lon, 0)


def test_station_line_columns():
    two, one = hypoinverse._hyp_sta_line(*TWO), hypoinverse._hyp_sta_line(*ONE)
    assert two == old_line(*TWO)
    assert len(one) == len(two)
    assert (one[0:5], one[6:8], one[10:13]) == ("GBERN", "S ", "HHZ")
    assert one[25] == "N" and one[37] == "E"                       # where _sta_to_stationdat reads the hemispheres
    assert one.index("46 57.5460N") == two.index("46 20.5056N") == 15


def test_station_dat_label(tmp_path):
    sta = tmp_path / "x_hyp.sta"
    sta.write_text(hypoinverse._hyp_sta_line(*TWO) + hypoinverse._hyp_sta_line(*ONE))
    hypodd._sta_to_stationdat(str(sta), str(tmp_path / "station.dat"))
    rows = [line.split() for line in (tmp_path / "station.dat").read_text().splitlines()]
    assert [r[0] for r in rows] == ["CHAIGLE", "SGBERN"]
    assert all(len(r) == 3 for r in rows)
    assert float(rows[1][1]) == pytest.approx(ONE[2], abs=1e-5) and float(rows[1][2]) == pytest.approx(ONE[3], abs=1e-5)


def test_pha_label_without_blank(tmp_path):
    header = "# 2026 10 21  5 21 55.46  46.2898    7.1723    8.37 0.00  0.57  1.18  0.24          1\n"
    two = "CHSARC      2.580   0.500   P\n"
    pha = tmp_path / "x.pha"
    pha.write_text(header + "S GBERN     1.740   1.000   P\n" + two + "S GBERN     2.800  -0.500   S\n")
    hypodd._fix_pha_station_labels(str(pha))
    lines = pha.read_text().splitlines(keepends=True)
    assert lines[0] == header and lines[2] == two
    assert [line.split() for line in (lines[1], lines[3])] == [["SGBERN", "1.740", "1.000", "P"],
                                                              ["SGBERN", "2.800", "-0.500", "S"]]
    assert len(lines[1]) == len(two)                               # the label field keeps its width
    assert xcorr._fmt("S", "S.GBERN", 0.01, 0.9, "P").split()[0] == "SGBERN"     # the dt.cc label is the same


@pytest.mark.skipif(shutil.which("hyp1.40") is None, reason="HYPOINVERSE (hyp1.40) is not on PATH")
def test_hypoinverse_reads_the_station_file(tmp_path):
    (tmp_path / "x_hyp.sta").write_text(hypoinverse._hyp_sta_line(*TWO) + hypoinverse._hyp_sta_line(*ONE))
    out = subprocess.run(["hyp1.40"], input=b"LET 5 2 0 0 0\nSTA 'x_hyp.sta'\nSTO\n", cwd=tmp_path,
                         capture_output=True, timeout=60).stdout.decode(errors="replace")
    assert "ERROR READING STATION FILE" not in out
    (tmp_path / "old_hyp.sta").write_text(old_line(*TWO) + old_line(*ONE))
    old = subprocess.run(["hyp1.40"], input=b"LET 5 2 0 0 0\nSTA 'old_hyp.sta'\nSTO\n", cwd=tmp_path,
                         capture_output=True, timeout=60).stdout.decode(errors="replace")
    assert "ERROR READING STATION FILE" in old                     # the fault this test guards against
