"""
HypoDD relative relocation backbone (ports `2.HypoDD/00.ph2dt` + `01.dt.ct`).

  prep_ph2dt(cfg)  : copy the HYPOINVERSE .arc (kim1983, matching the dt.ct 1-D model),
                     patch S-phase flag (ES@col46 -> 'N'@col11), ncsn2pha -> .pha (+ _mod
                     copy), build station.dat from <Region>_hyp.sta, write ph2dt.inp.
  run_ph2dt(cfg)   : run ph2dt -> dt.ct, event.dat, event.sel.
  run_dtct(cfg)    : copy ph2dt outputs into 01.dt.ct/, write hypoDD.inp (catalog-only,
                     IDAT=2), run hypoDD -> hypoDD.reloc (+ .loc/.res).

Binaries ncsn2pha, ph2dt, hypoDD must be on PATH.
The dt.cc cross-correlation branch is built in core/xcorr.py + run_dtcc here.
"""
from __future__ import annotations

import dataclasses
import os
import re
import shutil
import subprocess
from glob import glob

from pipeline import config

# dt.cc inter-event distance cutoffs (WDCC/WDCT) are scaled to the cluster size when LSQR is used:
# a cluster of diameter >= DTCC_DIST_REF_KM keeps the configured cutoffs; tighter clusters shrink
# them (so long-distance pairs to spatially peripheral, poorly-linked events are cut and those
# events drop out instead of destabilising the LSQR solution). Never tighter than DTCC_DIST_FMIN x.
DTCC_DIST_REF_KM = 1.5
DTCC_DIST_FMIN = 0.1


# ---------------------------------------------------------------- ph2dt prep
def _patch_arc_es(src_arc, dst_arc):
    """HypoDD wants the S-phase weight flag patched: 'ES' at col 46 -> 'N' at col 11."""
    with open(src_arc) as f:
        lines = f.readlines()
    with open(dst_arc, "w") as f:
        for line in lines:
            if line[46:48] == "ES":
                f.write(line[:11] + "N" + line[12:])
            else:
                f.write(line)


def _fix_pha_longitude(pha_path, east=True):
    """ncsn2pha is a USGS NorCal tool that assumes WEST longitude, so it writes
    Korean EAST longitudes as negative (e.g. -127.7273). The original workflow
    flipped the sign by hand; we automate it here by turning the longitude's minus
    into a space (preserving column width) in each '#' event header. Without this,
    every station sits >MAXDIST away and ph2dt produces an empty dt.ct.
    For a WEST-longitude cluster (east=False) ncsn2pha's negative sign is already
    right, so nothing is changed (flipping it would relocate a mirror image)."""
    if not east:
        return
    lines = open(pha_path).readlines()
    with open(pha_path, "w") as f:
        for line in lines:
            if line.startswith("#"):
                lon = line.split()[8]                 # YR MO DY HR MI SC LAT LON ...
                if lon.startswith("-"):
                    line = line.replace("-" + lon[1:], " " + lon[1:], 1)
            f.write(line)


def _fix_pha_station_labels(pha_path):
    """ncsn2pha writes a station label as the two network columns followed by the site code, so a one-letter
    network gives a label with a blank inside ("S GBERN") and ph2dt, which reads the line free-format, takes the
    site code for the travel time. Close the blank ("SGBERN", the label _sta_to_stationdat and the dt.cc writer
    use), keeping the width of the label field; lines of two-letter networks are not changed."""
    lines = open(pha_path).readlines()
    fixed = [line if line.startswith("#") or len(line) < 7 or line[0] == " " or line[1] != " "
             else (line[0] + line[2:7]).ljust(7) + line[7:] for line in lines]
    if fixed != lines:
        with open(pha_path, "w") as f:
            f.writelines(fixed)


def _sta_to_stationdat(hyp_sta, station_dat):
    """Convert <Region>_hyp.sta (HYPOINVERSE) -> HypoDD station.dat (NETSTA lat lon), signed by the
    hemisphere letters (col 26 N/S, col 38 E/W). A one-letter network leaves no blank in the label."""
    with open(hyp_sta) as f:
        lines = f.readlines()
    with open(station_dat, "w") as f:
        for line in lines:
            net, sta = line[6:8].strip(), line[0:5].replace(" ", "")
            lat = round(int(line[15:17]) + float(line[18:25]) / 60, 5)
            lon = round(int(line[26:29]) + float(line[30:37]) / 60, 5)
            if line[25:26] == "S":
                lat = -lat
            if line[37:38] == "W":
                lon = -lon
            f.write(f"{net}{sta} {lat} {lon}\n")


PH2DT_INP = """* ph2dt.inp - input control file for program ph2dt
* Input station file:
station.dat
* Input phase file:
{pha}
*MINWGHT MAXDIST MAXSEP MAXNGH MINLNK MINOBS MAXOBS
   {MINWGHT}       {MAXDIST}     {MAXSEP}    {MAXNGH}     {MINLNK}      {MINOBS}     {MAXOBS}
"""


def prep_ph2dt(cfg, velmodel="kim1983"):
    """Build the ph2dt input set from the HYPOINVERSE .arc of `velmodel`."""
    d = config.assert_writable(config.ph2dt_dir(cfg))
    os.makedirs(d, exist_ok=True)
    region = cfg.region

    arc = os.path.join(d, f"{region}.arc")
    shutil.copyfile(config.arc_file(cfg, velmodel), arc)
    _patch_arc_es(arc, os.path.join(d, f"{region}_dd.arc"))

    subprocess.run(["ncsn2pha", f"{region}_dd.arc", f"{region}.pha"],
                   cwd=d, check=True, stdout=subprocess.DEVNULL)
    _fix_pha_longitude(os.path.join(d, f"{region}.pha"), east=cfg.epicenter[1] >= 0)
    _fix_pha_station_labels(os.path.join(d, f"{region}.pha"))
    shutil.copyfile(os.path.join(d, f"{region}.pha"), os.path.join(d, f"{region}_mod.pha"))

    _sta_to_stationdat(config.sta_hyp_file(cfg), os.path.join(d, "station.dat"))

    p = cfg.ph2dt
    with open(os.path.join(d, "ph2dt.inp"), "w") as f:
        f.write(PH2DT_INP.format(pha=f"{region}_mod.pha", MINWGHT=p.MINWGHT,
                                 MAXDIST=p.MAXDIST, MAXSEP=p.MAXSEP, MAXNGH=p.MAXNGH,
                                 MINLNK=p.MINLNK, MINOBS=p.MINOBS, MAXOBS=p.MAXOBS))
    return d


def run_ph2dt(cfg):
    d = config.ph2dt_dir(cfg)
    subprocess.run(["ph2dt", "ph2dt.inp"], cwd=d, check=True, stdout=subprocess.DEVNULL)
    return d  # leaves dt.ct, event.dat, event.sel


# ------------------------------------------------------------- hypoDD.inp
def _velmodel(cfg, name=None):
    """The cluster's VelModel called `name` (default: its first model)."""
    models = cfg.velocity_models
    if name is None:
        return models[0]
    for m in models:
        if m.name == name:
            return m
    raise ValueError(f"velocity model {name!r} not in cluster {cfg.name}: {[m.name for m in models]}")


def resolve_layers(cfg, inp, velmodel=None):
    """`inp` with its 1-D layers filled from the P rows of `velmodel` when it has none of its own,
    so the relocation uses the same model as the location. Explicit nlay/top/vel are kept."""
    if inp.top and inp.vel:
        return inp if inp.nlay else dataclasses.replace(inp, nlay=len(inp.top))
    p_rows = _velmodel(cfg, velmodel).p_rows
    return dataclasses.replace(inp, nlay=len(p_rows), top=tuple(r[1] for r in p_rows),
                               vel=tuple(r[0] for r in p_rows))


def _layers_from_inp_file(inp, path):
    """`inp` with the 1-D layers read from an existing hypoDD.inp (the main run's), if it has none."""
    if inp.top and inp.vel:
        return inp
    lines = [l.strip() for l in open(path)]
    i = next(k for k, l in enumerate(lines) if l.startswith("*--- 1D model"))
    nlay, ratio = lines[i + 1].split()[:2]
    top = tuple(float(x) for x in lines[i + 3].split())
    vel = tuple(float(x) for x in lines[i + 5].split())
    return dataclasses.replace(inp, nlay=int(nlay), ratio=float(ratio), top=top, vel=vel)


def _inp_force_lsqr(inp_path):
    """Flip the solution-control line of an existing hypoDD.inp to ISOLV=2 (LSQR) in place. Used by the
    bootstrap when the resampled dt set would overflow the binary's compiled SVD MAXDATA0 limit, so the
    replicas use the SAME solver the main run fell back to (`_exec_hypodd`). No-op if already LSQR."""
    with open(inp_path) as f:
        lines = f.readlines()
    for k, ln in enumerate(lines):
        if "solution control" in ln.lower() and k + 1 < len(lines):
            p = lines[k + 1].split()
            if len(p) >= 3 and p[1] != "2":
                p[1] = "2"
                lines[k + 1] = "    " + "       ".join(p[:3]) + "\n"
            break
    with open(inp_path, "w") as f:
        f.writelines(lines)


def build_hypodd_inp(inp, iter_sets=None) -> str:
    """Render a hypoDD.inp string from a HypoDDInp. The first (cross-correlation)
    data line is left blank when inp.cc_file is None -> catalog-only relocation.
    `iter_sets` overrides inp.iter_sets (used by the adaptive-damping loop)."""
    # cc and src are read by HypoDD's getinp as filename lines; blank => none.
    cc = inp.cc_file or ""
    src = ""
    rows = inp.iter_sets if iter_sets is None else iter_sets
    iters = "\n".join("    " + "  ".join(str(x) for x in row) for row in rows)
    if not (inp.nlay and inp.top and inp.vel):
        raise ValueError("hypoDD.inp has no 1-D layers: pass the HypoDDInp through resolve_layers()")
    top = "  ".join(str(x) for x in inp.top)
    vel = "  ".join(str(x) for x in inp.vel)
    return f"""* RELOC.INP
*--- input file selection
* cross correlation diff times:
{cc}
* catalog P diff times:
dt.ct
* event file:
{inp.event_file}
* station file:
station.dat
*--- output file selection
* original locations:
hypoDD.loc
* relocations:
hypoDD.reloc
* station information:
hypoDD.sta
* residual information:
hypoDD.res
* source parameter information:
*hypoDD.src
{src}
*--- data type selection: IDAT IPHA DIST
    {inp.idat}     {inp.ipha}     {inp.dist}
*--- event clustering: OBSCC OBSCT
    {inp.obscc}      {inp.obsct}
*--- solution control: ISTART ISOLV NSET
    {inp.istart}       {inp.isolv}       {len(rows)}
*--- data weighting: NITER WTCCP WTCCS WRCC WDCC WTCTP WTCTS WRCT WDCT DAMP
{iters}
*--- 1D model: NLAY RATIO
   {inp.nlay}     {inp.ratio}
* TOP
{top}
* VEL
{vel}
*--- event selection: CID / ID
    0
"""


def getattr_isolv_is_svd(d):
    """True when the hypoDD.inp in `d` selects SVD (ISOLV=1) — the only solver that can hit
    the compiled MAXDATA0 array limit. Used to attribute a silent iteration-1 abort.
    The line after the '*--- solution control' comment holds ISTART ISOLV NSET (as in `_inp_force_lsqr`).
    A fixed row count is wrong: a catalog-only inp has no cross-correlation file line, which moves it."""
    try:
        lines = open(os.path.join(d, "hypoDD.inp"), errors="replace").read().splitlines()
        k = next(i for i, ln in enumerate(lines) if "solution control" in ln.lower())
        return int(lines[k + 1].split()[1]) == 1
    except Exception:
        return False


class _MaxData0Overflow(RuntimeError):
    """Raised when hypoDD aborts with 'STOP >>> Increase MAXDATA0' — the SVD array
    limit has been exceeded. Caught by `_exec_hypodd` to auto-fallback to LSQR."""


class _SvdStalled(RuntimeError):
    """Raised when an SVD hypoDD run stops making progress (see `_run_svd_watched`). Caught by
    `_exec_hypodd` to fall back to LSQR, as for `_MaxData0Overflow`."""


# HypoDD's SVD (svd.f, Golub-Reinsch) iterates until the off-diagonal terms fall below EPS and has no
# iteration cap, so a matrix holding NaN or Inf (e.g. after an event is pushed above the surface by a
# poorly constrained first step) makes it loop forever at 100 % CPU. Seen on the Les Diablerets 2026
# dt.ct run: iteration 1 took under a second, iteration 2 was still running after 30 minutes.
# An SVD iteration is treated as hung when it runs longer than both _SVD_STALL_FLOOR_S and
# _SVD_STALL_FACTOR times the slowest earlier iteration of the same run; the first iteration, which has
# nothing to compare with, gets _SVD_FIRST_ITER_LIMIT_S. Measured before this was written: the slowest
# iteration of 272 SVD runs on disk took 2.1 s (G 9248 x 140); the compiled maximum (MAXDATA0 100,000 rows,
# MAXEVE0 215 events, 860 columns) scales that to roughly 15 minutes, inside the first-iteration limit.
_SVD_STALL_FLOOR_S = 300.0
_SVD_STALL_FACTOR = 50.0
_SVD_FIRST_ITER_LIMIT_S = 3600.0


def _run_svd_watched(d, poll_s=2.0):
    """Run hypoDD in `d` like subprocess.run(capture_output=True), watching its per-iteration output
    files (hypoDD.reloc.0*, written after every iteration). Kills it and raises `_SvdStalled` when one
    iteration runs past the limit above. Returns a CompletedProcess."""
    import time
    t_wall = time.time() - 1.0                                  # files of THIS run only (mtime >= launch)
    proc = subprocess.Popen(["hypoDD", "hypoDD.inp"], cwd=d, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, errors="replace")
    t_last, n_done, slowest = time.monotonic(), 0, 0.0
    while True:
        try:
            out, err = proc.communicate(timeout=poll_s)        # keeps the output read so far on timeout
            return subprocess.CompletedProcess(proc.args, proc.returncode, out, err)
        except subprocess.TimeoutExpired:
            pass
        now = time.monotonic()
        n = sum(1 for f in glob(os.path.join(d, "*.reloc.0*")) if os.path.getmtime(f) >= t_wall)
        if n > n_done:
            slowest = max(slowest, now - t_last)
            t_last, n_done = now, n
        limit = (_SVD_FIRST_ITER_LIMIT_S if n_done == 0
                 else max(_SVD_STALL_FLOOR_S, _SVD_STALL_FACTOR * slowest))
        if now - t_last > limit:
            proc.kill()
            out, err = proc.communicate()
            with open(os.path.join(d, "hypoDD.sum"), "w") as f:
                f.write((out or "") + ("\n--- stderr ---\n" + err if err else "")
                        + f"\n--- killed: SVD iteration {n_done + 1} ran {now - t_last:.0f} s "
                          f"(limit {limit:.0f} s; slowest earlier iteration {slowest:.1f} s) ---\n")
            keep = os.path.join(d, "reloc_svd_attempt")         # the hung attempt's iterations, kept apart
            os.makedirs(keep, exist_ok=True)
            for f in glob(os.path.join(d, "*.reloc.0*")):
                shutil.move(f, os.path.join(keep, os.path.basename(f)))
            shutil.copyfile(os.path.join(d, "hypoDD.sum"), os.path.join(keep, "hypoDD.sum"))
            if os.path.exists(os.path.join(d, "hypoDD.log")):
                shutil.copyfile(os.path.join(d, "hypoDD.log"), os.path.join(keep, "hypoDD.log"))
            raise _SvdStalled(f"hypoDD SVD made no progress in iteration {n_done + 1} for "
                              f"{now - t_last:.0f} s (limit {limit:.0f} s; slowest earlier iteration "
                              f"{slowest:.1f} s)")


def _exec_hypodd_once(d, timeout=None, svd_watch=False):
    """Run hypoDD once in directory `d` (which must already hold hypoDD.inp + inputs),
    capture stdout to hypoDD.sum, archive per-iteration *.reloc.0* into reloc/, and
    guard against an empty reloc. Returns the hypoDD.reloc path.

    Raises `_MaxData0Overflow` specifically for the SVD-array-limit failure (so
    `_exec_hypodd` can transparently retry with LSQR); plain `RuntimeError` for any
    other empty-reloc cause.

    `timeout` (seconds, default None = unbounded) caps the subprocess wall-clock and
    raises `subprocess.TimeoutExpired` on overrun — bootstrap callers catch that to
    drop pathological resampled replicas that send LSQR into an infinite damping loop
    (see `bootstrap_relocation._one`). Real calls keep `timeout=None` so a slow but
    valid run is never killed mid-iteration.

    `svd_watch=True` (real SVD calls, from `_exec_hypodd`) runs it under `_run_svd_watched`,
    which raises `_SvdStalled` when one iteration hangs; the overall run time stays unbounded."""
    os.makedirs(os.path.join(d, "reloc"), exist_ok=True)
    # Remove any hypoDD.reloc left by a PREVIOUS run before launching. hypoDD's
    # "STOP >>> Increase MAXDATA0" aborts with exit code 0 and (depending on the build)
    # may write the message straight to the terminal rather than the captured pipes, so
    # a stale non-empty .reloc would otherwise satisfy the freshness check below and the
    # overflow would be silently mistaken for a successful relocation.
    _stale = os.path.join(d, "hypoDD.reloc")
    if os.path.exists(_stale):
        os.remove(_stale)
    if svd_watch and timeout is None:
        proc = _run_svd_watched(d)
    else:
        proc = subprocess.run(["hypoDD", "hypoDD.inp"], cwd=d,
                              capture_output=True, text=True, errors="replace", timeout=timeout)
    # Capture BOTH stdout and stderr into hypoDD.sum — hypoDD's STOP/ERROR messages
    # (including 'STOP >>> Increase MAXDATA0') go to stderr, while the normal progress
    # output goes to stdout. Without stderr we can't detect why the run aborted.
    sum_text = (proc.stdout or "")
    if proc.stderr:
        sum_text += "\n--- stderr ---\n" + proc.stderr
    with open(os.path.join(d, "hypoDD.sum"), "w") as out:
        out.write(sum_text)
    for f in glob(os.path.join(d, "*.reloc.0*")):           # like the baseline hypoDD.sh
        shutil.move(f, os.path.join(d, "reloc", os.path.basename(f)))
    reloc = os.path.join(d, "hypoDD.reloc")
    if not os.path.exists(reloc) or os.path.getsize(reloc) == 0:
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        # Detect the SVD-array-limit failure specifically so `_exec_hypodd` can
        # transparently retry with LSQR. The hypoDD source prints
        # "STOP >>> Increase MAXDATA0 in hypoDD.inc..." to **stderr** on that path,
        # and may also print a related complaint on stdout.
        # Some hypoDD builds write the STOP straight to the controlling terminal, so it
        # reaches neither pipe. Fall back to the log: an SVD run that aborts on the array
        # limit stops inside ITERATION 1 (right after "1D ray tracing"), leaving a log with
        # no completed iteration. Treat that as the same overflow so the LSQR retry fires.
        _log = os.path.join(d, "hypoDD.log")
        _log_txt = open(_log, errors="replace").read() if os.path.exists(_log) else ""
        _aborted_iter1 = ("1D ray tracing" in _log_txt
                          and "Iteration 1 finished" not in _log_txt)
        if "MAXDATA0" in combined or (_aborted_iter1 and getattr_isolv_is_svd(d)):
            raise _MaxData0Overflow(
                "hypoDD SVD array overflow (MAXDATA0) — dt observations exceed the "
                "compiled SVD limit for this binary")
        tail = combined.strip().splitlines()[-5:]
        raise RuntimeError(
            "hypoDD produced no relocations. Last stdout+stderr lines:\n  "
            + "\n  ".join(tail)
            + "\n(Common causes: bad dt input, all events dropped by clustering, or "
            "the binary's MAXDATA0 limit if MAXDATA0 appears above.)")
    return reloc


_CND_RE = re.compile(r"acond \(CND\)=\s*([0-9.]+)")
_KV_RE = re.compile(r"([a-z_]+)=\s*(-?[0-9.]+)")


def _parse_iteration_cnds(log_path):
    """Pair each LSQR iteration's weighting signature with its condition number, from hypoDD.log.

    Each iteration prints a `Weighting parameters for this iteration:` block (wt_ccp/wt_ccs/maxr_cc/
    maxd_cc, wt_ctp/wt_cts/maxr_ct/maxd_ct, damp) followed by `... acond (CND)= <value>`. Returns a
    list of (signature, cnd) where signature = (wt_ccp,wt_ccs,maxr_cc,maxd_cc,wt_ctp,wt_cts,maxr_ct,
    maxd_ct) — enough to match each iteration to its iter_sets row regardless of NITER bookkeeping."""
    out, cur = [], None
    if not os.path.exists(log_path):
        return out
    for line in open(log_path, errors="ignore"):
        if "Weighting parameters for this iteration" in line:
            cur = {}
        elif cur is not None and ("wt_ccp=" in line or "wt_ctp=" in line):
            cur.update({k: float(v) for k, v in _KV_RE.findall(line)})
        elif cur is not None and "acond (CND)=" in line:
            m = _CND_RE.search(line)
            if m:
                sig = tuple(cur.get(k) for k in ("wt_ccp", "wt_ccs", "maxr_cc", "maxd_cc",
                                                 "wt_ctp", "wt_cts", "maxr_ct", "maxd_ct"))
                out.append((sig, float(m.group(1))))
            cur = None
    return out


def _UNUSED(v):
    """Is this weighting-column value hypoDD's 'unused' sentinel?

    The inp uses -9; the .log prints the same column as an unparsable blank/dash (-> None)
    or as -999. Treat all three as one equivalence class so a logged iteration can be matched
    back to its iter_sets row. Without this, `_max_cnd_per_set` matches nothing, the adaptive
    LSQR damping loop breaks on `if not cnds` and DAMP is left at the SVD defaults -- i.e. LSQR
    runs under-damped (CND >> the 40-80 band) and the cluster centroid can drift kilometres.
    """
    return v is None or v <= -8.5


def _max_cnd_per_set(log_path, iter_sets, tol=0.02):
    """Worst (max) condition number per weighting set, matching each logged iteration to its
    iter_sets row by weighting signature (row cols 1..8 = WTCCP..WDCT). Returns {row_idx: max_cnd}."""
    res = {}
    for sig, cnd in _parse_iteration_cnds(log_path):
        for i, row in enumerate(iter_sets):
            rsig = [float(x) for x in row[1:9]]
            ok = True
            for a, b in zip(sig, rsig):
                if _UNUSED(b) or _UNUSED(a):        # sentinel column: must agree on being unused
                    if not (_UNUSED(a) and _UNUSED(b)):
                        ok = False
                        break
                elif abs(a - b) > tol + tol * abs(b):
                    ok = False
                    break
            if ok:
                res[i] = max(res.get(i, 0.0), cnd)
                break
    return res


def _cluster_diameter_km(cfg):
    """Characteristic cluster diameter (km) from the dt.ct relocation = 2 x the 95th-percentile
    epicentral distance from the centroid. Used to size the dt.cc inter-event distance cutoffs.
    Returns None if there is no dt.ct relocation yet."""
    import numpy as np
    from pipeline.core import sumio
    p = os.path.join(config.dtct_dir(cfg), "hypoDD.reloc")
    if not os.path.exists(p):
        return None
    d = sumio.read_reloc(p)
    if not len(d):
        return None
    r = np.sqrt((d.x - d.x.mean()) ** 2 + (d.y - d.y.mean()) ** 2) / 1000.0
    return 2.0 * float(np.percentile(r, 95))


def _scale_distance_cutoffs(iter_sets, cluster_km, ref_km=DTCC_DIST_REF_KM, fmin=DTCC_DIST_FMIN):
    """Scale each weighting set's inter-event distance cutoffs (WDCC = col 4, WDCT = col 8) to the
    cluster size: factor f = clamp(cluster_km / ref_km, fmin, 1). A '-9' (no cutoff) stays '-9'.
    Returns (scaled_iter_sets, f)."""
    f = min(1.0, max(fmin, cluster_km / ref_km))
    out = []
    for row in iter_sets:
        row = list(row)
        for col in (4, 8):
            if row[col] != -9:
                row[col] = round(row[col] * f, 2)
        out.append(tuple(row))
    return tuple(out), f


def _exec_hypodd(d, inp, adapt_damping=False, cnd_range=(40.0, 80.0), max_attempts=12):
    """Run hypoDD in `d`, writing hypoDD.inp from `inp`. For LSQR runs with `adapt_damping`, modulate
    each weighting set's DAMP so its condition number (CND) lands in `cnd_range` — the HypoDD-
    recommended ~40–80 band. SVD (isolv=1) has no damping to tune, so it just runs once.

    **Auto SVD→LSQR fallback**: when SVD overflows MAXDATA0 (the dt observations exceed the
    binary's compiled SVD array limit) we transparently retry with LSQR (isolv=2) and
    adaptive damping enabled — no manual rebuild of hypoDD.inp needed. This makes
    `run_dtct` / `run_dtcc` resilient on large clusters (e.g. Yeoncheon, ~100 events with
    ~2,800 picks). The fallback prints a one-line note so the user sees what happened.

    Why: with LSQR (forced when the dt data exceeds the SVD MAXDATA0 limit) a too-small DAMP leaves
    the system ill-conditioned (CND ≫ 80); poorly-linked events (e.g. those with no cross-correlation
    data) then take wild, unstable steps. Higher DAMP lowers CND and stabilises them. HypoDD is cheap
    for these clusters, so we iterate: run → read CND per set → nudge DAMP toward the band → re-run."""
    if not (adapt_damping and getattr(inp, "isolv", 1) == 2):
        with open(os.path.join(d, "hypoDD.inp"), "w") as f:
            f.write(build_hypodd_inp(inp))
        try:
            return _exec_hypodd_once(d, svd_watch=getattr(inp, "isolv", 1) == 1)
        except (_MaxData0Overflow, _SvdStalled) as e:
            # SVD array overflow, or an SVD run that hung (see _run_svd_watched) — transparently
            # retry with LSQR + adaptive damping.
            # Only meaningful when we were ON SVD; if isolv is already 2 the binary
            # has a different limit issue and we should not silently loop.
            if getattr(inp, "isolv", 1) != 1:
                raise
            why = "MAXDATA0 overflow" if isinstance(e, _MaxData0Overflow) else f"run hung ({e})"
            print(f"  [hypodd] SVD {why} — auto-falling back to LSQR "
                  f"(isolv=2) with adaptive damping; original isolv=1 inp preserved in "
                  f"hypoDD.inp_svd_attempt.")
            shutil.move(os.path.join(d, "hypoDD.inp"),
                        os.path.join(d, "hypoDD.inp_svd_attempt"))
            inp_lsqr = dataclasses.replace(inp, isolv=2)
            # Recurse into the LSQR adaptive-damping branch (the `else` below).
            return _exec_hypodd(d, inp_lsqr, adapt_damping=True,
                                cnd_range=cnd_range, max_attempts=max_attempts)

    lo, hi = cnd_range
    mid = (lo + hi) / 2.0
    sets = [list(r) for r in inp.iter_sets]                 # mutable working copy (DAMP = col -1)
    int_damp = [isinstance(r[-1], int) for r in inp.iter_sets]
    best, history, reloc = None, [], None
    for attempt in range(max_attempts):
        with open(os.path.join(d, "hypoDD.inp"), "w") as f:
            f.write(build_hypodd_inp(inp, iter_sets=sets))
        reloc = _exec_hypodd_once(d)
        cnds = _max_cnd_per_set(os.path.join(d, "hypoDD.log"), sets)
        if not cnds:                                        # nothing to tune on (e.g. no CND logged)
            break
        score = max(max(0.0, c - hi) + max(0.0, lo - c) for c in cnds.values())
        history.append(([s[-1] for s in sets], {k: round(v, 1) for k, v in sorted(cnds.items())},
                        round(score, 1)))
        if best is None or score < best[0]:
            best = (score, [list(r) for r in sets])
        if score <= 0.0:                                    # every set inside the band
            break
        for i, c in cnds.items():                           # higher DAMP -> lower CND
            newd = sets[i][-1] * (c / mid) ** 0.5
            newd = min(2000.0, max(1.0, newd))
            sets[i][-1] = int(round(newd)) if int_damp[i] else round(newd, 2)
    # make the returned reloc correspond to the best damping found
    if best is not None and [list(r) for r in sets] != best[1]:
        with open(os.path.join(d, "hypoDD.inp"), "w") as f:
            f.write(build_hypodd_inp(inp, iter_sets=best[1]))
        reloc = _exec_hypodd_once(d)
    if history:
        with open(os.path.join(d, "damping_calibration.txt"), "w") as f:
            f.write(f"adaptive LSQR damping — target CND {lo:.0f}-{hi:.0f}\n"
                    "attempt: DAMP per set -> max CND per set (worst-band violation)\n")
            for a, (damps, cnds, score) in enumerate(history):
                f.write(f"  {a}: {damps} -> {cnds}  (score {score})\n")
            if best is not None:
                f.write(f"chosen DAMP per set: {[r[-1] for r in best[1]]}\n")
    return reloc


def run_dtct(cfg, velmodel="kim1983"):
    """Catalog-only (dt.ct) HypoDD relocation; returns the hypoDD.reloc path.
    Dispatches on cfg.reloc_backend: "hypodd" (legacy Fortran) or "relocdd_py".
    `velmodel` selects which located .sum drives the relocation (default kim1983)."""
    backend = getattr(cfg, "reloc_backend", "hypodd")
    if backend == "relocdd_py":
        from pipeline.core import relocdd_py_backend
        # Fortran-free: rebuild phase.dat + dt.ct from the located .sum (works for any
        # loc backend, and ensures a HypoSVI .sum actually drives the relocation rather
        # than reusing the HYPOINVERSE-derived Fortran 00.ph2dt output).
        return relocdd_py_backend.run_relocdd_py_full(cfg, velmodel=velmodel)
    src = config.ph2dt_dir(cfg)
    d = config.assert_writable(config.dtct_dir(cfg))
    os.makedirs(d, exist_ok=True)
    for fn in ("dt.ct", "event.dat", "event.sel", "station.dat"):
        s = os.path.join(src, fn)
        if os.path.exists(s):
            shutil.copyfile(s, os.path.join(d, fn))
    # dt.ct is a hard regression baseline — keep its damping fixed (no adaptive tuning).
    return _exec_hypodd(d, resolve_layers(cfg, cfg.hypodd_dtct, velmodel), adapt_damping=False)


def _event_cuspid(cfg, event_id, velmodel="kim1983"):
    """Map a UTC event_id (waveform-dir name) to its HypoDD cuspid via the canonical evmap."""
    from pipeline.core import sumio, evmap
    sumdf = sumio.read_sum(config.sum_file(cfg, velmodel))
    cusp = evmap.cuspid_of_dir(cfg).get(event_id)
    return cusp if cusp is not None and cusp in set(sumdf.id.astype(int)) else None


def run_dtcc(cfg, variant="default", velmodel=None):
    """Cross-correlation (dt.cc) HypoDD relocation for one variant; returns hypoDD.reloc.
    `velmodel` (the --arc-velmodel) supplies the 1-D layers when the variant has none of its own.

    Dispatches on cfg.reloc_backend: "hypodd" (legacy Fortran) or "relocdd_py".
    Requires `core.xcorr.run_xcorr` to have written the cc file (e.g. dt.cc_0.7_combined)
    into 02.dt.cc/. The "default" variant runs in 02.dt.cc/ itself; named variants
    (no_main, kim2011, ...) run in a 02.dt.cc/<variant>/ subdir. A variant whose
    event_file is "event.sel" relocates WITHOUT the mainshock: we rebuild event.sel from
    event.dat dropping the mainshock cuspid (ph2dt's own event.sel means something else)."""
    backend = getattr(cfg, "reloc_backend", "hypodd")
    if backend == "relocdd_py":
        from pipeline.core import relocdd_py_backend
        # Use the Fortran-FREE path (same as run_dtct): rebuild phase.dat/dt.ct from the located
        # .sum + SAC picks and run relocDD-py's own ph2dt+hypoDD, here augmented with the xcorr
        # dt.cc. (run_relocdd_py_dtcc fed the Fortran ph2dt event.dat, which relocDD-py's parser
        # can't read.) This also leaves the calibrated control file + resampling inputs under
        # <dtcc_dir>/_relocdd_py_full/ so relocdd_py_backend.bootstrap_relocation can re-invert.
        base = config.dtcc_dir(cfg)
        out_dir = base if variant == "default" else os.path.join(base, variant)
        os.makedirs(out_dir, exist_ok=True)
        ccf = cfg.hypodd_dtcc_variants[variant].cc_file
        cc_path = os.path.join(base, ccf) if ccf else None
        if cc_path and not os.path.exists(cc_path):
            raise FileNotFoundError(
                f"cross-correlation file {cc_path} not found — run the xcorr stage first.")
        return relocdd_py_backend.run_relocdd_py_full(
            cfg, velmodel=velmodel or cfg.fm_velmodel, cc_file=cc_path,
            out_dir_override=out_dir, dtcc_variant=variant)
    inp = resolve_layers(cfg, cfg.hypodd_dtcc_variants[variant], velmodel)
    base = config.dtcc_dir(cfg)
    d = config.assert_writable(base if variant == "default" else os.path.join(base, variant))
    os.makedirs(d, exist_ok=True)
    src = config.ph2dt_dir(cfg)
    for fn in ("dt.ct", "event.dat", "event.sel", "station.dat"):
        s = os.path.join(src, fn)
        if os.path.exists(s):
            shutil.copyfile(s, os.path.join(d, fn))
    if inp.event_file == "event.sel" and cfg.mainshock_event_id:
        cus = _event_cuspid(cfg, cfg.mainshock_event_id)
        if cus is not None:
            rows = open(os.path.join(d, "event.dat")).readlines()
            with open(os.path.join(d, "event.sel"), "w") as f:
                f.writelines(r for r in rows if r.split() and r.split()[-1] != str(cus))
    if inp.cc_file:                                          # xcorr wrote it under `base`
        cc_src = os.path.join(base, inp.cc_file)
        if not os.path.exists(cc_src):
            raise FileNotFoundError(
                f"cross-correlation file {cc_src} not found — run the xcorr stage first.")
        if os.path.realpath(d) != os.path.realpath(base):
            shutil.copyfile(cc_src, os.path.join(d, inp.cc_file))
    # dt.cc is report-only (judgment-dependent). When LSQR is forced (large dt set vs the SVD
    # MAXDATA0 limit), flexibly modulate two ill-conditioning levers: (1) the inter-event distance
    # cutoffs, scaled to the cluster size so spatially peripheral / poorly-linked events drop out;
    # (2) DAMP, tuned so the condition number stays in the ~40–80 band.
    adapt = (inp.isolv == 2)
    if adapt:
        L = _cluster_diameter_km(cfg)
        if L:
            scaled, f = _scale_distance_cutoffs(inp.iter_sets, L)
            inp = dataclasses.replace(inp, iter_sets=scaled)
            print(f"  [dt.cc:{variant}] LSQR: cluster diameter {L:.2f} km -> distance-cutoff "
                  f"scale {f:.2f}; adaptive damping on (CND target 40-80)")
    return _exec_hypodd(d, inp, adapt_damping=adapt)


def run_backbone(cfg, velmodel="kim1983"):
    """P5+P6: ph2dt prep -> ph2dt -> dt.ct relocation."""
    prep_ph2dt(cfg, velmodel=velmodel)
    run_ph2dt(cfg)
    return run_dtct(cfg)


# ------------------------------------------------------------- bootstrap errors
def _parse_dt_blocks(path):
    """Parse a HypoDD dt.ct/dt.cc file into [(header_line, [obs_lines]), ...] (newlines stripped).
    Blocks start with a `#` event-pair header; the following lines are the observations."""
    blocks, cur = [], None
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            if line.lstrip().startswith("#"):
                cur = (line, [])
                blocks.append(cur)
            elif cur is not None:
                cur[1].append(line)
    return blocks


def _write_dt_blocks(path, blocks):
    """Write [(header, [obs])] back to a dt file, skipping blocks left with no observations."""
    with open(path, "w") as f:
        for header, obs in blocks:
            if not obs:
                continue
            f.write(header + "\n")
            f.writelines(o + "\n" for o in obs)


def _resample_global(blocks, rng):
    """Global-observation bootstrap: pool every observation (tagged with its block), draw `len(pool)`
    with replacement, and regroup by block — keeping each block's original header (incl. the cc OTC),
    emitting only blocks that received ≥ 1 observation. Duplicates are allowed (HypoDD up-weights them)."""
    pool = [(bi, o) for bi, (_h, obs) in enumerate(blocks) for o in obs]
    if not pool:
        return blocks
    regrouped = [[] for _ in blocks]
    for k in rng.integers(0, len(pool), size=len(pool)):
        bi, o = pool[k]
        regrouped[bi].append(o)
    return [(blocks[bi][0], regrouped[bi]) for bi in range(len(blocks)) if regrouped[bi]]


def _seed_event_dat(src_event_dat, reloc_df):
    """Return an event.dat whose LAT/LON/DEPTH are replaced, per event ID, by that event's position in the
    main relocation (`reloc_df`) — so bootstrap replicas start from the converged solution instead of the
    raw catalog/HYPOINVERSE start. Events absent from the reloc keep their catalog line. Free-format
    columns: DATE TIME LAT LON DEPTH MAG EH EZ RMS ID."""
    pos = {int(r.id): (float(r.lat), float(r.lon), float(r.depth)) for r in reloc_df.itertuples()}
    out = []
    for line in open(src_event_dat):
        t = line.split()
        if len(t) >= 10 and t[-1].lstrip("-").isdigit() and int(t[-1]) in pos:
            la, lo, dp = pos[int(t[-1])]
            t[2], t[3], t[4] = f"{la:.4f}", f"{lo:.4f}", f"{dp:.3f}"
            out.append("  ".join(t) + "\n")
        else:
            out.append(line if line.endswith("\n") else line + "\n")
    return "".join(out)


def _bootstrap_meta(csv_path):
    """Read the `# bootstrap_errors n=.. seed=.. ..` provenance header of a cached errors CSV."""
    try:
        with open(csv_path) as f:
            head = f.readline()
    except OSError:
        return {}
    return {k: v for k, v in re.findall(r"(\w+)=(\S+)", head)}


def _event_set_tag(bdir):
    """(nev, evhash) of the branch dir's event.dat — cuspid-set provenance for the bootstrap
    cache, so augmenting a cluster (event set changes) auto-invalidates cached errors."""
    import hashlib
    cusps = []
    try:
        with open(os.path.join(bdir, "event.dat")) as f:
            cusps = sorted(ln.split()[-1] for ln in f if ln.strip())
    except OSError:
        pass
    return len(cusps), hashlib.md5(",".join(cusps).encode()).hexdigest()[:8]


# Probe wall-clock above which the bootstrap abandons SVD for adaptive-damped LSQR.
# A calibrated small-cluster SVD probe runs in seconds; 30 s means the replicas would
# cost hours, and LSQR gives the same error bars for this purpose at a fraction of it.
_SVD_PROBE_SLOW_S = 30.0


def bootstrap_relocation(cfg, branch="dtcc", n=1000, seed=0, cores=None, min_nboot=50, cache=True):
    """Bootstrap the **relative-location uncertainty** of a HypoDD relocation by resampling the
    differential-time data and re-inverting `n` times, then summarising the per-event scatter.

    Resampling is **global** (pool all observations, draw with replacement, regroup into pairs;
    `_resample_global`). The inversion is held FIXED — each replica copies the calibrated `hypoDD.inp`
    (tuned damping + distance cutoffs) and `event.dat`/`event.sel`/`station.dat` from the run dir, so
    only the data vary. `branch="dtcc"` resamples both `dt.ct` and the cc file (idat=3); `branch="dtct"`
    resamples `dt.ct` only. Each replica is **translation-aligned** to the main solution over common
    events (HypoDD relative locations are defined up to the cluster centroid), then per event we take
    the 3×3 covariance of the aligned X/Y/Z and report the **Gaussian 95% half-widths ex95/ey95/ez95 =
    1.96·σ** (suppressed for events seen in < `min_nboot` replicas). HypoDD's own ex/ey/ez are known to
    underestimate these (especially under LSQR).

    Deterministic: replica `i` uses `np.random.default_rng(seed + i)`. Result is cached to
    `bootstrap_errors.csv` in the branch dir (provenance header records n/seed); re-call loads the cache
    when n/seed match. Returns a DataFrame (one row per event)."""
    import tempfile
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    import pandas as pd
    from pipeline.core import sumio

    bdir = config.dtcc_dir(cfg) if branch == "dtcc" else config.dtct_dir(cfg)
    out_csv = os.path.join(bdir, "bootstrap_errors.csv")
    reloc0, inp0 = os.path.join(bdir, "hypoDD.reloc"), os.path.join(bdir, "hypoDD.inp")
    if not (os.path.exists(reloc0) and os.path.exists(inp0)):
        raise FileNotFoundError(
            f"need {branch} hypoDD.reloc + hypoDD.inp in {bdir} — run that relocation stage first")
    nev, evhash = _event_set_tag(bdir)
    if cache and os.path.exists(out_csv):
        meta = _bootstrap_meta(out_csv)
        if (meta.get("n") == str(n) and meta.get("seed") == str(seed) and meta.get("branch") == branch
                and meta.get("align") == "median" and meta.get("ci") == "percentile2.5-97.5"
                and meta.get("init") == "solution"
                and meta.get("nev") == str(nev) and meta.get("evhash") == evhash):
            return pd.read_csv(out_csv, comment="#")          # any mismatched tag invalidates the cache

    dt_files = ["dt.ct"] + ([cfg.hypodd_dtcc_variants["default"].cc_file] if branch == "dtcc" else [])
    base_blocks = {fn: _parse_dt_blocks(os.path.join(bdir, fn)) for fn in dt_files}
    aux = ("event.sel", "station.dat", "hypoDD.inp")          # event.dat is written solution-seeded
    main = sumio.read_reloc(reloc0)
    main_xyz = {int(r.id): (float(r.x), float(r.y), float(r.z)) for r in main.itertuples()}
    # Start every replica from the CONVERGED solution (not the raw catalog), so the error reflects the
    # data-driven spread around the solution, not each replica's ability to re-converge from a poor
    # initial absolute location (e.g. a shallow, large-azimuthal-gap event). ISTART=1 reads event.dat.
    seeded_event_dat = _seed_event_dat(os.path.join(bdir, "event.dat"), main)

    # Per-replica wall-clock cap. A direct HypoDD inversion of a calibrated cluster runs in
    # seconds; some bootstrap resamples land on rank-deficient dt subsets where LSQR enters
    # an infinite damping loop. Without a cap, one such replica pins a worker thread forever
    # and the whole bootstrap stalls. The cap must NOT be a fixed constant: on a heavily
    # oversubscribed shared box a perfectly healthy replica can run many times slower than
    # normal (observed: 41-event replicas at ~150 s under load ~176/64, silently zeroing
    # n_boot for every event when the cap was a fixed 120 s). The un-resampled probe below
    # is timed and the replica cap set to ~5× it (floor 120 s, ceiling 3600 s) — pathological
    # resamples still die quickly relative to the machine's actual speed.
    boot_timeout_s = 120
    # When the seeded (converged) start packs more dt within the distance cutoffs than the raw-catalog
    # main run, the SVD array overflows MAXDATA0 here even if the main run fit SVD. Then every replica
    # must run LSQR, or they abort with _MaxData0Overflow -> n_boot=0. CRUCIAL: a naive isolv 1->2 flip is
    # WRONG — it leaves SVD's tiny DAMP, which under-damps LSQR (CND >> 80) so weakly-tied events take wild
    # steps and fall out of the .reloc (n_boot=0 for them). Instead we re-solve the un-resampled probe with
    # PocketQuake's OWN adaptive-damping LSQR — the exact recipe run_dtcc uses for isolv=2 (cluster-scaled
    # distance cutoffs + DAMP tuned to CND 40-80) — and reuse that ONE calibrated hypoDD.inp for every
    # replica, so the solver method never changes which events are relocated. Small clusters that fit SVD
    # never overflow, so this is a no-op for them.
    use_lsqr = False
    calibrated_lsqr_inp = None                                   # adaptive-damped LSQR inp, reused by replicas
    _pd = tempfile.mkdtemp(prefix=f"bootprobe_{cfg.name}_")
    try:
        for a in aux:
            s = os.path.join(bdir, a)
            if os.path.exists(s):
                shutil.copyfile(s, os.path.join(_pd, a))
        with open(os.path.join(_pd, "event.dat"), "w") as f:
            f.write(seeded_event_dat)
        for fn, blk in base_blocks.items():
            _write_dt_blocks(os.path.join(_pd, fn), blk)        # un-resampled probe
        import time as _time
        _t_probe = _time.time()
        try:
            # generous probe cap: the probe is the calibrated, un-resampled set (already
            # converged in the main run), so it cannot hit the resample pathology
            _exec_hypodd_once(_pd, timeout=1800)
        except _MaxData0Overflow:
            use_lsqr = True
        except Exception:                                       # noqa: BLE001 — other issues handled per-replica
            pass
        _probe_s = _time.time() - _t_probe
        # SLOW SVD IS AS FATAL AS AN OVERFLOWING ONE, JUST QUIETLY.
        #
        # use_lsqr used to be set only on _MaxData0Overflow. But SVD is dense and
        # scales ~O(n_events^3): on a 56-event / 80k-dt dt.ct branch the probe takes
        # ~280 s, so 1000 replicas on 10 workers is 7.8 HOURS -- while the dt.cc
        # branch, which runs LSQR, does the same 1000 replicas in 7 MINUTES. Same
        # cluster, same machine, 64x apart, purely from the solver.
        #
        # So switch on COST as well as on failure. The threshold is generous (a
        # healthy small-cluster SVD probe is a few seconds) and the switch reuses the
        # SAME adaptive-damping calibration the overflow path uses -- a naive isolv
        # 1->2 flip would leave SVD's tiny DAMP and drop weakly-tied events.
        if not use_lsqr and _probe_s > _SVD_PROBE_SLOW_S:
            print(f"  [bootstrap] SVD probe took {_probe_s:.0f} s (> {_SVD_PROBE_SLOW_S} s): "
                  f"{n} replicas would cost ~{_probe_s*n/max(int(cores or 4),1)/3600:.1f} h. "
                  f"Switching to adaptive-damped LSQR for the replicas.")
            use_lsqr = True
        if use_lsqr:
            try:
                base_inp = (cfg.hypodd_dtcc_variants["default"] if branch == "dtcc" else cfg.hypodd_dtct)
                base_inp = _layers_from_inp_file(base_inp, os.path.join(bdir, "hypoDD.inp"))  # main run's model
                # isolv=2 + adaptive DAMP ONLY. Deliberately do NOT apply run_dtcc's _scale_distance_cutoffs:
                # that lever exists to drop spatially-peripheral events for a stable *point* solution, but the
                # bootstrap must estimate errors for EXACTLY the events the main (SVD) reloc kept — tightening
                # cutoffs would shed an event's longer-range links and zero its n_boot (the solver method must
                # not change which events are relocated). DAMP tuning alone conditions LSQR; full cutoffs keep
                # every event's links, matching SVD.
                inp_lsqr = dataclasses.replace(base_inp, isolv=2)
                _t_cal = _time.time()
                _exec_hypodd(_pd, inp_lsqr, adapt_damping=True)  # tunes DAMP, writes calibrated hypoDD.inp
                _probe_s = max(_probe_s, _time.time() - _t_cal)  # LSQR path: calibration is the speed reference
                with open(os.path.join(_pd, "hypoDD.inp")) as f:
                    calibrated_lsqr_inp = f.read()
            except Exception as e:                              # noqa: BLE001 — fall back to a plain isolv flip
                print(f"  [bootstrap] LSQR damping calibration failed ({e!r}); using plain isolv flip")
        boot_timeout_s = max(120.0, min(3600.0, 5 * _probe_s))
        print(f"  [bootstrap] {branch}: replica timeout {boot_timeout_s:.0f}s "
              f"(machine-speed probe {_probe_s:.0f}s)", flush=True)
    finally:
        shutil.rmtree(_pd, ignore_errors=True)

    def _force_lsqr_inp(inp_path):                              # calibrated inp if we have it, else isolv flip
        if calibrated_lsqr_inp is not None:
            with open(inp_path, "w") as f:
                f.write(calibrated_lsqr_inp)
        else:
            _inp_force_lsqr(inp_path)

    def _xyz(rl):
        df = sumio.read_reloc(rl)
        for c in ("x", "y", "z"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df.dropna(subset=["x", "y", "z"])
        return {int(r.id): (float(r.x), float(r.y), float(r.z)) for r in df.itertuples()}

    def _one(i):
        rng = np.random.default_rng(seed + i)
        d = tempfile.mkdtemp(prefix=f"boot_{cfg.name}_{branch}_")
        try:
            for a in aux:
                s = os.path.join(bdir, a)
                if os.path.exists(s):
                    shutil.copyfile(s, os.path.join(d, a))
            if use_lsqr:                                         # large dt set -> calibrated LSQR (matches main)
                _force_lsqr_inp(os.path.join(d, "hypoDD.inp"))
            with open(os.path.join(d, "event.dat"), "w") as f:
                f.write(seeded_event_dat)
            for fn, blk in base_blocks.items():
                _write_dt_blocks(os.path.join(d, fn), _resample_global(blk, rng))
            try:                                            # a pathological resample can fail / overflow
                return _xyz(_exec_hypodd_once(d, timeout=boot_timeout_s))
            except _MaxData0Overflow:                       # SVD overflow on this replica -> retry LSQR
                try:
                    _force_lsqr_inp(os.path.join(d, "hypoDD.inp"))
                    return _xyz(_exec_hypodd_once(d, timeout=boot_timeout_s))
                except (Exception, subprocess.TimeoutExpired):  # noqa: BLE001
                    return {}
            except (Exception, subprocess.TimeoutExpired):  # noqa: BLE001
                return {}
        finally:
            shutil.rmtree(d, ignore_errors=True)

    cores = cores or getattr(cfg, "num_cores", 4) or 4
    with ThreadPoolExecutor(max_workers=int(cores)) as ex:
        replicas = list(ex.map(_one, range(n)))

    samples = {}                                            # id -> list[(x,y,z)] (translation-aligned)
    for rep in replicas:
        common = [e for e in rep if e in main_xyz]
        if len(common) < 2:
            continue
        # MEDIAN offset (robust): with global resampling ~10% of replicas fling one weakly-linked event
        # by ~km; a mean offset would let that single flier hijack the whole replica's alignment and
        # inflate every event's σ. The median ignores it, so only genuinely unstable events get big bars.
        off = np.median([[rep[e][k] - main_xyz[e][k] for k in range(3)] for e in common], axis=0)
        for e, p in rep.items():
            samples.setdefault(e, []).append([p[0] - off[0], p[1] - off[1], p[2] - off[2]])

    # 95% interval = the 2.5–97.5 **percentile** half-width per axis (robust to the heavy tail of
    # global resampling). The per-replica samples are also kept (bootstrap_samples.npz) so the viz can
    # take percentiles in any rotated frame (along/across/depth) — percentiles, unlike a covariance,
    # do not transform linearly, so they must be recomputed from the samples after projection.
    def _hw(a):                                             # 95% percentile half-width per column
        return (np.percentile(a, 97.5, axis=0) - np.percentile(a, 2.5, axis=0)) / 2.0
    rows, samp_rows = [], []
    for e in sorted(main_xyz):
        s = np.asarray(samples.get(e, []), dtype=float)
        nb = len(s)
        row = dict(id=e, n_boot=nb, x_med=main_xyz[e][0], y_med=main_xyz[e][1], z_med=main_xyz[e][2],
                   ex95=np.nan, ey95=np.nan, ez95=np.nan)
        if nb >= max(2, min_nboot):
            med, hw = np.median(s, axis=0), _hw(s)
            row.update(x_med=med[0], y_med=med[1], z_med=med[2],
                       ex95=hw[0], ey95=hw[1], ez95=hw[2])
            samp_rows.extend([e, p[0], p[1], p[2]] for p in s)
        rows.append(row)
    out = pd.DataFrame(rows)
    if cache:
        with open(out_csv, "w") as f:
            f.write(f"# bootstrap_errors n={n} seed={seed} branch={branch} cluster={cfg.name} "
                    f"resample=global ci=percentile2.5-97.5 align=median init=solution "
                    f"nev={nev} evhash={evhash}\n")
            out.to_csv(f, index=False)
        np.savez(os.path.join(bdir, "bootstrap_samples.npz"),
                 data=np.asarray(samp_rows, dtype=float) if samp_rows else np.empty((0, 4)))
    return out
