"""
HYPOINVERSE absolute location (ports `1.HypoInv/{01.Make_PHS_File,02.Make_STA_file}`
+ the per-cluster `<Region>.sh` run wrapper + the YijianZhou `mk_sta` conversion).

  write_sta(cfg)            -> STA/<Region>.sta (CSV) + STA/<Region>_hyp.sta (HYPOINVERSE)
  write_phs(cfg)            -> PHS/<Region>.phs (COP3, picks from SAC a/t0, cuspid 200000+i)
  run_hypoinverse(cfg, ...) -> per velocity model: <vm>/<Region>.{sum,arc,prt} via hyp1.40

Velocity-model `.crh` files are symlinked from the baseline (`VelModel.source_dir`)
for byte-identical input, or regenerated from the model's layer rows if no source.
hyp1.40 is run with cwd = the run's 1.HypoInv dir so its relative paths resolve.
"""
from __future__ import annotations

import os
import subprocess
from glob import glob

from obspy import read
from obspy.geodetics.base import gps2dist_azimuth

from pipeline import config
from pipeline.core import waveforms


# ---------------------------------------------------------- small formatters
def _deg_min_hundredths(angle):
    """NB01 degreetominute: integer degrees + minutes*100 (truncated), of |angle| (the sign goes
    in the hemisphere letter)."""
    a = abs(angle)
    return int(a), int(100 * 60 * (a - int(a)))


def _hemi(angle, pos, neg):
    """Hemisphere letter for HYPOINVERSE fixed-column formats: N/S for latitude, E/W for longitude."""
    return pos if angle >= 0 else neg


def _weight(bins, epi_km, phase):
    idx = 1 if phase == "P" else 2
    for row in bins:
        if epi_km < row[0]:
            return row[idx]
    return bins[-1][idx]


def _weight_prob(prob, bins):
    """Map a PhaseNet+ pick probability in [0, 1] to a HypoInverse weight code (0=full,
    ..., 4=drop). `bins` is descending-by-threshold: ((0.90, 0), (0.70, 1), ..., (0.00, 4)).
    Falls back to the last bin (code 4) for None/NaN."""
    if prob is None:
        return bins[-1][1]
    for threshold, code in bins:
        if prob >= threshold:
            return code
    return bins[-1][1]


def _load_picks_csv(cfg, event_id):
    """Return {(network, station, phase): probability} for one event, plus (station, phase) keys
    for codes that only one network uses in the event; {} if the CSV is absent or unreadable.
    Picks CSVs are written by `pipeline/core/picking.py:pick_event*` alongside the SAC headers
    (columns: Event_ID, Network, Station, Phase, Time, Probability, Polarity, Amplitude)."""
    csv_path = config.picks_csv(cfg, event_id)
    if not os.path.exists(csv_path):
        return {}
    try:
        import pandas as pd
        df = pd.read_csv(csv_path)
        out, nets = {}, {}
        for r in df.itertuples(index=False):
            try:
                p = float(r.Probability)
            except (TypeError, ValueError):
                continue
            if p == p:                                            # filter NaN
                out[(str(r.Network), str(r.Station), str(r.Phase))] = p
                nets.setdefault((str(r.Station), str(r.Phase)), set()).add(str(r.Network))
                out[(str(r.Station), str(r.Phase))] = p
        for k, ns in nets.items():                                # an ambiguous code has no code-only key
            if len(ns) > 1:
                del out[k]
        return out
    except Exception:                                              # noqa: BLE001
        return {}


def _pick_prob(lookup, net, sta, phase):
    """Probability of a pick by (network, station, phase), else by an unambiguous station code."""
    p = lookup.get((net, sta, phase))
    return p if p is not None else lookup.get((sta, phase))


# --------------------------------------------------------------------- STA
def _hyp_sta_line(sta, net, la, lo):
    """One station line of <Region>_hyp.sta (HYPOINVERSE station format 2): site code in columns 1-5, network in
    7-8, latitude from 16, longitude from 27. The network is padded to its two columns: a one-letter code (the
    Swiss school network "S") written as it is moved every later column one place to the left, HYPOINVERSE stopped
    with "ERROR READING STATION FILE" and no event was located."""
    la_a, lo_a = abs(la), abs(lo)
    lat = "{:2} {:7.4f}{}".format(int(la_a), 60 * (la_a - int(la_a)), _hemi(la, "N", "S"))
    lon = "{:3} {:7.4f}{}".format(int(lo_a), 60 * (lo_a - int(lo_a)), _hemi(lo, "E", "W"))
    return "{:<5} {:<2}  HHZ  {}{}{:4}\n".format(sta, net, lat, lon, 0)


def write_sta(cfg):
    """Write STA/<Region>.sta (CSV) and STA/<Region>_hyp.sta (HYPOINVERSE fmt 2)."""
    coords = {}  # (sta, file network) -> (net, stla, stlo); a code in two networks = two stations
    for f in glob(os.path.join(config.waveforms_dir(cfg), "20*", "*.sac")):
        p = os.path.basename(f).split(".")
        k = (p[2], p[1])
        if k in coords:
            continue
        tr = read(f)[0]
        coords[k] = (tr.stats.network or "KS", tr.stats.sac.stla, tr.stats.sac.stlo)

    sta_dir = config.assert_writable(config.sta_dir(cfg))
    os.makedirs(sta_dir, exist_ok=True)

    with open(config.sta_file(cfg), "w") as fh:
        for k in sorted(coords):
            sta = k[0]
            net, la, lo = coords[k]
            fh.write(f"{net}.{sta},{la},{lo},0.0,100.0\n")

    with open(config.sta_hyp_file(cfg), "w") as fh:
        for k in sorted(coords):
            sta = k[0]
            net, la, lo = coords[k]
            fh.write(_hyp_sta_line(sta, net, la, lo))
    return config.sta_hyp_file(cfg)


# --------------------------------------------------------------------- PHS
def write_phs(cfg):
    """Write PHS/<Region>.phs (COP3) from the picks stored in the SAC a/t0 headers.

    Weight-code column 18 of each phase line is set per `cfg.phs_weight_scheme`:
      - "distance" (default for source clusters): epicentral-distance bins
        (`cfg.phs_dist_weight_bins`) -- byte-identical to v0.5.x behavior.
      - "probability" (default for PocketQuake-scaffolded clusters): PhaseNet+ pick
        probability bins (`cfg.phs_prob_weight_bins`). Falls back to distance for any
        pick whose probability is missing in the picks CSV (e.g. when the picker
        didn't write one). The scheme decision is logged once per call.
    """
    catalog = {e["event_id"]: e for e in waveforms.load_catalog(cfg)}
    dist_bins = cfg.phs_dist_weight_bins
    scheme = getattr(cfg, "phs_weight_scheme", "distance")
    prob_bins = getattr(cfg, "phs_prob_weight_bins", ())
    os.makedirs(config.assert_writable(config.phs_dir(cfg)), exist_ok=True)
    event_dirs = sorted(glob(os.path.join(config.waveforms_dir(cfg), "20*")))
    # cuspid per event dir via the canonical map (manifest-aware). A dir with no cuspid (stale
    # leftover not in the manifest) contributes NO event — under the legacy enumerate scheme such a
    # dir silently shifted every subsequent id instead (the 2011 off-by-one).
    from pipeline.core import evmap
    cusp_of = evmap.cuspid_of_dir(cfg)

    n_prob_p = n_prob_s = n_dist_fallback_p = n_dist_fallback_s = 0
    with open(config.phs_file(cfg), "w") as f:
        for ed in event_dirs:
            eid = os.path.basename(ed)
            ev = catalog.get(eid)
            cuspid = cusp_of.get(eid)
            if ev is None or cuspid is None:
                continue
            picks_lookup = _load_picks_csv(cfg, eid) if scheme == "probability" else {}
            la_d, la_m = _deg_min_hundredths(ev["lat"])
            lo_d, lo_m = _deg_min_hundredths(ev["lon"])
            f.write(f"{eid}00{la_d:2d}{_hemi(ev['lat'], 'N', 'S')}{str(la_m).zfill(4)}"
                    f"{lo_d:3d}{_hemi(ev['lon'], 'E', 'W')}{str(lo_m).zfill(4)}\n")

            seen_p, seen_s = set(), set()
            for sac in sorted(glob(ed + "/*.sac"))[::-1]:
                tr = read(sac)[0]
                s = tr.stats.sac
                fnet, sta = os.path.basename(sac).split(".")[1:3]
                sid = (fnet, sta)                          # a code in two networks = two stations
                net = (tr.stats.network or "KS")
                chan3 = tr.stats.channel[:3]
                comp = tr.stats.channel[-1]
                if comp == "Z" and sid not in seen_p and s.get("a", -12345.0) != -12345.0:
                    epi = gps2dist_azimuth(s.evla, s.evlo, s.stla, s.stlo)[0] / 1000.0
                    if scheme == "probability":
                        prob = _pick_prob(picks_lookup, fnet, sta, "P")
                        if prob is not None:
                            pw = _weight_prob(prob, prob_bins); n_prob_p += 1
                        else:
                            pw = _weight(dist_bins, epi, "P"); n_dist_fallback_p += 1
                    else:
                        pw = _weight(dist_bins, epi, "P")
                    ot = tr.stats.starttime - s.b + s.a
                    f.write(f"{sta.ljust(5)}{net.ljust(4)}{chan3.ljust(4)}{'IP'.ljust(3)}{pw}"
                            f"{ot.year}{str(ot.month).zfill(2)}{str(ot.day).zfill(2)}"
                            f"{str(ot.hour).zfill(2)}{str(ot.minute).zfill(2).ljust(3)}"
                            f"{str(ot.second).zfill(2)}{str(ot.microsecond).zfill(6)[:2]}\n")
                    seen_p.add(sid)
                if comp in ("N", "E") and sid not in seen_s and s.get("t0", -12345.0) != -12345.0:
                    epi = gps2dist_azimuth(s.evla, s.evlo, s.stla, s.stlo)[0] / 1000.0
                    if scheme == "probability":
                        prob = _pick_prob(picks_lookup, fnet, sta, "S")
                        if prob is not None:
                            sw = _weight_prob(prob, prob_bins); n_prob_s += 1
                        else:
                            sw = _weight(dist_bins, epi, "S"); n_dist_fallback_s += 1
                    else:
                        sw = _weight(dist_bins, epi, "S")
                    ot = tr.stats.starttime - s.b + s.t0
                    f.write(f"{sta.ljust(5)}{net.ljust(4)}{chan3.ljust(4)}    "
                            f"{ot.year}{str(ot.month).zfill(2)}{str(ot.day).zfill(2)}"
                            f"{str(ot.hour).zfill(2)}{str(ot.minute).zfill(2).ljust(15)}"
                            f"{str(ot.second).zfill(2)}{str(ot.microsecond).zfill(6)[:2]}"
                            f"{'ES'.ljust(3)}{sw}\n")
                    seen_s.add(sid)
            # Cuspid from the canonical evmap: legacy = offset + sorted-dir index (byte-identical
            # to the old scheme, incl. >999-event clusters); manifest = offset + caller event_idx.
            f.write(" " * 66 + str(cuspid) + "\n")
    if scheme == "probability":
        print(f"[write_phs] {cfg.name}: probability-weighted "
              f"P {n_prob_p} prob + {n_dist_fallback_p} dist-fallback, "
              f"S {n_prob_s} prob + {n_dist_fallback_s} dist-fallback")
    return config.phs_file(cfg)


# --------------------------------------------------------- velocity models
def _write_crh(path, header, rows):
    with open(path, "w") as fh:
        fh.write(header + "\n")
        for vel, dep in rows:
            fh.write(f" {vel:.2f} {dep:.2f}\n")


def _provision_crh(cfg, vmodel):
    """Materialise <model>_{p,s}.crh under the run's velmodel dir.

    If `vmodel.source_dir` is set AND the source file exists, symlink it (byte-identical
    inputs vs the baseline source-cluster runs). Otherwise fall back to writing the CRH
    from the in-config `p_rows` / `s_rows` -- this is what auto-scaffolded PocketQuake
    clusters need, since the source-root they generate doesn't carry a hand-curated
    `1.HypoInv/<model>/` tree. Previously the `if vmodel.source_dir:` check was a string
    truthiness test, so an absent source produced a *broken symlink*; hyp1.40 then printed
    `*** ERROR - CRUST FILE DOES NOT EXIST` and silently fell through with no velocity
    model, which mis-located shallow tight clusters like chungju.
    """
    d = config.assert_writable(config.velmodel_dir(cfg, vmodel.name))
    os.makedirs(d, exist_ok=True)
    for suf, rows, lbl in (("_p.crh", vmodel.p_rows, "P"), ("_s.crh", vmodel.s_rows, "S")):
        dst = os.path.join(d, vmodel.name + suf)
        src = (os.path.join(vmodel.source_dir, vmodel.name + suf)
               if vmodel.source_dir else None)
        if os.path.lexists(dst):
            os.remove(dst)
        if src and os.path.isfile(src):
            os.symlink(src, dst)
        else:
            _write_crh(dst, f"{vmodel.name} {lbl} wave velocity", rows)
    for src in vmodel.hyp_files:                      # files read by the model's own hyp_lines
        dst = os.path.join(d, os.path.basename(src))
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(os.path.abspath(src), dst)


# --------------------------------------------------------- hyp1.40 control
HYP_TEMPLATE = """
REP T T
CON {CON}
MIN {MIN}
ZTR {ZTR0} {ZTR1}
DIS {DIS}
RMS {RMS}
ERF T
TOP F
LST {LST}
KPR {KPR}
H71 {H71}
LET {LET}
STA 'STA/{region}_hyp.sta'
{MODEL_LINES}
PHS 'PHS/{region}.phs'
FIL
PRT '{model}/{region}.prt'
SUM '{model}/{region}.sum'
ARC '{model}/{region}.arc'
LOC
STO
"""


def _model_lines(vmodel):
    """The HYPOINVERSE model commands: the default CRH P/S pair, or the model's own `hyp_lines`."""
    if vmodel.hyp_lines:
        return "\n".join(line.replace("{dir}", vmodel.name) for line in vmodel.hyp_lines)
    m = vmodel.name
    return f"CRH 1 '{m}/{m}_p.crh'\nCRH 2 '{m}/{m}_s.crh'\nSAL 1 2"


def run_hypoinverse_model(cfg, vmodel):
    """Locate all events with one velocity model; return the .sum path."""
    _provision_crh(cfg, vmodel)
    hc = cfg.hyp_control
    cmds = HYP_TEMPLATE.format(
        CON=hc.CON, MIN=hc.MIN, ZTR0=hc.ZTR[0], ZTR1=hc.ZTR[1],
        DIS=" ".join(map(str, hc.DIS)), RMS=" ".join(map(str, hc.RMS)),
        LST=" ".join(map(str, hc.LST)), KPR=hc.KPR, H71=" ".join(map(str, hc.H71)),
        LET=" ".join(map(str, getattr(hc, "LET", (5, 2, 0, 0, 0)))),
        region=cfg.region, model=vmodel.name, MODEL_LINES=_model_lines(vmodel),
    )
    hyp = config.hyp_dir(cfg)
    subprocess.run(["hyp1.40"], input=cmds.encode(), cwd=hyp, check=True,
                   stdout=subprocess.DEVNULL)
    # hyp1.40 leaves fort.* scratch files behind
    for f in glob(os.path.join(hyp, "fort.*")):
        os.remove(f)
    return config.sum_file(cfg, vmodel.name)


def run_hypoinverse(cfg, velmodels=None, write_inputs=True) -> dict:
    """Write STA + PHS (once) and locate over the requested velocity models.

    Dispatches on cfg.loc_backend: "hypoinverse" (Fortran hyp1.40, default) or
    "hyposvi" (Python). The hyposvi adapter is not wired yet — fail loudly rather
    than silently producing Fortran results, so --loc-backend hyposvi never lies."""
    backend = getattr(cfg, "loc_backend", "hypoinverse")
    if backend == "hyposvi":
        from pipeline.core import hyposvi_backend
        return hyposvi_backend.run_hyposvi(cfg, velmodels=velmodels)
    if backend != "hypoinverse":
        raise ValueError(f"unknown loc_backend {backend!r} (expected 'hypoinverse' | 'hyposvi')")
    if write_inputs:
        write_sta(cfg)
        write_phs(cfg)
    models = cfg.velocity_models
    if velmodels is not None:
        wanted = set(velmodels)
        models = [m for m in models if m.name in wanted]
    return {m.name: run_hypoinverse_model(cfg, m) for m in models}
