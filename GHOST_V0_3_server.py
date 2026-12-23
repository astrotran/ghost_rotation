#!/usr/bin/env python3
"""Headless GHOST v0.3.1. Keep GHOST_V0_3.py beside this entry point."""
import argparse
import csv
import json
import os
import re
import sqlite3
import sys
from dataclasses import asdict
from pathlib import Path
from multiprocessing import get_context

os.environ["MPLBACKEND"] = "Agg"
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np
import pandas as pd
import GHOST_V0_3 as g

EXTENSIONS = {".csv", ".txt", ".tsv", ".dat", ".fits", ".fit", ".fts", ".fz"}


def discover(args, out):
    """Return one entry per resolved path. Never guess that a folder is one star."""
    seen = set()
    if args.manifest:
        with args.manifest.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not {"path", "member_id", "sector"} <= set(reader.fieldnames or []):
                raise ValueError("Manifest needs path,member_id,sector; optional lc_source")
            for row in reader:
                path = (args.manifest.parent / row["path"].strip()).resolve()
                if path in seen:
                    raise ValueError(f"Duplicate manifest path: {path}")
                seen.add(path)
                yield path, g.LCMetadata(row["member_id"].strip(), row["sector"].strip(),
                                         row.get("lc_source") or "unknown")
    else:
        for root in args.input:
            if not root.is_dir():
                raise ValueError(f"Not a directory: {root}")
            for candidate in sorted(root.rglob(args.pattern)):
                if candidate.suffix.lower() not in EXTENSIONS or not candidate.is_file():
                    continue
                path = candidate.resolve()
                if path in seen or out in path.parents:
                    continue
                seen.add(path)
                yield path, g.infer_lc_metadata(str(path))


def measure(job):
    path, settings, segment, methods = job
    try:
        _, analysis = g.calculate_period_analysis(g.load_lightcurve(path), settings, segment, methods)
        # Don't transfer or checkpoint the flux arrays and periodograms.
        return {"values": [[m.segment, m.method, float(m.period) if np.isfinite(m.period) else None,
                            m.note] for m in analysis.measurements.values()],
                "acf": g.strict_json(analysis.acf_combined), "bgls": g.strict_json(analysis.bgls_combined),
                "period": g.strict_json(analysis.final_averaged_prot),
                "na": analysis.acf_n_used, "nb": analysis.bgls_n_used}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def unpack(data, agg):
    measurements = {(s, m): g.PeriodMeasurement(s, m, p if p is not None else np.nan, note=note)
                    for s, m, p, note in data["values"]}
    return g.PeriodAnalysis(measurements, data["acf"] or np.nan, data["bgls"] or np.nan,
                            data["period"] or np.nan, data["na"], data["nb"],
                            list(dict.fromkeys(s for s, m in measurements)),
                            list(dict.fromkeys(m for s, m in measurements)), aggregation=agg)


def run(args, settings, entries, out, db):
    db.execute("CREATE TABLE IF NOT EXISTS results (key TEXT PRIMARY KEY, data TEXT)")
    config = dict(version=g.TOOL_VERSION, settings=asdict(settings), segment=args.segment,
                  methods=args.methods)
    records, pending = [], []
    reused = 0
    for path, meta in entries:
        record = dict(path=str(path), metadata=meta)
        records.append(record)
        try:
            stat = path.stat()
            if not path.is_file():
                raise ValueError("Expected a regular file")
            key = json.dumps([str(path), stat.st_size, stat.st_mtime_ns, config], sort_keys=True)
            cached = db.execute("SELECT data FROM results WHERE key=?", (key,)).fetchone()
            if cached:
                record["analysis"] = unpack(json.loads(cached[0]), settings.aggregation)
                reused += 1
            else:
                pending.append((record, key))
        except (OSError, ValueError) as exc:
            record["error"] = str(exc)
    print(f"{len(records)} files; {reused} reused; {len(pending)} queued", flush=True)
    jobs = ((rec["path"], settings, args.segment, args.methods) for rec, key in pending)
    pool = get_context("spawn").Pool(min(args.workers,len(pending))) if args.workers > 1 and pending else None
    try:
        results = pool.imap(measure, jobs) if pool else map(measure, jobs)
        for i, ((record, key), data) in enumerate(zip(pending, results), 1):
            if "error" in data:
                record["error"] = data["error"]
            else:
                record["analysis"] = unpack(data, settings.aggregation)
                if data["period"] is not None:
                    db.execute("INSERT OR REPLACE INTO results VALUES (?,?)",
                               (key, json.dumps(data, allow_nan=False)))
            if i % 25 == 0 or i == len(pending):
                db.commit()
                print(f"Processed {i}/{len(pending)}", flush=True)
    finally:
        if pool:
            pool.terminate()
            pool.join()
        db.commit()

    detail, curves, stars = g.build_batch_tables(records, "final_averaged_prot", settings.aggregation)
    curves["grouping_ok"] = (curves.sector.map(g.sector_id).ne("") &
                             ~curves.member_key.isin(["", "unknown", "nan", "none", "na", "null"]))
    issues = curves.loc[curves.status.ne("ok") | ~curves.grouping_ok]
    if detail.empty:
        detail = pd.DataFrame(columns=["member_key","member_id","sector","lc_path","prot","method","note"])
    for name, frame in [("measurements",detail), ("lightcurves",curves), ("stars",stars), ("issues",issues)]:
        temp = out / (name + ".csv.tmp")
        frame.to_csv(temp, index=False)
        temp.replace(out / (name + ".csv"))
    if args.plots:
        folder = out / "distributions"
        folder.mkdir(exist_ok=True)
        groups = {k:v for k,v in detail.groupby("member_key")}
        for i, star in stars.iterrows():
            if star.n_sectors_used:
                fig = g.Figure(figsize=(10,6))
                g.draw_distribution(fig, groups[star.member_key], star)
                fig.savefig(folder / f"{i:06d}_{g.safe_filename(str(star.member_id))}.png", dpi=140)
                fig.clear()
    print(f"{len(stars)} star rows; {len(issues)} files need attention. Results: {out}",flush=True)
    return 1 if len(issues) else 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["single"]:
        parser = g.build_arg_parser()
        args = parser.parse_args(argv[1:])
        if not args.file:
            parser.error("single requires --file")
        return g.run_cli(args)
    p = argparse.ArgumentParser(description="GHOST headless rotation batch. For one LC, use single --help.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", type=Path, nargs="+", help="One or more LC directories, searched recursively")
    src.add_argument("--manifest", type=Path, help="CSV with path,member_id,sector[,lc_source]")
    p.add_argument("--pattern", default="*", help="Filename glob for directory mode")
    p.add_argument("--output", type=Path, required=True, help="Dedicated output directory")
    p.add_argument("--methods","--period-method",default="all",help="all, both (ACF+BGLS), or comma-separated ACF,BGLS,LS,GLS,FFT")
    p.add_argument("--segment",choices=("all",*g.SEGMENT_ORDER),default="all")
    p.add_argument("--aggregation",choices=("median","mean"),default="median")
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--limit",type=int,help="Only the first N files (smoke test)")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--plots",action="store_true",help="Save a distribution PNG per usable star")
    p.add_argument("--dry-run",action="store_true",help="Write inventory.csv without reading flux")
    for key in ("pmin","pmax","clip_upper","clip_lower","bgls_bin_minutes","bgls_max_steps","rotation_smooth_hours"):
        default = getattr(g.FitSettings(),key)
        p.add_argument("--"+key.replace("_","-"),type=int if key=="bgls_max_steps" else float,default=default)
    args = p.parse_args(argv)
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        p.error("Workers and limit must be positive")
    if args.methods.lower() not in ("all","both") and any(
            x.strip().upper() not in g.METHOD_ORDER for x in re.split("[,+]",args.methods)):
        p.error("Invalid --methods; see --help")
    settings = g.FitSettings(**{k:v for k,v in vars(args).items() if k in g.FitSettings.__dataclass_fields__})
    out = args.output.resolve()
    try:
        settings.validate()
        entries = list(discover(args,out))[:args.limit]
    except (OSError, ValueError, AttributeError) as exc:
        p.error(str(exc))
    if not entries:
        p.error("No matching inputs outside the output directory")
    if any(out in path.parents for path, _ in entries):
        p.error("Keep inputs outside the output directory")
    out.mkdir(parents=True,exist_ok=True)
    if not args.resume and any(x.name != "inventory.csv" for x in out.iterdir()):
        p.error("Use an empty output directory or --resume with a previous GHOST run")
    if args.resume and not (out/"checkpoint.sqlite").is_file():
        p.error("No checkpoint.sqlite; use a new output directory")
    if args.manifest and args.manifest.resolve().is_relative_to(out):
        p.error("Keep the manifest outside the output directory")
    with (out/"inventory.csv").open("w",newline="",encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path","member_id","sector","lc_source"])
        for path, meta in entries:
            writer.writerow([path,meta.member_id,meta.sector,meta.lc_source])
    if args.dry_run:
        print(f"{len(entries)} files; inspect {out/'inventory.csv'} before running")
        return 0
    (out/"settings.json").write_text(json.dumps(dict(version=g.TOOL_VERSION,options=vars(args),
        settings=asdict(settings)),default=str,indent=2), encoding="utf-8")
    db = sqlite3.connect(out/"checkpoint.sqlite")
    try:
        return run(args, settings, entries, out, db)
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
