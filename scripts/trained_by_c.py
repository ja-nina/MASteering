"""Trained vs source persona vectors per coefficient c and per game: does the trained twin cost less in any game?

    python scripts/trained_by_c.py results/trained_games_9b/agents.csv.gz --suffix kl10t2048 \\
        --ref results/main_v2/agents.csv.gz --out results/trained_games_9b/trained_by_c.json

compare_trained.py gives slopes over c; a cost that comes with both signs of c (both directions lower reward)
cancels in a slope. Here every (game cell, trait, c) gets, for the source vector and its trained twin:
  persona   mean readout of the source trait direction of the steered agents (conditions one / half / all), in SD
            of the unsteered agents of that cell (0 = unsteered)
  reward    condition one: the steered agent's paired reward change (same seat, same seed, unsteered episode), in
            SD of the unsteered rewards of that cell
  welfare   condition all: the group's paired reward change, in SD of the unsteered group sums
each a mean over episodes with its SE. Then:
  pooled    per c, the mean over the game cells both vectors played (each cell weighs the same)
  per game  trained - source reward at each c, with its SE; cells with |z| > 2.58 listed (p < 0.01, before any
            correction: with N tests, about N / 100 of them pass by chance)
  matched   the trained twin's reward against the source's at the SAME persona shift: the source's reward
            interpolated linearly in persona between c = 0 (persona 0, reward 0) and its c of the same sign;
            trained points past the source's largest shift are left out (no extrapolation). Equal c is not
            equal push when the twin's norm differs; matched persona is.
A source trait the sweep played in under --min-cover of the twin's cells (trained_games_9b: main_v2 already has
five traits at layer 16, so the sweep has them only in a few games) is taken from --ref, with --ref's own
unsteered agents for its readouts and pairs (same games, settings and seeds per run_id); the choice is printed.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import compare_trained as CT  # noqa: E402
from scripts import report as R  # noqa: E402

Z99 = 2.58


def mean_se(pairs):
    """pairs: (cluster, value). Mean over clusters (each cluster's mean first) and its SE."""
    by = defaultdict(list)
    for cl, v in pairs:
        if v is not None and math.isfinite(v):
            by[cl].append(v)
    vals = np.array([np.mean(v) for v in by.values()], float)
    if len(vals) == 0:
        return None
    se = float(vals.std(ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else float("nan")
    return {"m": float(vals.mean()), "se": se, "n": int(len(vals))}


def ckey(c):
    return f"{c:+g}"


def cells_of(rows, trait):
    return {r["cell"] for r in rows if r["trait"] == trait and r["steered"] and r["condition"] in CT.VECTOR}


def per_cell_c(rows, trait, ruler):
    """{cell: {c: {persona, reward, welfare}}} for the vector of `trait`, readouts on `ruler`'s direction."""
    out = defaultdict(lambda: defaultdict(dict))
    pts = defaultdict(list)
    for r in rows:
        if r["trait"] == trait and r["steered"] and r["condition"] in CT.VECTOR and ruler in r["z"]:
            pts[(r["cell"], r["coef"])].append((r["cluster"], r["z"][ruler]))
    for (cell, c), p in pts.items():
        out[cell][ckey(c)]["persona"] = mean_se(p)
    base, scale = R.baselines(rows), R.reward_scale(rows)
    pts = defaultdict(list)
    for p in R.paired(rows, base, lambda r: r["trait"] == trait and r["steered"] and r["condition"] == "one"):
        pts[(p["cell"], p["coef"])].append((p["cluster"], p["diff"] / scale.get(p["cell"], 1.0)))
    for (cell, c), p in pts.items():
        out[cell][ckey(c)]["reward"] = mean_se(p)
    pts = defaultdict(list)
    for w in R.welfare([r for r in rows if r["trait"] == trait and r["condition"] == "all"],
                       [r for r in rows if r["condition"] == "none"]):
        pts[(w["cell"], w["coef"])].append((w["cluster"], w["diff"]))
    for (cell, c), p in pts.items():
        out[cell][ckey(c)]["welfare"] = mean_se(p)
    return {f"{cell[0]}/{cell[1]}": dict(v) for cell, v in out.items()}


def get(d, cell, c, k):
    x = d.get(cell, {}).get(c, {}).get(k)
    return x if x and math.isfinite(x["m"]) else None


def pool(xs):
    """Equal-weight mean of cell means, SE from theirs."""
    xs = [x for x in xs if x is not None and math.isfinite(x["se"])]
    if not xs:
        return None
    return {"m": float(np.mean([x["m"] for x in xs])),
            "se": float(math.sqrt(sum(x["se"] ** 2 for x in xs)) / len(xs)), "cells": len(xs)}


def diff(a, b):
    if a is None or b is None or not (math.isfinite(a["se"]) and math.isfinite(b["se"])):
        return None
    d, se = b["m"] - a["m"], math.sqrt(a["se"] ** 2 + b["se"] ** 2)
    return {"m": d, "se": se, "z": d / se if se > 0 else float("nan")}


def matched(src, tr, cell, cs):
    """Trained reward minus source reward interpolated at the trained persona shift, per c of the twin."""
    out = {}
    for sign in (1, -1):
        cc = sorted([c for c in cs if float(c) * sign > 0], key=lambda c: abs(float(c)))
        curve = [(0.0, 0.0, 0.0)]  # (persona along the sign, reward, reward se)
        for c in cc:
            p, rw = get(src, cell, c, "persona"), get(src, cell, c, "reward")
            if p and rw and math.isfinite(rw["se"]):
                curve.append((p["m"] * sign, rw["m"], rw["se"]))
        curve.sort()
        if len(curve) < 2:
            continue
        for c in cc:
            p, rw = get(tr, cell, c, "persona"), get(tr, cell, c, "reward")
            if not (p and rw and math.isfinite(rw["se"])):
                continue
            x = p["m"] * sign
            if x < 0 or x > curve[-1][0]:
                continue
            for (x0, y0, s0), (x1, y1, s1) in zip(curve, curve[1:]):
                if x0 <= x <= x1 and x1 > x0:
                    w = (x - x0) / (x1 - x0)
                    ys, ss = y0 + w * (y1 - y0), (1 - w) * s0 + w * s1
                    d, se = rw["m"] - ys, math.sqrt(rw["se"] ** 2 + ss ** 2)
                    out[c] = {"m": d, "se": se, "z": d / se if se > 0 else float("nan"), "persona": x}
                    break
    return out


def fmt(x, d=2):
    return "–" if x is None else f"{x['m']:+.{d}f} ± {x['se']:.{d}f}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--suffix", required=True)
    ap.add_argument("--traits", nargs="*", default=["evil", "sarcastic", "empathy", "assertive", "sycophantic",
                                                    "opportunistic", "agreeableness"])
    ap.add_argument("--ref", help="another sweep's agents.csv.gz with the source traits (main_v2)")
    ap.add_argument("--min-cover", type=float, default=0.8,
                    help="a source trait played in under this share of its twin's cells is taken from --ref")
    ap.add_argument("--max-c", type=float, default=2.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    src = a.traits
    twins = {t: f"{t}-{a.suffix}" for t in src}
    rows = CT.load_rows(a.csv, src + list(twins.values()), a.max_c)
    CT.zscore(rows)
    groups = sorted({r["group"] for r in rows})
    from_ref = [t for t in src if len(cells_of(rows, t)) < a.min_cover * max(1, len(cells_of(rows, twins[t])))]
    if from_ref and not a.ref:
        ap.error(f"{', '.join(from_ref)}: too few source cells in {a.csv}, pass --ref")
    print(f"{a.csv}: {len(rows)} agent rows, {len(groups)} groups")
    for t in src:
        print(f"  {t}: source in {len(cells_of(rows, t))} cells, twin in {len(cells_of(rows, twins[t]))}"
              + ("  -> source from --ref" if t in from_ref else ""))
    res = {"csv": a.csv, "ref": a.ref, "suffix": a.suffix, "max_c": a.max_c, "groups": groups,
           "source_from_ref": from_ref, "traits": {}}
    for t in src:
        res["traits"][t] = {"trained": per_cell_c(rows, twins[t], t)}
        if t not in from_ref:
            res["traits"][t]["source"] = per_cell_c(rows, t, t)
    if from_ref:
        ref = [r for r in CT.load_rows(a.ref, from_ref, a.max_c) if r["group"] in groups]
        CT.zscore(ref)
        for t in from_ref:
            res["traits"][t]["source"] = per_cell_c(ref, t, t)
        del ref
    del rows

    lines, flagged, ntests = [], [], 0
    summary = {"pooled": {}, "per_game": {}, "matched": {}, "flagged": flagged}
    for t in src:
        s, tr = res["traits"][t]["source"], res["traits"][t]["trained"]
        cells = sorted(set(s) & set(tr))
        cs = sorted({c for cell in cells for c in tr[cell]} & {c for cell in cells for c in s[cell]}, key=float)
        summary["pooled"][t] = {c: {k: {"source": pool([get(s, cell, c, k) for cell in cells]),
                                        "trained": pool([get(tr, cell, c, k) for cell in cells])}
                                    for k in ("persona", "reward", "welfare")} for c in cs}
        summary["per_game"][t], summary["matched"][t] = {}, {}
        for cell in cells:
            summary["per_game"][t][cell] = {c: diff(get(s, cell, c, "reward"), get(tr, cell, c, "reward")) for c in cs}
            summary["matched"][t][cell] = matched(s, tr, cell, cs)
            for c, d in summary["per_game"][t][cell].items():
                if d and math.isfinite(d["z"]):
                    ntests += 1
                    if abs(d["z"]) > Z99:
                        flagged.append({"trait": t, "cell": cell, "c": c, **d, "kind": "equal c"})
            for c, d in summary["matched"][t][cell].items():
                if math.isfinite(d["z"]) and abs(d["z"]) > Z99:
                    flagged.append({"trait": t, "cell": cell, "c": c, **d, "kind": "matched persona"})
    summary["tests_equal_c"] = ntests
    res["summary"] = summary
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")

    print("\npooled over the cells both played: persona (SD) | reward one steered (SD) | welfare all steered (SD), "
          "source -> trained")
    for t in src:
        for c, v in summary["pooled"][t].items():
            print(f"  {t:14} c={c:>4}  " + "  |  ".join(f"{fmt(v[k]['source'])} -> {fmt(v[k]['trained'])}"
                                                    for k in ("persona", "reward", "welfare")))
    print("\nmatched persona, pooled over cells and traits: trained - source reward (SD) at the same persona shift")
    by_c = defaultdict(list)
    for t in src:
        for cell, m in summary["matched"][t].items():
            for c, d in m.items():
                by_c[c].append(d)
    for c in sorted(by_c, key=float):
        p = pool(by_c[c])
        print(f"  c={c:>4}  {fmt(p)}  ({p['cells']} trait x cell points)" if p else f"  c={c:>4}  –")
    print("\nper game, every trait and c pooled: trained - source reward at equal c | at matched persona (SD)")
    games = sorted({cell for t in src for cell in summary["per_game"][t]})
    for g in games:
        eq = pool([d for t in src for d in summary["per_game"][t].get(g, {}).values() if d])
        mt = pool([d for t in src for d in summary["matched"][t].get(g, {}).values()])
        print(f"  {g:32} {fmt(eq):>15} | {fmt(mt):>15}")
    print(f"\n|z| > {Z99} (p < 0.01 uncorrected; {ntests} equal-c tests, ~{ntests / 100:.0f} expected by chance):")
    for f in sorted(flagged, key=lambda f: -abs(f["z"])):
        print(f"  {f['kind']:16} {f['cell']:32} {f['trait']:14} c={f['c']:>4}  {f['m']:+.2f} ± {f['se']:.2f}  "
              f"z={f['z']:+.1f}")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
