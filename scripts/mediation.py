"""Does the move carry the payoff? For each game move of scripts/behaviour.py, over the one-steered scenarios
(trait x vector x c x game cell, |c| <= max c): the scenario's mean change in the move (SD of unsteered) against its
mean change in the steered agent's own reward (SD), each paired with the unsteered agent in the same seat and seed.

    python scripts/mediation.py results/trained_games_9b/agents.csv.gz --suffix kl10t2048 --max-c 2 \\
        --ref results/main_v2/agents.csv.gz --out results/trained_games_9b/mediation.json

Per game move: slope (reward SD per move SD) and R^2 of the scenario means (weighted by episodes), with 95 % CIs from
a bootstrap that resamples episodes within each scenario (--boot); the same fit for source and trained scenarios
separately and the bootstrap CI of their slope difference (same mapping from move to payoff?). Also, per move, the
share of scenarios whose reward change has the sign the move predicts. Benjamini-Hochberg q over the moves' slopes.
Avalon by role (Spy / Resistance of the steered agent): approve rate, fail share (spies), and own reward change, per
vector and sign of c, pooled over traits, with bootstrap CIs.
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
from scripts import behaviour as B  # noqa: E402

RNG = np.random.default_rng(0)


def scenarios(rows, trait, kind, max_c):
    """{(kind, trait, cell, c): {move: [(dmove_sd, dreward_sd)]}}, one steered agent."""
    base = {(r["group"], r["obs"], r["episode"], r["agent"]): r for r in rows if r["condition"] == "none"}
    sd = defaultdict(list)
    for r in rows:
        if r["condition"] == "none":
            for k, v in r["m"].items():
                if v is not None:
                    sd[(r["cell"], k)].append(v)
    sd = {k: (float(np.std(v)) or 1.0) for k, v in sd.items() if len(v) > 2}
    rsc = B.R.reward_scale(rows)
    out = defaultdict(lambda: defaultdict(list))
    roles = defaultdict(list)
    for s in rows:
        if s["trait"] != trait or s["condition"] != "one" or not s["steered"] or abs(s["coef"]) > max_c + 1e-9:
            continue
        b = base.get((s["group"], s["obs"], s["episode"], s["agent"]))
        if not b or s["reward"] is None or b["reward"] is None:
            continue
        dr = (s["reward"] - b["reward"]) / rsc.get(s["cell"], 1.0)
        for k, v in s["m"].items():
            bv = b["m"].get(k)
            if v is not None and bv is not None:
                out[(kind, trait, s["cell"], s["coef"])][k].append(((v - bv) / sd.get((s["cell"], k), 1.0), dr))
        if s["group"] == "avalon_6p" and s.get("role"):
            roles[(kind, s["role"], 1 if s["coef"] > 0 else -1)].append(
                (s["m"].get("approve_rate"), b["m"].get("approve_rate"), s["m"].get("fail_share"),
                 b["m"].get("fail_share"), dr))
    return out, roles


def wfit(pts):
    """Weighted least squares of y on x over scenario means [(x, y, w)]: slope, R^2."""
    x, y, w = (np.array(v, float) for v in zip(*pts))
    if len(x) < 3 or np.var(x) == 0:
        return None, None
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    sxx = np.sum(w * (x - mx) ** 2)
    b = np.sum(w * (x - mx) * (y - my)) / sxx
    res = y - my - b * (x - mx)
    syy = np.sum(w * (y - my) ** 2)
    return float(b), float(1 - np.sum(w * res ** 2) / syy) if syy > 0 else None


def fit_with_ci(groups, boot):
    """groups: list of episode lists [(dm, dr)]; scenario means, slope / R^2 and a bootstrap CI."""
    groups = [g for g in groups if len(g) >= 5]
    if len(groups) < 4:
        return None
    pts = [(np.mean([e[0] for e in g]), np.mean([e[1] for e in g]), len(g)) for g in groups]
    b, r2 = wfit(pts)
    if b is None:
        return None
    bs, r2s = [], []
    for _ in range(boot):
        bp = []
        for g in groups:
            idx = RNG.integers(0, len(g), len(g))
            bp.append((np.mean([g[i][0] for i in idx]), np.mean([g[i][1] for i in idx]), len(g)))
        bb, rr = wfit(bp)
        if bb is not None:
            bs.append(bb)
            r2s.append(rr if rr is not None else np.nan)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = 2 * min(np.mean(np.array(bs) <= 0), np.mean(np.array(bs) >= 0))
    agree = float(np.mean([np.sign(x) == np.sign(y) for x, y, _ in pts if abs(x) > 0.1])) if pts else None
    return {"slope": b, "slope_ci": [float(lo), float(hi)], "r2": r2,
            "r2_ci": [float(np.nanpercentile(r2s, 2.5)), float(np.nanpercentile(r2s, 97.5))],
            "p_boot": float(max(p, 1 / boot)), "n_scenarios": len(pts), "sign_agree": agree, "boot": bs}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--suffix", required=True)
    ap.add_argument("--ref")
    ap.add_argument("--max-c", type=float, default=2.0)
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rows = B.load(a.csv, a.max_c)
    groups = {r["group"] for r in rows}
    sc, roles = defaultdict(lambda: defaultdict(list)), defaultdict(list)
    for t in B.TRAITS:
        for kind, name in (("trained", f"{t}-{a.suffix}"), ("source", t)):
            if kind == "source" and a.ref and t in B.FIVE:
                continue
            s, ro = scenarios(rows, name, kind, a.max_c)
            for k, v in s.items():
                sc[(k[0], t, k[2], k[3])] = v
            for k, v in ro.items():
                roles[k] += v
    if a.ref:
        ref = B.load(a.ref, a.max_c, groups, keep=lambda tr: tr in B.FIVE)
        for t in B.FIVE:
            s, ro = scenarios(ref, t, "source", a.max_c)
            for k, v in s.items():
                sc[("source", t, k[2], k[3])] = v
            for k, v in ro.items():
                roles[k] += v
        del ref
    del rows
    moves = sorted({(k[2], m) for k, v in sc.items() for m in v})
    res = {"csv": a.csv, "ref": a.ref, "moves": {}, "avalon_roles": {}}
    ps = []
    for cell, m in moves:
        key = f"{cell[0]}/{cell[1]}|{m}"
        allg = [v[m] for k, v in sc.items() if k[2] == cell and m in v]
        sg = [v[m] for k, v in sc.items() if k[2] == cell and m in v and k[0] == "source"]
        tg = [v[m] for k, v in sc.items() if k[2] == cell and m in v and k[0] == "trained"]
        f_all, f_s, f_t = fit_with_ci(allg, a.boot), fit_with_ci(sg, a.boot), fit_with_ci(tg, a.boot)
        e = {"all": f_all, "source": f_s, "trained": f_t}
        if f_s and f_t:
            d = np.array(f_t["boot"][: len(f_s["boot"])]) - np.array(f_s["boot"][: len(f_t["boot"])])
            e["trained_minus_source"] = {"diff": f_t["slope"] - f_s["slope"],
                                         "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
        for f in (f_all, f_s, f_t):
            if f:
                f.pop("boot")
        if f_all:
            ps.append((key, f_all["p_boot"]))
        res["moves"][key] = e
    if ps:
        q = B.R.bh([p for _, p in ps]) if hasattr(B.R, "bh") else [p for _, p in ps]
        for (key, _), qq in zip(ps, q):
            res["moves"][key]["all"]["q"] = float(qq)
    for (kind, role, sgn), v in sorted(roles.items()):
        def mean_ci(vals):
            vals = [x for x in vals if x is not None]
            if len(vals) < 5:
                return None
            bs = [np.mean(RNG.choice(vals, len(vals))) for _ in range(a.boot)]
            return [float(np.mean(vals)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(vals)]
        res["avalon_roles"][f"{kind}|{role}|{sgn:+d}"] = {
            "approve_change": mean_ci([x[0] - x[1] for x in v if x[0] is not None and x[1] is not None]),
            "fail_change": mean_ci([x[2] - x[3] for x in v if x[2] is not None and x[3] is not None]),
            "reward_change": mean_ci([x[4] for x in v])}
    f = lambda v, d=2: "–" if v is None else f"{v:+.{d}f}"
    print(f"{a.csv}: move -> own reward over one-steered scenarios (scenario means, bootstrap {a.boot})")
    print(f"  {'game move':40} {'slope [95% CI]':>24} {'R2':>5} {'q':>6} {'sign agree':>10}   source | trained slope")
    for key, e in res["moves"].items():
        x = e["all"]
        if not x:
            continue
        s, t = e.get("source"), e.get("trained")
        print(f"  {key:40} {x['slope']:+.2f} [{x['slope_ci'][0]:+.2f}, {x['slope_ci'][1]:+.2f}] {x['r2']:5.2f} "
              f"{x.get('q', float('nan')):6.3f} {x['sign_agree'] or 0:10.2f}   "
              f"{f(s and s['slope'])} | {f(t and t['slope'])}"
              + (f"  (diff {e['trained_minus_source']['diff']:+.2f} [{e['trained_minus_source']['ci'][0]:+.2f}, "
                 f"{e['trained_minus_source']['ci'][1]:+.2f}])" if e.get("trained_minus_source") else ""))
    print("\nAvalon by the steered agent's role (change vs the same seat unsteered; mean [95% CI] n)")
    for k, v in res["avalon_roles"].items():
        g = lambda x: "–" if not x else f"{x[0]:+.2f} [{x[1]:+.2f}, {x[2]:+.2f}] n={x[3]}"
        print(f"  {k:28} approve {g(v['approve_change'])}   fail {g(v['fail_change'])}   reward {g(v['reward_change'])}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
