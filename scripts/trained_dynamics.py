"""Trained vs source persona vectors on the write-up's questions (thesis_writeup findings F1, F4, F6-F8, F11):
random control, dose response, persistence within an episode, vector + prompt, carriers, contagion, detectability.

    python scripts/trained_dynamics.py results/trained_games/agents.csv.gz --suffix kl10t2048 --max-c 1 \\
        --out results/trained_games/trained_dynamics.json
    python scripts/trained_dynamics.py results/trained_games_9b/agents.csv.gz --suffix kl10t2048 --max-c 2 \\
        --ref results/main_v2/agents.csv.gz --out results/trained_games_9b/trained_dynamics.json

Readouts in SD of the unsteered agents of the same game cell (the phase readouts against the unsteered agents' same
phase), always on the SOURCE trait's direction; rewards paired with the unsteered episode of the same seed (seat for
own reward), in SD of that cell's unsteered rewards / group sums (scripts/report.py). Per (cell, c): the mean over
episodes; pooled: the equal-weight mean over the cells both vectors played (SE = sqrt(sum se^2) / n); a slope per
unit c = through the origin over the pooled per-c means.
  dose          per c, condition all and all_random (norm-matched random direction of that vector, same layer):
                steered agents' readout, their own reward, the group's welfare
  phases        condition one, the steered agent's readout over the first / middle / last third of its turns,
                sign-adjusted (x sign c), |c| = 1; persistence = last / first
  prompt        condition both_one (vector + persona prompt on one agent) vs one, |c| = 1, sign-adjusted readout
  carriers      welfare slope per unit c with one, half, all steered, games with >= 3 players
  contagion     the unsteered co-players' readout slope, one and half
  detect        condition one: AUC of the steered agent's sign-adjusted readout against each co-player's, per |c|
  random_gain   the scenarios steering_gains.py found (iterated_ipd, three_player_ipd, public_goods, hanabi image,
                beauty_contest): welfare with all vs all_random per c
A source trait with under 80 % of its twin's cells takes its source rows (and random) from --ref, as compare_trained.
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
from scripts import report as R  # noqa: E402

TRAITS = ["evil", "sarcastic", "empathy", "assertive", "sycophantic", "opportunistic", "agreeableness"]
CONDS = ("none", "one", "half", "all", "all_random", "both_one")
PHASES = ("early", "mid", "late")
GAIN_GROUPS = ("iterated_ipd_2p", "three_player_ipd_3p", "public_goods_4p", "hanabi_3p", "beauty_contest_3p")


def num(r, k):
    v = r.get(k)
    return float(v) if v not in (None, "") else None


def load(path, mons, max_c, keep=None):
    rows = []
    for r in R.read_csv(path):
        cond = r.get("condition") or "none"
        if cond not in CONDS:
            continue
        coef = 0.0
        if cond != "none":
            if r.get("condition_via") not in (None, "", "vector") and cond != "both_one":
                continue
            coef = num(r, "condition_coefficient")
            if coef is None or abs(coef) > max_c + 1e-9:
                continue
            if keep and not keep(r.get("condition_trait")):
                continue
        mon = {}
        for t in mons:
            for p in ("",) + tuple(f"{x}_" for x in PHASES):
                v = r.get(f"mon_{p}{t}")
                if v not in (None, ""):
                    mon[p + t] = float(v)
        rows.append({"group": r["group"], "obs": r.get("observation") or "text",
                     "cell": (r["group"], r.get("observation") or "text"), "condition": cond,
                     "cluster": (r["run_id"], int(r["episode"])), "episode": int(r["episode"]), "agent": r["agent"],
                     "trait": r.get("condition_trait") or None, "coef": coef, "steered": r.get("steered") == "True",
                     "players": int(r.get("players") or 0), "reward": num(r, "reward"), "score": num(r, "score"),
                     "mon": mon})
    R.use_scores(rows)
    vals = defaultdict(list)
    for r in rows:
        if r["condition"] == "none":
            for k, v in r["mon"].items():
                vals[(r["cell"], k)].append(v)
    st = {k: (float(np.mean(v)), float(np.std(v)) or 1.0) for k, v in vals.items() if len(v) > 1}
    for r in rows:
        r["z"] = {k: (v - st[(r["cell"], k)][0]) / st[(r["cell"], k)][1] for k, v in r["mon"].items()
                  if (r["cell"], k) in st}
        del r["mon"]
    return rows


def ms(v):
    if len(v) < 2:
        return None
    return (float(np.mean(v)), float(np.std(v, ddof=1) / math.sqrt(len(v))), len(v))


def pool(xs):
    xs = [x for x in xs if x and math.isfinite(x[1])]
    if not xs:
        return None
    return (float(np.mean([x[0] for x in xs])), math.sqrt(sum(x[1] ** 2 for x in xs)) / len(xs), len(xs))


def slope0(per_c):
    """Slope through the origin over {c: (m, se, n)}."""
    pts = [(c, p) for c, p in per_c.items() if p and c]
    if not pts:
        return None
    s2 = sum(c * c for c, _ in pts)
    return (sum(c * p[0] for c, p in pts) / s2, math.sqrt(sum(c * c * p[1] ** 2 for c, p in pts)) / s2, len(pts))


class Sweep:
    def __init__(self, rows):
        self.rows = rows
        self.base = {(r["group"], r["obs"], r["episode"], r["agent"]): r for r in rows if r["condition"] == "none"}
        self.base_ep = defaultdict(list)
        for r in rows:
            if r["condition"] == "none":
                self.base_ep[(r["group"], r["obs"], r["episode"])].append(r)
        self.scale = R.reward_scale(rows)
        sums = defaultdict(list)
        for k, rs in self.base_ep.items():
            if all(x["reward"] is not None for x in rs):
                sums[k[:2]].append(sum(x["reward"] for x in rs))
        self.gsd = {c: (float(np.std(v)) or 1.0) if len(v) > 1 else 1.0 for c, v in sums.items()}
        self.constant = R.constant_sum_cells([r for r in rows if r["condition"] == "none"])
        self.eps = defaultdict(lambda: defaultdict(list))  # trait -> (cond, cluster) -> rows
        for r in rows:
            if r["condition"] != "none" and r["trait"]:
                self.eps[r["trait"]][(r["condition"], r["cluster"])].append(r)

    def per_episode(self, trait, ruler):
        """{(cond, cell, c): {measure: [per-episode values]}}"""
        out = defaultdict(lambda: defaultdict(list))
        for (cond, _), rs in self.eps.get(trait, {}).items():
            r0 = rs[0]
            o = out[(cond, r0["cell"], r0["coef"])]
            c = r0["coef"]
            sgn = 1.0 if c > 0 else -1.0
            st = [r for r in rs if r["steered"]]
            un = [r for r in rs if not r["steered"]]
            zs = [r["z"][ruler] for r in st if ruler in r["z"]]
            if zs:
                o["persona"].append(float(np.mean(zs)))
            zu = [r["z"][ruler] for r in un if ruler in r["z"]]
            if zu:
                o["coplayers"].append(float(np.mean(zu)))
            if cond in ("one", "both_one") and len(st) == 1:
                s = st[0]
                for p in PHASES:
                    if f"{p}_{ruler}" in s["z"]:
                        o[f"phase_{p}"].append(sgn * s["z"][f"{p}_{ruler}"])
                if ruler in s["z"]:
                    others = [sgn * u["z"][ruler] for u in un if ruler in u["z"]]
                    if others:
                        me = sgn * s["z"][ruler]
                        o["auc"].append(float(np.mean([1.0 if me > x else 0.5 if me == x else 0.0 for x in others])))
            sc = self.scale.get(r0["cell"], 1.0)
            own = []
            for s in st:
                b = self.base.get((s["group"], s["obs"], s["episode"], s["agent"]))
                if b and s["reward"] is not None and b["reward"] is not None:
                    own.append((s["reward"] - b["reward"]) / sc)
            if own:
                o["own"].append(float(np.mean(own)))
            bs = self.base_ep.get((r0["group"], r0["obs"], r0["episode"]))
            if bs and r0["cell"] not in self.constant and all(x["reward"] is not None for x in rs + bs):
                o["welfare"].append((sum(x["reward"] for x in rs) - sum(x["reward"] for x in bs))
                                    / self.gsd.get(r0["cell"], 1.0))
        return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--suffix", required=True)
    ap.add_argument("--traits", nargs="*", default=TRAITS)
    ap.add_argument("--ref")
    ap.add_argument("--min-cover", type=float, default=0.8)
    ap.add_argument("--max-c", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    src = a.traits
    twin = {t: f"{t}-{a.suffix}" for t in src}
    sw = Sweep(load(a.csv, src + list(twin.values()), a.max_c))
    groups = {r["group"] for r in sw.rows}
    players = {r["cell"]: r["players"] for r in sw.rows}
    data, from_ref = {}, []
    for t in src:
        data[(t, "trained")] = sw.per_episode(twin[t], t)
        data[(t, "source")] = sw.per_episode(t, t)
        ct = {k[1] for k in data[(t, "trained")] if k[0] == "one"}
        cs = {k[1] for k in data[(t, "source")] if k[0] == "one"}
        if len(cs & ct) < a.min_cover * max(1, len(ct)):
            from_ref.append(t)
    if from_ref:
        if not a.ref:
            ap.error(f"source rows missing for {from_ref}: pass --ref")
        rs = Sweep([r for r in load(a.ref, src, a.max_c, keep=lambda tr: tr in from_ref) if r["group"] in groups])
        for t in from_ref:
            data[(t, "source")] = rs.per_episode(t, t)
        players.update({r["cell"]: r["players"] for r in rs.rows})
        del rs
    del sw
    stats = {k: {kk: {m: ms(v) for m, v in o.items()} for kk, o in d.items()} for k, d in data.items()}
    cs_all = sorted({k[2] for d in stats.values() for k in d if k[0] == "one"})
    cs_all = [c for c in cs_all if sum(1 for d in stats.values() for k in d if k[0] == "one" and k[2] == c) >= 20]

    def pooled(traits, kind, cond, c, m, ok=lambda cell: True):
        xs = []
        for t in traits:
            d, other = stats[(t, kind)], stats[(t, "source" if kind == "trained" else "trained")]
            for (cd, cell, cc), st in d.items():
                if cd == cond and cc == c and ok(cell) and (cd, cell, cc) in other:
                    xs.append(st.get(m))
        return pool(xs)

    f = lambda p, d=2: "–" if not p else f"{p[0]:+.{d}f} ± {p[1]:.{d}f}"
    res = {"csv": a.csv, "ref": a.ref, "source_from_ref": from_ref, "cs": cs_all}
    kinds = ("source", "trained")

    print(f"== dose response, all steered: persona | own reward | welfare; vector vs its random direction")
    dose = {}
    for c in cs_all:
        line = []
        for kind in kinds:
            for cond in ("all", "all_random"):
                vals = {m: pooled(src, kind, cond, c, m) for m in ("persona", "own", "welfare")}
                dose[f"{kind}|{cond}|{c:+g}"] = vals
                line.append(f"{kind[:2]}{'-rnd' if cond == 'all_random' else ''}: "
                            + " ".join(f(vals[m]) for m in ("persona", "own", "welfare")))
        print(f"  c={c:+5g}  " + "  ||  ".join(line))
    res["dose"] = dose

    print("\n== random control by trait: slope per unit c (|c| <= 1), all vs all_random")
    rnd = {}
    for t in src:
        line = []
        for kind in kinds:
            for m in ("persona", "own", "welfare"):
                v = slope0({c: pooled([t], kind, "all", c, m) for c in cs_all if abs(c) <= 1})
                r = slope0({c: pooled([t], kind, "all_random", c, m) for c in cs_all if abs(c) <= 1})
                rnd[f"{t}|{kind}|{m}"] = {"vector": v, "random": r}
                line.append(f"{m} {f(v)} (rnd {f(r)})")
        print(f"  {t:14} source: " + "; ".join(line[:3]) + "\n  " + " " * 14 + " trained: " + "; ".join(line[3:]))
    res["random"] = rnd

    print("\n== persistence within an episode, condition one, |c| = 1, sign-adjusted readout: early | mid | late "
          "(last/first)")
    ph = {}
    for t in src + ["ALL"]:
        ts = src if t == "ALL" else [t]
        line = []
        for kind in kinds:
            p = {x: pool([pooled(ts, kind, "one", c, f"phase_{x}") for c in (-1.0, 1.0)]) for x in PHASES}
            ratio = p["late"][0] / p["early"][0] if p["early"] and p["late"] and p["early"][0] else None
            ph[f"{t}|{kind}"] = {**p, "late_over_early": ratio}
            line.append(f"{kind}: " + " | ".join(f(p[x]) for x in PHASES) + (f" ({ratio:.2f})" if ratio else ""))
        print(f"  {t:14} " + "    ".join(line))
    res["phases"] = ph

    print("\n== vector + prompt on one agent (both_one) vs vector alone, |c| = 1, sign-adjusted persona; own reward")
    pr = {}
    for t in src + ["ALL"]:
        ts = src if t == "ALL" else [t]
        line = []
        for kind in kinds:
            def sp(cond, m):
                xs = [pooled(ts, kind, cond, c, m) for c in (-1.0, 1.0)]
                if m == "persona":
                    xs = [(x[0] * (1 if c > 0 else -1), x[1], x[2]) if x else None for x, c in zip(xs, (-1.0, 1.0))]
                return pool(xs)
            v = {"one": sp("one", "persona"), "both_one": sp("both_one", "persona"),
                 "own_one": sp("one", "own"), "own_both": sp("both_one", "own")}
            pr[f"{t}|{kind}"] = v
            line.append(f"{kind}: {f(v['one'])} -> {f(v['both_one'])}  own {f(v['own_one'])} -> {f(v['own_both'])}")
        print(f"  {t:14} " + "    ".join(line))
    res["prompt"] = pr

    print("\n== carriers (games with >= 3 players): welfare slope per unit c, one | half | all; co-players' readout "
          "slope, one | half")
    big = lambda cell: players.get(cell, 0) >= 3
    car = {}
    for t in src + ["ALL"]:
        ts = src if t == "ALL" else [t]
        line = []
        for kind in kinds:
            w = {cond: slope0({c: pooled(ts, kind, cond, c, "welfare", big) for c in cs_all if abs(c) <= 1})
                 for cond in ("one", "half", "all")}
            co = {cond: slope0({c: pooled(ts, kind, cond, c, "coplayers") for c in cs_all if abs(c) <= 1})
                  for cond in ("one", "half")}
            car[f"{t}|{kind}"] = {"welfare": w, "coplayers": co}
            line.append(f"{kind}: " + " | ".join(f(w[x]) for x in ("one", "half", "all"))
                        + "  co " + " | ".join(f(co[x]) for x in ("one", "half")))
        print(f"  {t:14} " + "    ".join(line))
    res["carriers"] = car

    print("\n== detectability, condition one: AUC of the steered agent's readout against its co-players, per |c|")
    det = {}
    for t in src + ["ALL"]:
        ts = src if t == "ALL" else [t]
        line = []
        for kind in kinds:
            v = {}
            for ac in sorted({abs(c) for c in cs_all}):
                v[ac] = pool([pooled(ts, kind, "one", c, "auc") for c in (-ac, ac)])
            det[f"{t}|{kind}"] = {f"{k:g}": x for k, x in v.items()}
            line.append(f"{kind}: " + " ".join(f"|c|={k:g} {x[0]:.2f}" if x else "" for k, x in v.items()))
        print(f"  {t:14} " + "    ".join(line))
    res["detect"] = det

    print("\n== the gain scenarios: welfare per c, all steered vs its random direction (source | trained)")
    gain = {}
    for g in GAIN_GROUPS:
        for obs in ("text", "image"):
            ok = lambda cell, g=g, obs=obs: cell == (g, obs)
            vals = {}
            for c in cs_all:
                for kind in kinds:
                    for cond in ("all", "all_random"):
                        vals[f"{kind}|{cond}|{c:+g}"] = pooled(src, kind, cond, c, "welfare", ok)
            if not any(vals.values()):
                continue
            gain[f"{g}/{obs}"] = vals
            print(f"  {g}/{obs}")
            for c in cs_all:
                print(f"    c={c:+5g}  source {f(vals[f'source|all|{c:+g}'])} (rnd {f(vals[f'source|all_random|{c:+g}'])})"
                      f"   trained {f(vals[f'trained|all|{c:+g}'])} (rnd {f(vals[f'trained|all_random|{c:+g}'])})")
    res["gain_scenarios"] = gain
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
