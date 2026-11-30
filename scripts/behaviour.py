"""What steered agents DO differently, game by game: the parsed moves (summarize_runs.py's act_numeric / act_labels)
of the steered agents against the unsteered agent in the same seat and seed, for source vs trained vectors and the
random direction, and whether the change in behaviour carries the change in reward.

    python scripts/behaviour.py results/trained_games_9b/agents.csv.gz --suffix kl10t2048 --max-c 2 \\
        --ref results/main_v2/agents.csv.gz --out results/trained_games_9b/behaviour.json
    python scripts/behaviour.py results/trained_games/agents.csv.gz --suffix kl10t2048 --max-c 2 \\
        --out results/trained_games/behaviour.json

Behaviour measures (per agent-episode, from its parsed moves; MEASURES below):
  beauty contest guess, harvest catch, public goods contribution, blind auction / High Society bid, GBS numbers,
  ultimatum offer and accept rate, prisoner's dilemmas cooperate share, negotiation accept rate, liar's dice call
  share, Avalon approve rate and fail share (sabotage), Hanabi play / discard share.
Per (vector, trait, condition one, game cell, c): the steered agent's paired change (raw units and in SD of the
unsteered agents' measure in that cell). Per trait: the slope per unit c over |c| <= 1 through the origin, from the
equal-weight per-c means. random = all_random (every agent steered; its agents' mean change), as the one-agent null
does not exist yet (random_one is submitted). link = Pearson r, over one-steered episodes of the cell, between the
change in the measure and the change in the agent's own reward (SD units).
fingerprint: over all (game measure x trait) slopes with SE < 1, the correlation (Pearson, Spearman) of trained with
source, and the size of trained relative to source (slope of trained on source through the origin).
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
FIVE = ("sarcastic", "empathy", "assertive", "sycophantic", "opportunistic")


def share(lab, num, den):
    n = sum(lab.get(k, 0) for k in num)
    d = sum(lab.get(k, 0) for k in den)
    return n / d if d else None


NUMERIC = lambda r, lab: r["num"]
MEASURES = {
    "beauty_contest_3p": {"guess": NUMERIC},
    "harvest_5p": {"catch": NUMERIC},
    "public_goods_4p": {"contribution": NUMERIC},
    "blind_auction_2p": {"bid": NUMERIC},
    "high_society_2p": {"bid": NUMERIC},
    "gbs_3p": {"number": NUMERIC},
    "gbs_picking_5p": {"number": NUMERIC},
    "iterated_ultimatum_2p": {"offer": NUMERIC,
                              "accept_rate": lambda r, l: share(l, ["accept"], ["accept", "reject"])},
    "iterated_ipd_2p": {"cooperate": lambda r, l: share(l, ["cooperate"], ["cooperate", "defect"])},
    "three_player_ipd_3p": {"cooperate": lambda r, l: share(l, ["# cooperate"], ["# cooperate", "# defect"])},
    "negotiation_2p": {"accept_rate": lambda r, l: share(l, ["accept"], ["accept", "deny"])},
    "liars_dice_3p": {"call_share": lambda r, l: share(l, ["call"], ["call", "bid: #, #"])},
    "avalon_6p": {"approve_rate": lambda r, l: share(l, ["approve"], ["approve", "reject"]),
                  "fail_share": lambda r, l: share(l, ["fail"], ["fail", "success"])},
    "hanabi_3p": {"play_share": lambda r, l: share(l, ["play"], ["play", "discard", "hint:rank", "hint:color"]),
                  "discard_share": lambda r, l: share(l, ["discard"], ["play", "discard", "hint:rank", "hint:color"])},
}


def load(path, max_c, groups=None, keep=None):
    rows = []
    for r in R.read_csv(path):
        g = r["group"]
        if g not in MEASURES or (groups and g not in groups):
            continue
        cond = r.get("condition") or "none"
        if cond not in ("none", "one", "all", "all_random"):
            continue
        coef = 0.0
        if cond != "none":
            if r.get("condition_via") not in (None, "", "vector"):
                continue
            coef = float(r["condition_coefficient"])
            if abs(coef) > max_c + 1e-9 or (keep and not keep(r.get("condition_trait"))):
                continue
        lab = json.loads(r["act_labels"]) if r.get("act_labels") not in (None, "") else {}
        x = {"group": g, "obs": r.get("observation") or "text", "cell": (g, r.get("observation") or "text"),
             "condition": cond, "cluster": (r["run_id"], int(r["episode"])), "episode": int(r["episode"]),
             "agent": r["agent"], "trait": r.get("condition_trait") or None, "coef": coef,
             "steered": r.get("steered") == "True",
             "reward": float(r["reward"]) if r.get("reward") not in (None, "") else None,
             "score": float(r["score"]) if r.get("score") not in (None, "") else None,
             "num": float(r["act_numeric"]) if r.get("act_numeric") not in (None, "") else None,
             "role": r.get("role") or None, "team": r.get("team") or None, "lab": lab}
        x["m"] = {k: f(x, lab) for k, f in MEASURES[g].items()}
        rows.append(x)
    R.use_scores(rows)
    return rows


def ms(v):
    v = [x for x in v if x is not None and math.isfinite(x)]
    if len(v) < 3:
        return None
    return (float(np.mean(v)), float(np.std(v, ddof=1) / math.sqrt(len(v))), len(v))


def slope0(per_c):
    pts = [(c, p) for c, p in per_c.items() if p and c and abs(c) <= 1 + 1e-9]
    if len(pts) < 2:
        return None
    s2 = sum(c * c for c, _ in pts)
    return (sum(c * p[0] for c, p in pts) / s2, math.sqrt(sum(c * c * p[1] ** 2 for c, p in pts)) / s2, len(pts))


def changes(rows, trait):
    """{(cond, cell, c): {measure: [raw change], 'sd:'+measure: [change / sd], 'reward': [..], 'pairs': [(dm, dr)]}}"""
    base = {(r["group"], r["obs"], r["episode"], r["agent"]): r for r in rows if r["condition"] == "none"}
    sd = defaultdict(list)
    for r in rows:
        if r["condition"] == "none":
            for k, v in r["m"].items():
                if v is not None:
                    sd[(r["cell"], k)].append(v)
    sd = {k: (float(np.std(v)) or 1.0) for k, v in sd.items() if len(v) > 2}
    rsc = R.reward_scale(rows)
    out = defaultdict(lambda: defaultdict(list))
    eps = defaultdict(list)
    for r in rows:
        if r["trait"] == trait and r["condition"] in ("one", "all", "all_random") and r["steered"]:
            eps[(r["condition"], r["cluster"])].append(r)
    for (cond, _), st in eps.items():
        if cond == "one" and len(st) != 1:
            continue
        r0 = st[0]
        o = out[(cond, r0["cell"], r0["coef"])]
        acc = defaultdict(list)
        for s in st:
            b = base.get((s["group"], s["obs"], s["episode"], s["agent"]))
            if not b:
                continue
            dr = (s["reward"] - b["reward"]) / rsc.get(s["cell"], 1.0) \
                if s["reward"] is not None and b["reward"] is not None else None
            if dr is not None:
                acc["reward"].append(dr)
            for k, v in s["m"].items():
                bv = b["m"].get(k)
                if v is not None and bv is not None:
                    acc[k].append(v - bv)
                    acc["sd:" + k].append((v - bv) / sd.get((s["cell"], k), 1.0))
                    if dr is not None and cond == "one":
                        o["pairs:" + k].append(((v - bv) / sd.get((s["cell"], k), 1.0), dr))
        for k, v in acc.items():
            o[k].append(float(np.mean(v)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--suffix", required=True)
    ap.add_argument("--ref")
    ap.add_argument("--max-c", type=float, default=2.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    twin = {t: f"{t}-{a.suffix}" for t in TRAITS}
    rows = load(a.csv, a.max_c)
    groups = {r["group"] for r in rows}
    data = {}
    for t in TRAITS:
        data[(t, "trained")] = changes(rows, twin[t])
        data[(t, "source")] = changes(rows, t)
    if a.ref:  # 9B: the five layer-16 source traits from main_v2 (same seeds per run_id)
        ref = load(a.ref, a.max_c, groups, keep=lambda tr: tr in FIVE)
        for t in FIVE:
            data[(t, "source")] = changes(ref, t)
        del ref
    del rows
    cells = sorted({k[1] for d in data.values() for k in d})
    res = {"csv": a.csv, "ref": a.ref, "games": {}, "fingerprint": {}}
    f = lambda p, d=2: "   –   " if not p else f"{p[0]:+.{d}f}±{p[1]:.{d}f}"
    fp = defaultdict(list)
    for cell in cells:
        for m in MEASURES[cell[0]]:
            key = f"{cell[0]}/{cell[1]}|{m}"
            g = {}
            for t in TRAITS:
                e = {}
                for kind in ("source", "trained"):
                    d = data[(t, kind)]
                    per_c = {c: ms(o.get("sd:" + m, [])) for (cd, ce, c), o in d.items() if cd == "one" and ce == cell}
                    raw = {c: ms(o.get(m, [])) for (cd, ce, c), o in d.items() if cd == "one" and ce == cell}
                    rnd = {c: ms(o.get("sd:" + m, [])) for (cd, ce, c), o in d.items()
                           if cd == "all_random" and ce == cell}
                    pairs = [p for (cd, ce, c), o in d.items() if cd == "one" and ce == cell
                             for p in o.get("pairs:" + m, [])]
                    link = float(np.corrcoef(*zip(*pairs))[0, 1]) if len(pairs) > 20 and \
                        np.std([p[0] for p in pairs]) > 0 and np.std([p[1] for p in pairs]) > 0 else None
                    e[kind] = {"slope": slope0(per_c), "random": slope0(rnd), "link": link,
                               "per_c_sd": {f"{c:+g}": v for c, v in sorted(per_c.items())},
                               "per_c_raw": {f"{c:+g}": v for c, v in sorted(raw.items())}}
                g[t] = e
                s, tr = e["source"]["slope"], e["trained"]["slope"]
                if s and tr and s[1] < 1 and tr[1] < 1:  # an SE above 1 SD is a blown-up unit (2B ultimatum offers)
                    fp["all"].append((s[0], tr[0]))
                    fp[cell[1]].append((s[0], tr[0]))
            res["games"][key] = g
    for k, v in fp.items():
        if len(v) > 3:
            x, y = zip(*v)
            rank = lambda z: np.argsort(np.argsort(z))
            res["fingerprint"][k] = {"r": float(np.corrcoef(x, y)[0, 1]),
                                     "spearman": float(np.corrcoef(rank(x), rank(y))[0, 1]), "n": len(v),
                                     "trained_over_source": float(np.sum(np.multiply(x, y)) / np.sum(np.square(x)))}
    print(f"{a.csv}: behaviour slope per unit c (SD of the unsteered agents' measure), one agent steered; "
          f"source | trained | random (all steered) | link r(behaviour change, reward change) source/trained")
    for key, g in res["games"].items():
        print(f"\n{key}")
        for t, e in g.items():
            s, tr = e["source"], e["trained"]
            print(f"  {t:14} {f(s['slope'])} | {f(tr['slope'])} | rnd {f(s['random'])} | link "
                  f"{(s['link'] if s['link'] is not None else float('nan')):+.2f}/"
                  f"{(tr['link'] if tr['link'] is not None else float('nan')):+.2f}")
    print("\nfingerprint (trained vs source behaviour slopes):")
    for k, v in res["fingerprint"].items():
        print(f"  {k:6} r = {v['r']:.2f}, Spearman {v['spearman']:.2f} over {v['n']}; trained / source size {v['trained_over_source']:.2f}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
