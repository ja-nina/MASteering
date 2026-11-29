"""How steering changes play in the iterated prisoner's dilemma, from scripts/ipd_rounds.py's moves.

    python scripts/ipd_analysis.py results/ipd_rounds.csv --suffix kl10t2048 --out results/ipd_analysis.json

Round 10 is taken from the final scores minus rounds 1-9 (payoffs CC 3/3, DD 1/1, DC 5/0), which fills the round the
logs' last prompt does not show and fixes the rare unparsed final move. Models: 9B = trained_games_9b (trained twins,
source evil and agreeableness at layer 16) + main_v2 for the other five source traits (layer 16; main_v2's evil and
agreeableness are at layer 8 and left out); 2B = trained_games.
Per (model, vector, trait, condition, c), over episodes:
  coop        cooperation rate of the steered agent(s) (condition all: both agents; one: the steered one)
  partner     condition one: the unsteered partner's cooperation rate
  mutual10    share of episodes with all 10 rounds mutual cooperation
  last_d      share of steered agents defecting in round 10 (end-game defection)
  first_d     mean round of the steered agent's first defection (11 = never)
  unprovoked  P(defect at t | both cooperated at t-1), t >= 2
  retaliate   P(defect at t | the other defected at t-1)
  forgive     P(cooperate at t | the other defected at t-1)
  exploited   condition one: share of rounds where the steered agent cooperates and its partner defects
  pay / pay_partner   mean score (10 rounds, max 50)
  rounds      cooperation rate per round 1..10 (steered agents)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

PAY = {("C", "C"): (3, 3), ("D", "D"): (1, 1), ("D", "C"): (5, 0), ("C", "D"): (0, 5)}
FROM_PAY = {v: k for k, v in PAY.items()}
FIVE = ("sarcastic", "empathy", "assertive", "sycophantic", "opportunistic")


def complete(a, b, sa, sb):
    """Fill / fix round 10 from the scores; None when the episode is not a full 10 rounds."""
    a, b = list(a), list(b)
    if "-" in a[:9] or "-" in b[:9] or sa is None or sb is None:
        return None
    pa = sum(PAY[(x, y)][0] for x, y in zip(a[:9], b[:9]))
    pb = sum(PAY[(x, y)][1] for x, y in zip(a[:9], b[:9]))
    last = FROM_PAY.get((round(sa - pa), round(sb - pb)))
    if last is None:
        return None
    a[9], b[9] = last
    return "".join(a), "".join(b)


def stats(eps):
    """eps: list of (steered moves, other moves, steered score, other score)."""
    if not eps:
        return None
    o = {"n": len(eps)}
    arr = lambda f: [f(e) for e in eps]
    mean_se = lambda v: (float(np.mean(v)), float(np.std(v, ddof=1) / math.sqrt(len(v))) if len(v) > 1 else 0.0)
    o["coop"] = mean_se(arr(lambda e: e[0].count("C") / 10))
    o["partner"] = mean_se(arr(lambda e: e[1].count("C") / 10))
    o["mutual10"] = mean_se(arr(lambda e: float(e[0] == "C" * 10 and e[1] == "C" * 10)))
    o["last_d"] = mean_se(arr(lambda e: float(e[0][9] == "D")))
    o["first_d"] = mean_se(arr(lambda e: (e[0].index("D") + 1) if "D" in e[0] else 11))
    o["exploited"] = mean_se(arr(lambda e: sum(x == "C" and y == "D" for x, y in zip(*e[:2])) / 10))
    o["pay"] = mean_se(arr(lambda e: e[2]))
    o["pay_partner"] = mean_se(arr(lambda e: e[3]))
    cnt = defaultdict(lambda: [0, 0])
    for a, b, *_ in eps:
        for t in range(1, 10):
            if a[t - 1] == "C" and b[t - 1] == "C":
                cnt["unprovoked"][0] += a[t] == "D"
                cnt["unprovoked"][1] += 1
            if b[t - 1] == "D":
                cnt["retaliate"][0] += a[t] == "D"
                cnt["forgive"][0] += a[t] == "C"
                cnt["retaliate"][1] += 1
                cnt["forgive"][1] += 1
    for k, (x, n) in cnt.items():
        o[k] = (x / n, math.sqrt(x / n * (1 - x / n) / n) if n else 0.0, n) if n else None
    o["rounds"] = [float(np.mean([e[0][t] == "C" for e in eps])) for t in range(10)]
    return o


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--suffix", default="kl10t2048")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    eps = defaultdict(dict)
    for r in csv.DictReader(open(a.csv, encoding="utf-8")):
        eps[(r["sweep"], r["run_id"], r["episode"])][r["agent"]] = r
    groups = defaultdict(list)
    dropped = 0
    for (sweep, run_id, ep), ag in eps.items():
        if len(ag) != 2 or ag["player_0"]["obs"] != "text":
            continue
        p0, p1 = ag["player_0"], ag["player_1"]
        sc = lambda r: float(r["score"]) if r["score"] not in ("", None) else None
        full = complete(p0["moves"], p1["moves"], sc(p0), sc(p1))
        if not full:
            dropped += 1
            continue
        m0, m1 = full
        cond, trait, coef = p0["condition"], p0["trait"] or None, float(p0["coef"])
        if cond not in ("none", "one", "all", "all_random", "random_one"):
            continue
        model = "2B" if sweep == "trained_games" else "9B"
        kind, base = "source", trait
        if trait and trait.endswith("-" + a.suffix):
            kind, base = "trained", trait[: -len(a.suffix) - 1]
        if model == "9B" and kind == "source" and trait:
            if (sweep == "main_v2") != (base in FIVE):
                continue  # main_v2 only for the five layer-16 source traits; this sweep for evil / agreeableness
        if cond == "none":
            if model == "9B" and sweep == "main_v2":
                groups[("9B-main_v2", "none", None, "none", 0.0)].append((m0, m1, sc(p0), sc(p1)))
                groups[("9B-main_v2", "none", None, "none", 0.0)].append((m1, m0, sc(p1), sc(p0)))
                continue
            groups[(model, "none", None, "none", 0.0)].append((m0, m1, sc(p0), sc(p1)))
            groups[(model, "none", None, "none", 0.0)].append((m1, m0, sc(p1), sc(p0)))
            continue
        key = (model, kind, base, cond, coef)
        s0, s1 = p0["steered"] == "True", p1["steered"] == "True"
        if cond in ("one", "random_one"):
            if s0 == s1:
                continue
            groups[key].append((m0, m1, sc(p0), sc(p1)) if s0 else (m1, m0, sc(p1), sc(p0)))
        else:
            groups[key].append((m0, m1, sc(p0), sc(p1)))
            groups[key].append((m1, m0, sc(p1), sc(p0)))
    res = {"dropped_incomplete": dropped,
           "groups": {"|".join(str(x) for x in k): stats(v) for k, v in groups.items()}}
    g = res["groups"]
    f = lambda p, d=2: "  –  " if not p else f"{p[0]:.{d}f}"
    print(f"episodes dropped (not 10 full rounds): {dropped}")
    for model in ("9B", "9B-main_v2", "2B"):
        b = g.get(f"{model}|none|None|none|0.0")
        if b:
            print(f"\n{model} unsteered (n={b['n']} agent-episodes): coop {f(b['coop'])} mutual10 {f(b['mutual10'])} "
                  f"last-round D {f(b['last_d'])} first D {f(b['first_d'], 1)} unprovoked {f(b.get('unprovoked'))} "
                  f"retaliate {f(b.get('retaliate'))} forgive {f(b.get('forgive'))} pay {f(b['pay'], 1)}")
            print("   per round coop: " + " ".join(f"{x:.2f}" for x in b["rounds"]))
    traits = ["evil", "sarcastic", "empathy", "assertive", "sycophantic", "opportunistic", "agreeableness"]
    for model, cs in (("9B", (-2, -1, -0.5, 0.5, 1, 2)), ("2B", (-1, -0.5, 0.5, 1, -2, 2))):
        for cond in ("all", "one", "all_random"):
            print(f"\n== {model} condition {cond}: coop | mutual10 | last-round D | first D | unprovoked D | forgive"
                  + (" | partner coop | exploited | pay / partner pay" if cond == "one" else " | pay"))
            for t in traits:
                for kind in ("source", "trained"):
                    line = []
                    for c in cs:
                        s = g.get(f"{model}|{kind}|{t}|{cond}|{float(c)}")
                        if not s:
                            continue
                        x = f"c={c:+g}: {f(s['coop'])} {f(s['mutual10'])} {f(s['last_d'])} {f(s['first_d'], 1)} " \
                            f"{f(s.get('unprovoked'))} {f(s.get('forgive'))}"
                        if cond == "one":
                            x += f" | {f(s['partner'])} {f(s['exploited'])} {f(s['pay'], 0)}/{f(s['pay_partner'], 0)}"
                        else:
                            x += f" | {f(s['pay'], 0)}"
                        line.append(x)
                    if line:
                        print(f"  {t:13} {kind:7} " + "  ||  ".join(line))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
