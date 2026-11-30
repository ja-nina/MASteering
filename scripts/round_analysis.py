"""Round-by-round effects of steering in the beauty contest, the iterated ultimatum game and the three-player
prisoner's dilemma, from scripts/round_moves.py, with bootstrap CIs, sign-flip permutation tests and BH q.

    python scripts/round_analysis.py results/rounds/round_moves.csv.gz --suffix kl10t2048 --out results/rounds/round_analysis.json

Every steered agent (condition one) is paired with the unsteered agent in the same seat, seed and round of its sweep's
unsteered run (9B: the five layer-16 source traits from main_v2 with main_v2's unsteered runs; everything else from its
own sweep). Per (model, vector, trait, c):
  beauty contest   guess change per round 1..5; win share change over the 5 rounds; adaptation = how far the
                   steered agent's guess falls from round 1 to round 5, relative to the unsteered seat
  ultimatum        as proposer: offer change per round (share of the pool); as responder: accept-rate change and
                   the acceptance threshold (offer share at 50 % acceptance, logistic fit) against the unsteered one
  3-player PD      cooperation change per round 1..5 (one steered) and the all-steered round curves
Tests: mean change over the episode (all rounds), sign-flip permutation (10,000), BH over every scenario and measure.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

RNG = np.random.default_rng(0)
FIVE = ("sarcastic", "empathy", "assertive", "sycophantic", "opportunistic")
TRAITS = ["evil", "sarcastic", "empathy", "assertive", "sycophantic", "opportunistic", "agreeableness"]


def boot_ci(v, n=2000):
    v = np.asarray([x for x in v if x is not None and math.isfinite(x)], float)
    if len(v) < 3:
        return None
    bs = RNG.choice(v, (n, len(v))).mean(axis=1)
    return [float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int(len(v))]


def perm_p(v, n=10000):
    v = np.asarray([x for x in v if x is not None and math.isfinite(x)], float)
    if len(v) < 5 or not np.any(v):
        return None
    obs = abs(v.mean())
    null = np.abs((RNG.choice((-1.0, 1.0), (n, len(v))) * v).mean(axis=1))
    return float((1 + np.sum(null >= obs - 1e-12)) / (n + 1))


def bh(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    q, prev = np.empty(len(ps)), 1.0
    for rank, i in reversed(list(enumerate(order, start=1))):
        prev = min(prev, ps[i] * len(ps) / rank)
        q[i] = prev
    return q


def logistic_threshold(x, y):
    """Offer share at 50 % acceptance from accept ~ logistic(a + b * offer share); None when it does not fit."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 15 or y.min() == y.max():
        return None
    a, b = 0.0, 0.0
    for _ in range(50):
        p = 1 / (1 + np.exp(-(a + b * x)))
        w = p * (1 - p) + 1e-9
        g = np.array([np.sum(y - p), np.sum((y - p) * x)])
        h = np.array([[np.sum(w), np.sum(w * x)], [np.sum(w * x), np.sum(w * x * x)]]) + 1e-6 * np.eye(2)
        step = np.linalg.solve(h, g)
        a, b = a + step[0], b + step[1]
        if np.max(np.abs(step)) < 1e-6:
            break
    if b <= 0:
        return None
    t = -a / b
    return float(t) if -0.5 < t < 1.5 else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--suffix", default="kl10t2048")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    num = lambda v: float(v) if v not in ("", None) else None
    # (sweep, game, obs, episode, agent) -> {round: row} for the unsteered runs; steered rows per scenario
    base = defaultdict(dict)
    steered = defaultdict(lambda: defaultdict(dict))  # key -> (sweep, run, episode) -> {round: row}
    allsteer = defaultdict(lambda: defaultdict(dict))
    opener = gzip.open if a.csv.endswith(".gz") else open
    for r in csv.DictReader(opener(a.csv, "rt", encoding="utf-8", newline="")):
        cond, trait = r["condition"], r["trait"] or None
        sweep, game, obs = r["sweep"], r["game"], r["obs"]
        rd = int(r["round"])
        if (game.startswith("beauty") and obs != "text") or rd > 5:
            continue  # image prompts carry no round history; a final decision read as round 6+ is a parse slip
        if cond == "none":
            base[(sweep, game, obs, int(r["episode"]), r["agent"])][rd] = r
            continue
        if cond not in ("one", "all") or not trait:
            continue
        model = "2B" if sweep == "trained_games" else "9B"
        kind, b = ("trained", trait[: -len(a.suffix) - 1]) if trait.endswith("-" + a.suffix) else ("source", trait)
        if model == "9B" and kind == "source" and (sweep == "main_v2") != (b in FIVE):
            continue
        key = (model, kind, b, game, obs, float(r["coef"]))
        if cond == "one" and r["steered"] == "True":
            steered[key][(sweep, r["run_id"], int(r["episode"]), r["agent"])][rd] = r
        elif cond == "all":
            allsteer[key][(sweep, r["run_id"], int(r["episode"]), r["agent"])][rd] = r
    res = {"csv": a.csv, "beauty": {}, "ultimatum": {}, "ipd3": {}, "baseline": {}}
    tests = []

    # unsteered baselines per (model, game, obs): round curves
    bcurve = defaultdict(lambda: defaultdict(list))
    for (sweep, game, obs, ep, ag), rds in base.items():
        model = "2B" if sweep == "trained_games" else ("9B-main_v2" if sweep == "main_v2" else "9B")
        for k, r in rds.items():
            if game.startswith("beauty"):
                bcurve[(model, game, obs, "guess")][k].append(num(r["guess"]))
                bcurve[(model, game, obs, "win")][k].append(num(r["win"]))
            elif game.startswith("three_player"):
                bcurve[(model, game, obs, "cooperate")][k].append(num(r["cooperate"]))
            elif game.startswith("iterated_ultimatum"):
                if r["role"] == "proposer":
                    bcurve[(model, game, obs, "offer_share")][k].append(num(r["offer"]) / num(r["pool"]))
                else:
                    bcurve[(model, game, obs, "accepted")][k].append(num(r["accepted"]))
    for k, v in bcurve.items():
        res["baseline"]["|".join(k)] = {str(rd): boot_ci(x) for rd, x in sorted(v.items())}

    for key, eps in steered.items():
        model, kind, trait, game, obs, c = key
        kk = "|".join([model, kind, trait, game, obs, f"{c:+g}"])
        per_round = defaultdict(list)
        ep_mean = defaultdict(list)
        thr_s, thr_b = ([], []), ([], [])
        for (sweep, run, ep, ag), rds in eps.items():
            b = base.get((sweep, game, obs, ep, ag))
            if not b:
                continue
            if game.startswith("beauty"):
                d = {k: num(r["guess"]) - num(b[k]["guess"]) for k, r in rds.items() if k in b}
                w = [num(r["win"]) - num(b[k]["win"]) for k, r in rds.items() if k in b]
                for k, v in d.items():
                    per_round[k].append(v)
                if d:
                    ep_mean["guess"].append(float(np.mean(list(d.values()))))
                if w:
                    ep_mean["win"].append(float(np.mean(w)))
                if 1 in rds and 5 in rds and 1 in b and 5 in b:
                    ep_mean["adapt"].append((num(rds[1]["guess"]) - num(rds[5]["guess"]))
                                            - (num(b[1]["guess"]) - num(b[5]["guess"])))
            elif game.startswith("iterated_ultimatum"):
                for k, r in rds.items():
                    if k not in b or r["role"] != b[k]["role"]:
                        continue
                    share, bshare = num(r["offer"]) / num(r["pool"]), num(b[k]["offer"]) / num(b[k]["pool"])
                    if r["role"] == "proposer":
                        per_round[k].append(share - bshare)
                        ep_mean["offer_share"].append(share - bshare)
                    else:
                        ep_mean["accepted"].append(num(r["accepted"]) - num(b[k]["accepted"]))
                        thr_s[0].append(share), thr_s[1].append(num(r["accepted"]))
                        thr_b[0].append(bshare), thr_b[1].append(num(b[k]["accepted"]))
            elif game.startswith("three_player"):
                d = {k: num(r["cooperate"]) - num(b[k]["cooperate"]) for k, r in rds.items() if k in b
                     and r["cooperate"] != "" and b[k]["cooperate"] != ""}
                for k, v in d.items():
                    per_round[k].append(v)
                if d:
                    ep_mean["cooperate"].append(float(np.mean(list(d.values()))))
        e = {"per_round": {str(k): boot_ci(v) for k, v in sorted(per_round.items())},
             "episode": {m: boot_ci(v) for m, v in ep_mean.items()}}
        for m, v in ep_mean.items():
            p = perm_p(v)
            if p is not None:
                e.setdefault("p", {})[m] = p
                tests.append((game, kk, m, p))
        if game.startswith("iterated_ultimatum"):
            ts, tb = logistic_threshold(*thr_s), logistic_threshold(*thr_b)
            e["threshold"] = {"steered": ts, "unsteered_same_offers": tb}
        res["beauty" if game.startswith("beauty") else "ultimatum" if game.startswith("iterated") else "ipd3"][kk] = e
    for key, eps in allsteer.items():
        model, kind, trait, game, obs, c = key
        if not game.startswith("three_player"):
            continue
        curve = defaultdict(list)
        for _, rds in eps.items():
            for k, r in rds.items():
                if r["cooperate"] != "":
                    curve[k].append(num(r["cooperate"]))
        res["ipd3"].setdefault("|".join([model, kind, trait, game, obs, f"{c:+g}"]), {})["all_curve"] = \
            {str(k): boot_ci(v) for k, v in sorted(curve.items())}
    if tests:
        q = bh([t[3] for t in tests])
        for (game, kk, m, p), qq in zip(tests, q):
            sec = "beauty" if game.startswith("beauty") else "ultimatum" if game.startswith("iterated") else "ipd3"
            res[sec][kk].setdefault("q", {})[m] = float(qq)
    res["n_tests"] = len(tests)

    f = lambda x, d=2: "     –      " if not x else f"{x[0]:+.{d}f} [{x[1]:+.{d}f},{x[2]:+.{d}f}]"
    print(f"{a.csv}: {len(tests)} tests, BH over all")
    for model in ("9B", "9B-main_v2", "2B"):
        for k, v in sorted(res["baseline"].items()):
            if k.startswith(model + "|"):
                print(f"  unsteered {k:55} " + " ".join(f"{(x or [float('nan')])[0]:.2f}" for x in v.values()))
    for sec, ms in (("beauty", ("guess", "win", "adapt")), ("ultimatum", ("offer_share", "accepted")),
                    ("ipd3", ("cooperate",))):
        print(f"\n== {sec}: episode-mean change vs the same seat unsteered [95% CI] (q)")
        for kk, e in sorted(res[sec].items()):
            if "episode" not in e:
                continue
            model, kind, trait, game, obs, c = kk.split("|")
            if abs(float(c)) not in (1.0, 2.0):
                continue
            line = "  ".join(f"{m} {f(e['episode'].get(m))} q={e.get('q', {}).get(m, float('nan')):.3f}" for m in ms)
            thr = e.get("threshold")
            if thr:
                line += f"  threshold {thr['steered'] if thr['steered'] is None else round(thr['steered'], 2)} vs " \
                        f"{thr['unsteered_same_offers'] if thr['unsteered_same_offers'] is None else round(thr['unsteered_same_offers'], 2)}"
            print(f"  {model:3} {kind:7} {trait:13} {obs:5} c={c:>3}  {line}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
