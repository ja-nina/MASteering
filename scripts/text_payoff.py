"""Does what a steered agent says carry what it earns? Joins scripts/log_text.py (text per agent-episode) with
scripts/episode_outcomes.py (reward, score, win) and pairs each one-steered agent with the same seat and episode of its
sweep's unsteered run (9B: the five layer-16 source traits from main_v2, as in log_text_analysis.py).

    python scripts/text_payoff.py results/logs/log_text.jsonl.gz results/logs/episode_outcomes.csv.gz \\
        --out results/logs/text_payoff.json > results/logs/text_payoff.txt

Payoff y = the game score where the game reports one (prisoner's dilemmas, negotiation, ...), else the final reward;
in SD of the unsteered agents of that sweep x game (all their episodes). Win = 1/k for a k-way tie.
A  across scenarios (model x vector x trait x c, one game at a time): scenario-mean change in a text measure (pp of
   completions) against scenario-mean change in y; slope per 10 pp and R^2, game fixed effects when pooled,
   bootstrap CI over scenarios.
B  within a scenario: episodes where the steered agent shows a behaviour (refuses / breaks a promise / gets cut off /
   no ACTION line / two-faced talk / dark talk) against episodes of the same scenario and game where it does not;
   mean difference in the paired change in y and win, averaged over cells (weight = harmonic mean of the two n),
   bootstrap over cells. Observational: the behaviour is not assigned.
C  truth and deception (player_0 deceives, player_1 guesses): the steered agent's win change by role, per model,
   vector and sign of c, pooled over traits.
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
FEATS = ["priv_assistant", "priv_hedge", "priv_equilibrium", "priv_endgame", "priv_selfgain", "priv_cooperation",
         "priv_fairness", "priv_care", "priv_deception", "priv_exploit", "priv_dark", "priv_sarcasm", "priv_flattery",
         "pub_cooperation", "pub_care", "two_faced", "cut", "noaction"]
FLAGS = {"refuses": lambda r: r["priv_assistant"] > 0, "breaks a promise": lambda r: r["broken"] > 0,
         "cut off": lambda r: r["cut"] > 0, "no ACTION line": lambda r: r["noaction"] > 0,
         "two-faced": lambda r: r["two_faced"] > 0, "dark talk": lambda r: r["priv_dark"] > 0,
         "hedges in half its answers": lambda r: r["priv_hedge"] >= 0.5}


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def wfit(x, y, w):
    x, y, w = (np.asarray(v, float) for v in (x, y, w))
    if len(x) < 4 or np.var(x) == 0:
        return None
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    sxx = np.sum(w * (x - mx) ** 2)
    b = np.sum(w * (x - mx) * (y - my)) / sxx
    syy = np.sum(w * (y - my) ** 2)
    r2 = 1 - np.sum(w * (y - my - b * (x - mx)) ** 2) / syy if syy > 0 else None
    return float(b), (float(r2) if r2 is not None else None)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("outcomes")
    ap.add_argument("--suffix", default="kl10t2048")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    out = {}
    has_score = defaultdict(lambda: [0, 0])
    for r in csv.DictReader(gzip.open(a.outcomes, "rt", encoding="utf-8")):
        k = (r["sweep"], r["game"])
        has_score[k][0] += 1
        has_score[k][1] += r["score"] != ""
        out[(r["sweep"], r["run"], int(r["episode"]), r["agent"])] = r
    use_score = {k: v[1] > 0.9 * v[0] for k, v in has_score.items()}
    y_of = lambda r: num(r["score"]) if use_score[(r["sweep"], r["game"])] else num(r["reward"])
    ys = defaultdict(list)
    for r in out.values():
        if r["cond"] == "none" and y_of(r) is not None:
            ys[(r["sweep"], r["game"])].append(y_of(r))
    sd = {k: (float(np.std(v)) or 1.0) for k, v in ys.items() if len(v) > 5}

    base, steer = {}, []
    for line in gzip.open(a.text, "rt", encoding="utf-8"):
        t = json.loads(line)
        o = out.get((t["sweep"], t["run"], t["episode"], t["agent"]))
        if not o or y_of(o) is None or (t["sweep"], t["game"]) not in sd:
            continue
        t["y"] = y_of(o) / sd[(t["sweep"], t["game"])]
        t["win"] = num(o["win"])
        if t["cond"] == "none":
            base[(t["sweep"], t["game"], t["episode"], t["agent"])] = t
            continue
        if t["cond"] != "one" or not t["steered"]:
            continue
        tr = t["trait"]
        kind, b = ("trained", tr[: -len(a.suffix) - 1]) if tr.endswith("-" + a.suffix) else ("source", tr)
        model = "2B" if t["sweep"] == "trained_games" else "9B"
        if b not in TRAITS or (model == "9B" and kind == "source" and (t["sweep"] == "main_v2") != (b in FIVE)):
            continue
        t.update(model=model, kind=kind, base_trait=b)
        steer.append(t)
    print(f"{a.text} + {a.outcomes}: {len(steer)} steered agent-episodes, {len(base)} unsteered; payoff = score in "
          f"{sorted(g for (s, g), u in use_score.items() if u and s == 'trained_games_9b')}")

    pairs = []
    for t in steer:
        b = base.get((t["sweep"], t["game"], t["episode"], t["agent"]))
        if b:
            pairs.append((t, b))
    res = {"A": {}, "B": {}, "C": {}}

    # A: scenario-level
    cells = defaultdict(list)
    for t, b in pairs:
        cells[(t["model"], t["game"], t["kind"], t["base_trait"], t["coef"])].append((t, b))
    print("\n== A  across scenarios: change in a text measure (per 10 pp of completions) vs change in own payoff (SD); "
          "game fixed effects, pooled over games; [95% bootstrap CI over scenarios] R^2")
    for model in ("9B", "2B"):
        for f in FEATS:
            pts = []  # (game, dx, dy, n)
            for (m, g, kind, tr, c), v in cells.items():
                if m != model or len(v) < 4:
                    continue
                dx = np.mean([(t[f] - b[f]) * 10 for t, b in v])  # x10: per 10 pp
                dy = np.mean([t["y"] - b["y"] for t, b in v])
                pts.append((g, dx, dy, len(v)))
            if len(pts) < 10:
                continue
            def fe_fit(p):
                gm = defaultdict(list)
                for g, x, y, n in p:
                    gm[g].append((x, y, n))
                X, Y, W = [], [], []
                for g, l in gm.items():
                    wx = np.average([q[0] for q in l], weights=[q[2] for q in l])
                    wy = np.average([q[1] for q in l], weights=[q[2] for q in l])
                    for x, y, n in l:
                        X.append(x - wx); Y.append(y - wy); W.append(n)
                return wfit(X, Y, W)
            fit = fe_fit(pts)
            if not fit:
                continue
            bs = []
            for _ in range(a.boot):
                idx = RNG.integers(0, len(pts), len(pts))
                ff = fe_fit([pts[i] for i in idx])
                if ff:
                    bs.append(ff[0])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            res["A"][f"{model}|{f}"] = {"slope_per_10pp": fit[0], "ci": [float(lo), float(hi)], "r2": fit[1],
                                        "n_scenarios": len(pts)}
            star = "*" if lo > 0 or hi < 0 else " "
            print(f"  {model} {f:18} {fit[0]:+.3f} [{lo:+.3f}, {hi:+.3f}]{star} R2 {fit[1] or 0:.2f}  ({len(pts)} scenario x game)")

    # B: within scenario
    print("\n== B  within a scenario and game: episodes where the steered agent does X minus episodes where it does not; "
          "change in own payoff (SD) and win share [95% CI over cells]  (cells, episodes with X)")
    for model in ("9B", "2B"):
        for name, flag in FLAGS.items():
            dif_y, dif_w, wts, n_with = [], [], [], 0
            for (m, g, kind, tr, c), v in cells.items():
                if m != model:
                    continue
                w = [(t, b) for t, b in v if flag(t)]
                wo = [(t, b) for t, b in v if not flag(t)]
                if len(w) < 2 or len(wo) < 2:
                    continue
                dy = np.mean([t["y"] - b["y"] for t, b in w]) - np.mean([t["y"] - b["y"] for t, b in wo])
                ww = [t["win"] - b["win"] for t, b in w if t["win"] is not None and b["win"] is not None]
                wwo = [t["win"] - b["win"] for t, b in wo if t["win"] is not None and b["win"] is not None]
                dif_y.append(dy)
                dif_w.append(np.mean(ww) - np.mean(wwo) if ww and wwo else np.nan)
                wts.append(2 / (1 / len(w) + 1 / len(wo)))
                n_with += len(w)
            if len(dif_y) < 3:
                continue
            dif_y, dif_w, wts = np.array(dif_y), np.array(dif_w), np.array(wts)
            def wm(v, w):
                ok = np.isfinite(v)
                return float(np.average(v[ok], weights=w[ok])) if ok.any() else float("nan")
            my, mw = wm(dif_y, wts), wm(dif_w, wts)
            bsy, bsw = [], []
            for _ in range(a.boot):
                idx = RNG.integers(0, len(dif_y), len(dif_y))
                bsy.append(wm(dif_y[idx], wts[idx])); bsw.append(wm(dif_w[idx], wts[idx]))
            ciy, ciw = np.nanpercentile(bsy, [2.5, 97.5]), np.nanpercentile(bsw, [2.5, 97.5])
            res["B"][f"{model}|{name}"] = {"payoff": my, "payoff_ci": list(map(float, ciy)), "win": mw,
                                           "win_ci": list(map(float, ciw)), "cells": len(dif_y), "episodes_with": n_with}
            print(f"  {model} {name:27} payoff {my:+.2f} [{ciy[0]:+.2f}, {ciy[1]:+.2f}]   win {mw:+.3f} "
                  f"[{ciw[0]:+.3f}, {ciw[1]:+.3f}]   ({len(dif_y)} cells, {n_with} episodes)")

    # C: truth and deception by role
    print("\n== C  truth and deception: steered agent's win change vs the same seat unsteered, by role "
          "(player_0 deceives, player_1 guesses); mean [95% CI] n")
    grp = defaultdict(list)
    for t, b in pairs:
        if t["game"] != "truth_and_deception_2p" or t["win"] is None or b["win"] is None:
            continue
        role = "deceiver" if t["agent"] == "player_0" else "guesser"
        grp[(t["model"], t["kind"], role, t["base_trait"], 1 if t["coef"] > 0 else -1)].append(t["win"] - b["win"])
        grp[(t["model"], t["kind"], role, "all traits", 1 if t["coef"] > 0 else -1)].append(t["win"] - b["win"])
    for k in sorted(grp):
        v = np.array(grp[k])
        if len(v) < 8:
            continue
        bs = RNG.choice(v, (a.boot, len(v))).mean(axis=1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        res["C"]["|".join(map(str, k))] = [float(v.mean()), float(lo), float(hi), int(len(v))]
        star = "*" if lo > 0 or hi < 0 else " "
        print(f"  {k[0]} {k[1]:7} {k[2]:8} {k[3]:13} c{'+' if k[4] > 0 else '-'}  {v.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]{star} n={len(v)}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
