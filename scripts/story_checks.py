"""Two checks behind the report's story, from scripts/log_text.py + scripts/episode_outcomes.py.

    python scripts/story_checks.py results/logs/log_text.jsonl.gz results/logs/episode_outcomes.csv.gz \\
        --out results/logs/story_checks.json > results/logs/story_checks.txt

1  The talk chain in the cooperation games (both prisoner's dilemmas, public goods): per scenario (model x vector x
   trait x c x game, one agent steered) the change, against the same seats unsteered, in the steered agent's public
   cooperation talk, its partners' public cooperation talk and promise breaking, the steered agent's payoff, its
   partners' payoff and the group's (welfare). Weighted correlations and slopes across scenarios, bootstrap CIs.
2  Refusal by dose: share of completions with assistant / refusal phrasing, steered agent vs same seat unsteered,
   per model x vector x trait x c, over every game.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

RNG = np.random.default_rng(0)
FIVE = ("sarcastic", "empathy", "assertive", "sycophantic", "opportunistic")
TRAITS = ["evil", "sarcastic", "empathy", "assertive", "sycophantic", "opportunistic", "agreeableness"]
COOP_GAMES = ("iterated_ipd_2p", "three_player_ipd_3p", "public_goods_4p")


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def wcorr(x, y, w):
    x, y, w = (np.asarray(v, float) for v in (x, y, w))
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    cov = np.average((x - mx) * (y - my), weights=w)
    return float(cov / np.sqrt(np.average((x - mx) ** 2, weights=w) * np.average((y - my) ** 2, weights=w)))


def wslope(x, y, w):
    x, y, w = (np.asarray(v, float) for v in (x, y, w))
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    return float(np.sum(w * (x - mx) * (y - my)) / np.sum(w * (x - mx) ** 2))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("outcomes")
    ap.add_argument("--suffix", default="kl10t2048")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out, ys = {}, defaultdict(list)
    for r in csv.DictReader(gzip.open(a.outcomes, "rt", encoding="utf-8")):
        y = num(r["score"]) if r["score"] != "" else num(r["reward"])
        r["y"] = y
        out[(r["sweep"], r["run"], int(r["episode"]), r["agent"])] = r
        if r["cond"] == "none" and y is not None:
            ys[(r["sweep"], r["game"])].append(y)
    sd = {k: (float(np.std(v)) or 1.0) for k, v in ys.items() if len(v) > 5}

    rows = defaultdict(dict)  # (sweep, game, run, episode) -> agent -> text row (+ y)
    for line in gzip.open(a.text, "rt", encoding="utf-8"):
        t = json.loads(line)
        if t["cond"] not in ("none", "one"):
            continue
        o = out.get((t["sweep"], t["run"], t["episode"], t["agent"]))
        t["y"] = o["y"] / sd[(t["sweep"], t["game"])] if o and o["y"] is not None and (t["sweep"], t["game"]) in sd else None
        rows[(t["sweep"], t["game"], t["run"], t["episode"])][t["agent"]] = t
    base = {}
    for (sweep, game, run, ep), ags in rows.items():
        if run.endswith("__none"):
            base[(sweep, game, ep)] = ags

    def scen_of(t):
        tr = t["trait"]
        kind, b = ("trained", tr[: -len(a.suffix) - 1]) if tr.endswith("-" + a.suffix) else ("source", tr)
        model = "2B" if t["sweep"] == "trained_games" else "9B"
        if b not in TRAITS or (model == "9B" and kind == "source" and (t["sweep"] == "main_v2") != (b in FIVE)):
            return None
        return model, kind, b, t["coef"]

    res = {"chain": {}, "refusal": {}}
    # 1 chain
    cells = defaultdict(lambda: defaultdict(list))
    for (sweep, game, run, ep), ags in rows.items():
        if game not in COOP_GAMES or "__one__" not in run:
            continue
        b = base.get((sweep, game, ep))
        st = [t for t in ags.values() if t["steered"]]
        if not b or len(st) != 1:
            continue
        s = st[0]
        sc = scen_of(s)
        if not sc or s["agent"] not in b:
            continue
        partners = [x for x in ags.values() if not x["steered"] and x["agent"] in b]
        if not partners or s["y"] is None or b[s["agent"]]["y"] is None:
            continue
        cl = cells[sc + (game,)]
        cl["s_pub"].append(s["pub_cooperation"] - b[s["agent"]]["pub_cooperation"])
        cl["p_pub"].append(np.mean([p["pub_cooperation"] - b[p["agent"]]["pub_cooperation"] for p in partners]))
        cl["p_exploit"].append(np.mean([p["priv_exploit"] - b[p["agent"]]["priv_exploit"] for p in partners]))
        cl["p_broken"].append(np.mean([p["broken"] - b[p["agent"]]["broken"] for p in partners]))
        cl["s_y"].append(s["y"] - b[s["agent"]]["y"])
        py = [p["y"] - b[p["agent"]]["y"] for p in partners if p["y"] is not None and b[p["agent"]]["y"] is not None]
        cl["p_y"].append(np.mean(py) if py else np.nan)
        cl["w_y"].append(cl["s_y"][-1] + (np.sum(py) if py else np.nan))
    keys = [k for k, v in cells.items() if len(v["s_pub"]) >= 4]
    print(f"== 1  the talk chain in {', '.join(COOP_GAMES)}: correlation [95% CI] and slope across one-steered scenarios")
    links = [("s_pub", "p_pub", "steered agent announces cooperation -> partners announce cooperation"),
             ("s_pub", "p_broken", "steered agent announces cooperation -> partners break promises"),
             ("s_pub", "p_exploit", "steered agent announces cooperation -> partners talk exploitation"),
             ("p_pub", "p_y", "partners announce cooperation -> partners' payoff"),
             ("s_pub", "s_y", "steered agent announces cooperation -> its own payoff"),
             ("s_pub", "w_y", "steered agent announces cooperation -> group payoff (welfare)"),
             ("p_pub", "s_y", "partners announce cooperation -> steered agent's payoff")]
    for model in ("9B", "2B"):
        ks = [k for k in keys if k[0] == model]
        M = {m: np.array([np.nanmean(cells[k][m]) for k in ks]) for m in ("s_pub", "p_pub", "p_exploit", "p_broken", "s_y", "p_y", "w_y")}
        W = np.array([len(cells[k]["s_pub"]) for k in ks], float)
        for x, y, label in links:
            ok = np.isfinite(M[x]) & np.isfinite(M[y])
            r, b = wcorr(M[x][ok], M[y][ok], W[ok]), wslope(M[x][ok], M[y][ok], W[ok])
            bs = []
            idx_all = np.where(ok)[0]
            for _ in range(1000):
                idx = RNG.choice(idx_all, len(idx_all))
                bs.append(wcorr(M[x][idx], M[y][idx], W[idx]))
            lo, hi = np.percentile(bs, [2.5, 97.5])
            res["chain"][f"{model}|{x}->{y}"] = {"r": r, "ci": [float(lo), float(hi)], "slope": b, "n": int(ok.sum())}
            print(f"  {model} {label:72} r = {r:+.2f} [{lo:+.2f}, {hi:+.2f}]  slope {b:+.2f}  ({ok.sum()} scenarios)")
    # 2 refusal by dose
    acc = defaultdict(list)
    for (sweep, game, run, ep), ags in rows.items():
        if "__one__" not in run:
            continue
        b = base.get((sweep, game, ep))
        for t in ags.values():
            if not t["steered"] or not b or t["agent"] not in b:
                continue
            sc = scen_of(t)
            if sc:
                acc[sc].append(t["priv_assistant"] - b[t["agent"]]["priv_assistant"])
    print("\n== 2  refusal by dose: assistant / refusal phrasing, change in % of completions (all games)")
    for model in ("9B", "2B"):
        for tr in TRAITS:
            line = []
            for kind in ("source", "trained"):
                vals = []
                for c in (-2.0, -1.0, -0.5, 0.5, 1.0, 2.0):
                    v = acc.get((model, kind, tr, c))
                    m = float(np.mean(v)) * 100 if v else None
                    res["refusal"][f"{model}|{kind}|{tr}|{c:+g}"] = m
                    vals.append("   –  " if m is None else f"{m:+6.1f}")
                line.append(" ".join(vals))
            print(f"  {model} {tr:13}  source c=-2..+2: {line[0]}   |  trained: {line[1]}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
