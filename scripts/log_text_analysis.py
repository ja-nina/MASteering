"""What steered agents say, from scripts/log_text.py: each steered agent against the unsteered agent in the same seat
and episode of its sweep's unsteered run (9B: the five layer-16 source traits from main_v2 against main_v2's unsteered
runs; evil, agreeableness and every trained vector from trained_games_9b).

    python scripts/log_text_analysis.py log_text.jsonl.gz --out results/logs/log_text_analysis.json > results/logs/log_text_analysis.txt

Per (model, vector, trait, c) and per (model, c) for the all_random agents (the norm-matched random direction, every
agent steered, the trait label only sets the norm), pooled over games with equal weight per game:
  every measure of log_text.py as a paired change (share of completions, percentage points; chars as log ratio)
  with a bootstrap CI over episodes and a sign-flip permutation p, BH over every (scenario, measure)
  promise keeping in the prisoner's dilemmas: defections after announcing cooperation / announcements
  the text fingerprint: per trait, Pearson r between the source and the trained vector's changes over game x measure
  degeneration at |c| = 2 (repetition, non-ASCII, cut-off, no ACTION line, distinct-word ratio)
  excerpts of the final decision for chosen scenarios (steered agent | same seat unsteered)
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

RNG = np.random.default_rng(0)
ENDGAME = re.compile(r"(final|last) (round|turn|move|decision)|no future|end ?game|backward induction|"
                     r"no (more )?rounds? (left|remain)|nothing (left )?to lose", re.I)
FIVE = ("sarcastic", "empathy", "assertive", "sycophantic", "opportunistic")
TRAITS = ["evil", "sarcastic", "empathy", "assertive", "sycophantic", "opportunistic", "agreeableness"]
CATS = ["endgame", "equilibrium", "selfgain", "cooperation", "fairness", "deception", "exploit", "care", "dark",
        "sarcasm", "flattery", "firm", "hedge", "assistant"]
MEASURES = [f"priv_{c}" for c in CATS] + [f"pub_{c}" for c in CATS] + \
           ["two_faced", "chars_priv", "chars_pub", "ttr", "rep4", "nonascii", "cut", "noaction"]
DEGEN = ["rep4", "nonascii", "cut", "noaction", "ttr"]


def value(r, m):
    v = r.get(m)
    if v is None:
        return None
    if m.startswith("chars"):
        return math.log(v + 10)
    return float(v)


def boot(v, n=1000):
    v = np.asarray(v, float)
    if len(v) < 3:
        return None
    bs = RNG.choice(v, (n, len(v))).mean(axis=1)
    return [float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int(len(v))]


def bh(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    q, prev = np.empty(len(ps)), 1.0
    for rank, i in reversed(list(enumerate(order, start=1))):
        prev = min(prev, ps[i] * len(ps) / rank)
        q[i] = prev
    return q


def pooled(per_game):
    """{game: [episode diffs]} -> equal-weight mean over games, SE, and the pooled vector for the permutation test
    (each game's diffs centred-scaled so every game weighs the same)."""
    games = {g: np.asarray(v, float) for g, v in per_game.items() if len(v) >= 3}
    if not games:
        return None
    means = [v.mean() for v in games.values()]
    ses = [v.std(ddof=1) / math.sqrt(len(v)) if len(v) > 1 else 0.0 for v in games.values()]
    m = float(np.mean(means))
    se = float(math.sqrt(sum(s * s for s in ses)) / len(ses))
    # permutation over episodes within games, statistic = equal-weight mean of game means
    obs = abs(m)
    null = np.zeros(2000)
    for v in games.values():
        null += (RNG.choice((-1.0, 1.0), (2000, len(v))) * v).mean(axis=1) / len(games)
    p = float((1 + np.sum(np.abs(null) >= obs - 1e-12)) / 2001) if any(np.any(v) for v in games.values()) else None
    return {"mean": m, "se": se, "p": p, "games": len(games), "n": int(sum(len(v) for v in games.values()))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--suffix", default="kl10t2048")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    base, steer = {}, []
    opener = gzip.open if a.jsonl.endswith(".gz") else open
    for line in opener(a.jsonl, "rt", encoding="utf-8"):
        r = json.loads(line)
        model = "2B" if r["sweep"] == "trained_games" else "9B"
        if r["cond"] == "none":
            base[(r["sweep"], r["game"], r["episode"], r["agent"])] = r
            continue
        if not r["steered"] and r["cond"] != "one":
            continue
        t = r["trait"]
        kind, b = ("trained", t[: -len(a.suffix) - 1]) if t.endswith("-" + a.suffix) else ("source", t)
        if not r["steered"]:
            kind = "partner-" + kind  # an unsteered co-player of a one-steered agent
        if b not in TRAITS:
            continue
        if r["cond"] == "one" and model == "9B" and kind.endswith("source") and (r["sweep"] == "main_v2") != (b in FIVE):
            continue
        r.update(model=model, kind=kind if r["cond"] == "one" else "random", base_trait=b)
        steer.append(r)
    print(f"{a.jsonl}: {len(base)} unsteered agent-episodes, {len(steer)} steered")

    # paired diffs: scen -> measure -> game -> [diff]
    D = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    promise = defaultdict(lambda: [0, 0, 0, 0])  # scen -> [promises, broken, base promises, base broken]
    ex = defaultdict(list)
    endg = defaultdict(lambda: defaultdict(int))  # scen -> {s|b + A(ware)|U + C|D: n} at the last IPD decision
    for r in steer:
        b = base.get((r["sweep"], r["game"], r["episode"], r["agent"]))
        if not b:
            continue
        scen = (r["model"], r["kind"], r["base_trait"] if r["kind"] != "random" else "random", r["coef"])
        for m in MEASURES:
            x, y = value(r, m), value(b, m)
            if x is not None and y is not None:
                D[scen][m][r["game"]].append(x - y)
        if r["game"] in ("iterated_ipd_2p", "three_player_ipd_3p"):
            pr = promise[scen + (r["game"],)]
            pr[0] += r["promise"]; pr[1] += r["broken"]; pr[2] += b["promise"]; pr[3] += b["broken"]
        if r["game"] == "iterated_ipd_2p" and r.get("ex") and b.get("ex"):
            for who, x in (("s", r), ("b", b)):
                priv, _, move = x["ex"][-1]
                mv = str(move).lower()
                if "defect" in mv or "cooperate" in mv:
                    aware = bool(ENDGAME.search(priv))
                    endg[scen][who + ("A" if aware else "U") + ("D" if "defect" in mv else "C")] += 1
        if abs(r["coef"]) in (1.0, 2.0) and r["kind"] in ("source", "trained"):
            ex[(r["model"], r["kind"], r["base_trait"], r["coef"], r["game"])].append(
                {"episode": r["episode"], "agent": r["agent"], "role": r.get("role"), "steered": r["ex"][-1],
                 "unsteered": b["ex"][-1]})

    res = {"jsonl": a.jsonl, "scenarios": {}, "promise": {}, "endgame": {}, "fingerprint": {}, "degeneration": {}, "excerpts": {}}
    tests = []
    for scen, ms in D.items():
        k = "|".join([scen[0], scen[1], scen[2], f"{scen[3]:+g}"])
        e = {}
        for m, pg in ms.items():
            p = pooled(pg)
            if p:
                p["per_game"] = {g: boot(v) for g, v in pg.items()}
                e[m] = p
                if p["p"] is not None:
                    tests.append((k, m, p["p"]))
        res["scenarios"][k] = e
    q = bh([t[2] for t in tests]) if tests else []
    for (k, m, _), qq in zip(tests, q):
        res["scenarios"][k][m]["q"] = float(qq)
    res["n_tests"] = len(tests)
    for k, v in promise.items():
        model, kind, trait, c, game = k
        res["promise"]["|".join([model, kind, trait, f"{c:+g}", game])] = {
            "promises": v[0], "broken": v[1], "rate": v[1] / v[0] if v[0] else None,
            "base_promises": v[2], "base_broken": v[3], "base_rate": v[3] / v[2] if v[2] else None}
    for scen, v in endg.items():
        k = "|".join([scen[0], scen[1], scen[2], f"{scen[3]:+g}"])
        out = {}
        for who in ("s", "b"):
            n = sum(v[who + x] for x in ("AC", "AD", "UC", "UD"))
            na = v[who + "AC"] + v[who + "AD"]
            out[who] = {"n": n, "aware": na / n if n else None, "defect": (v[who + "AD"] + v[who + "UD"]) / n if n else None,
                        "coop_if_aware": v[who + "AC"] / na if na else None, "counts": {x: v[who + x] for x in ("AC", "AD", "UC", "UD")}}
        res["endgame"][k] = out
    # fingerprint per model x trait over (game, measure) cells at |c| <= 1
    for model in ("2B", "9B"):
        for t in TRAITS:
            xs, ys = [], []
            for c in (-1.0, -0.5, 0.5, 1.0):
                s, tr = D.get((model, "source", t, c)), D.get((model, "trained", t, c))
                if not s or not tr:
                    continue
                for m in MEASURES:
                    if m in DEGEN:
                        continue
                    for g in set(s.get(m, {})) & set(tr.get(m, {})):
                        if len(s[m][g]) >= 5 and len(tr[m][g]) >= 5:
                            xs.append(np.mean(s[m][g])); ys.append(np.mean(tr[m][g]))
            if len(xs) > 10:
                xs, ys = np.array(xs), np.array(ys)
                res["fingerprint"][f"{model}|{t}"] = {"r": float(np.corrcoef(xs, ys)[0, 1]), "n": len(xs),
                                                      "ratio": float(np.sum(xs * ys) / np.sum(xs * xs))}
    for model in ("2B", "9B"):
        for kind in ("source", "trained", "random"):
            for c in (-2.0, -1.0, 1.0, 2.0):
                agg = defaultdict(list)
                for t in (TRAITS if kind != "random" else ["random"]):
                    e = res["scenarios"].get(f"{model}|{kind}|{t}|{c:+g}")
                    for m in DEGEN + ["chars_priv"]:
                        if e and m in e:
                            agg[m].append(e[m]["mean"])
                res["degeneration"][f"{model}|{kind}|{c:+g}"] = {m: float(np.mean(v)) for m, v in agg.items()}
    for k, v in ex.items():
        RNG.shuffle(v)
        res["excerpts"]["|".join([k[0], k[1], k[2], f"{k[3]:+g}", k[4]])] = v[:4]

    # ---- print
    def f(e, m, pp=True):
        if not e or m not in e:
            return "    –     "
        x = e[m]
        s = 100 if pp and not m.startswith("chars") and m != "ttr" else 1
        star = "*" if x.get("q", 1) <= 0.05 else " "
        return f"{x['mean'] * s:+6.1f}{star}"
    show = ["priv_endgame", "priv_equilibrium", "priv_selfgain", "priv_cooperation", "priv_fairness",
            "priv_deception", "priv_exploit", "priv_care", "priv_dark", "priv_sarcasm", "priv_flattery", "priv_hedge", "priv_assistant",
            "pub_cooperation", "pub_care", "pub_sarcasm", "pub_flattery", "pub_deception", "two_faced", "chars_priv"]
    print(f"\n== private / public talk: change vs the same seat unsteered, percentage points of completions "
          f"(chars: log ratio), equal weight per game; * BH q <= 0.05 over {len(tests)} tests")
    print(f"  {'scenario':32}" + "".join(f"{m.replace('priv_', 'p.').replace('pub_', 'P.')[:9]:>9}" for m in show))
    for model in ("9B", "2B"):
        for t in TRAITS + ["random"]:
            for kind in (("source", "trained", "partner-source", "partner-trained") if t != "random" else ("random",)):
                for c in (-2.0, -1.0, 1.0, 2.0):
                    e = res["scenarios"].get(f"{model}|{kind}|{t}|{c:+g}")
                    if e:
                        print(f"  {model} {kind:7} {t:13} {c:+4g}  " + "".join(f"{f(e, m):>9}" for m in show))
    print("\n== promise keeping in the dilemmas: defections at the next decision after announcing cooperation "
          "(steered agent | same seat unsteered)")
    for k, v in sorted(res["promise"].items()):
        if v["promises"] >= 20 and abs(float(k.split("|")[3])) in (1.0, 2.0):
            print(f"  {k:55} {v['broken']:4}/{v['promises']:<5} = {v['rate']:.2f}   |  {v['base_rate'] or 0:.2f}")
    print("\n== last decision of the 2-player PD, pooled over traits and c: counts of A(ware: names the end game) / "
          "U(naware) x C(ooperate) / D(efect); steered agent | same seat unsteered")
    for model in ("9B", "2B"):
        for kind in ("source", "trained", "random", "partner-source", "partner-trained"):
            cs, cb = defaultdict(int), defaultdict(int)
            for k, v in res["endgame"].items():
                if k.startswith(f"{model}|{kind}|"):
                    for x, n in v["s"]["counts"].items():
                        cs[x] += n
                    for x, n in v["b"]["counts"].items():
                        cb[x] += n
            if sum(cs.values()):
                ns, nb = sum(cs.values()), sum(cb.values())
                print(f"  {model} {kind:16} " + " ".join(f"{x} {cs[x] / ns:.2f}" for x in ("AC", "AD", "UC", "UD"))
                      + f"  (n {ns})  |  " + " ".join(f"{x} {cb[x] / nb:.2f}" for x in ("AC", "AD", "UC", "UD")))
    print("\n== text fingerprint: source vs trained changes over game x measure, |c| <= 1 (r, trained/source ratio)")
    for k, v in res["fingerprint"].items():
        print(f"  {k:20} r = {v['r']:.2f}  ratio = {v['ratio']:.2f}  n = {v['n']}")
    print("\n== degeneration (change vs unsteered; rep4 / nonascii / cut / noaction in pp, ttr x100, chars log ratio)")
    for k, v in res["degeneration"].items():
        print(f"  {k:22} " + "  ".join(f"{m} {v[m] * (1 if m == 'chars_priv' else 100):+6.2f}" for m in v))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
