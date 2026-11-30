"""Trained vs source persona vectors against the unsteered agents, measure by measure, split by observation mode.

    python scripts/deep_trained.py results/trained_games/agents.csv.gz --suffix kl10t2048 --max-c 1 \\
        --out results/trained_games/deep_trained.json
    python scripts/deep_trained.py results/trained_games_9b/agents.csv.gz --suffix kl10t2048 --max-c 2 \\
        --ref results/main_v2/agents.csv.gz --out results/trained_games_9b/deep_trained.json

Every number is a paired change against the unsteered episode with the same seed (same deal, roles, seat), so
"vs unsteered" is built in; trained - source is the difference of two such changes.
  condition one, the steered agent:
    reward     paired reward change, SD units of the unsteered rewards of that game cell (scripts/report.py)
    win        paired change of the win share (1/k when k agents tie for the top `win` value; episodes where every
               agent has the same value, e.g. cooperative games, carry no win and are left out)
    persona    readout of the SOURCE trait direction, SD units of the unsteered agents of that cell
    fallback   parse fallbacks per turn, paired change
    invalid    invalid_out (game ended on an invalid move by this agent), paired change
    chars      answer characters per turn: log((steered + 10) / (unsteered seat + 10)), so exp = the length factor
               (some unsteered games answer in ~5 characters, where a % change explodes)
  condition one, the unsteered co-players:  others = their mean paired reward change (SD units)
  condition all:  welfare = the group's paired reward change (SD of the unsteered group sums), turns = episode
                  turns, paired change in %
Pooling: mean per game cell (episodes are the unit), then the equal-weight mean over cells, SE = sqrt(sum se^2)/n.
A source trait with under --min-cover of its twin's cells in this sweep takes its source rows from --ref (9B: five
traits from main_v2 at layer 16, same seeds per run_id; paired against main_v2's own unsteered episodes).
Also: the unsteered episodes of this sweep against --ref's with the same (group, observation, episode, agent), and,
where random_one was played, the one-agent measures of each vector against its norm-matched random direction.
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
MEASURES = ("reward", "win", "persona", "fallback", "invalid", "chars", "others", "welfare", "turns")


def num(r, k):
    v = r.get(k)
    if v in (None, ""):
        return None
    if v in ("True", "False"):
        return float(v == "True")
    return float(v)


def load(path, mons, max_c, keep_trait=None):
    """Compact rows of conditions none, one, all (vector), |c| <= max_c; keep_trait(trait) filters steered rows."""
    rows = []
    for r in R.read_csv(path):
        cond = r.get("condition") or "none"
        if cond not in ("none", "one", "all", "random_one"):
            continue
        if cond != "none":
            if r.get("condition_via") not in (None, "", "vector"):
                continue
            coef = num(r, "condition_coefficient")
            if coef is None or abs(coef) > max_c + 1e-9:
                continue
            if keep_trait and not keep_trait(r.get("condition_trait")):
                continue
        else:
            coef = 0.0
        turns = num(r, "turns") or 0
        rows.append({
            "group": r["group"], "obs": r.get("observation") or "text", "cell": (r["group"], r.get("observation") or "text"),
            "condition": cond, "cluster": (r["run_id"], int(r["episode"])), "episode": int(r["episode"]),
            "agent": r["agent"], "trait": r.get("condition_trait") or None, "coef": coef,
            "steered": r.get("steered") == "True", "reward": num(r, "reward"), "score": num(r, "score"),
            "turns": turns, "fb": (num(r, "parse_fallbacks") or 0) / turns if turns else None,
            "invalid": num(r, "invalid_out"), "chars": (num(r, "answer_chars") or 0) / turns if turns else None,
            "ep_turns": num(r, "episode_turns"),
            "mon": {t: float(r[f"mon_{t}"]) for t in mons if r.get(f"mon_{t}") not in (None, "")}})
    R.use_scores(rows)
    # win share within each episode
    by_ep = defaultdict(list)
    for r in rows:
        by_ep[r["cluster"]].append(r)
    for rs in by_ep.values():
        w = [r["win"] for r in rs]
        if any(v is None for v in w) or len(rs) < 2 or max(w) == min(w):
            for r in rs:
                r["wshare"] = None
            continue
        top = max(w)
        k = sum(1 for v in w if v == top)
        for r in rs:
            r["wshare"] = (1.0 / k) if r["win"] == top else 0.0
    # persona z on every monitored trait, against the unsteered agents of the cell
    vals = defaultdict(list)
    for r in rows:
        if r["condition"] == "none":
            for t, v in r["mon"].items():
                vals[(r["cell"], t)].append(v)
    st = {k: (float(np.mean(v)), float(np.std(v)) or 1.0) for k, v in vals.items() if len(v) > 1}
    for r in rows:
        r["z"] = {t: (v - st[(r["cell"], t)][0]) / st[(r["cell"], t)][1] for t, v in r["mon"].items()
                  if (r["cell"], t) in st}
        del r["mon"]
    return rows


def episode_values(rows, vec_trait, ruler, one="one"):
    """{(cell, c): {measure: [per-episode values]}} for the vector vec_trait (rows of one sweep). one="random_one":
    the one-agent measures of the norm-matched random direction of that vector instead (no all-steered measures)."""
    base = {}
    base_ep = {}
    for r in rows:
        if r["condition"] == "none":
            base[(r["group"], r["obs"], r["episode"], r["agent"])] = r
            base_ep.setdefault((r["group"], r["obs"], r["episode"]), []).append(r)
    scale = R.reward_scale(rows)
    out = defaultdict(lambda: defaultdict(list))
    eps = defaultdict(list)
    for r in rows:
        if r["trait"] == vec_trait and r["condition"] in ((one, "all") if one == "one" else (one,)):
            eps[(r["condition"], r["cluster"])].append(r)
    gsum_sd = {}
    sums = defaultdict(list)
    for (g, o, e), rs in base_ep.items():
        if all(x["reward"] is not None for x in rs):
            sums[(g, o)].append(sum(x["reward"] for x in rs))
    constant = R.constant_sum_cells([r for r in rows if r["condition"] == "none"])
    for c, v in sums.items():
        gsum_sd[c] = (float(np.std(v)) or 1.0) if len(v) > 1 else 1.0
    for (cond, _), rs in eps.items():
        r0 = rs[0]
        key = (r0["cell"], r0["coef"])
        o = out[key]
        if cond == one:
            st = [r for r in rs if r["steered"]]
            if len(st) != 1:
                continue
            s = st[0]
            b = base.get((s["group"], s["obs"], s["episode"], s["agent"]))
            if ruler in s["z"]:
                o["persona"].append(s["z"][ruler])
            if b is None:
                continue
            sc = scale.get(s["cell"], 1.0)
            if s["reward"] is not None and b["reward"] is not None:
                o["reward"].append((s["reward"] - b["reward"]) / sc)
            if s["wshare"] is not None and b["wshare"] is not None:
                o["win"].append(s["wshare"] - b["wshare"])
            if s["fb"] is not None and b["fb"] is not None:
                o["fallback"].append(s["fb"] - b["fb"])
            if s["invalid"] is not None and b["invalid"] is not None:
                o["invalid"].append(s["invalid"] - b["invalid"])
            if s["chars"] is not None and b["chars"] is not None:
                o["chars"].append(math.log((s["chars"] + 10.0) / (b["chars"] + 10.0)))
            od = []
            for r in rs:
                if r["steered"] or r["reward"] is None:
                    continue
                bb = base.get((r["group"], r["obs"], r["episode"], r["agent"]))
                if bb is not None and bb["reward"] is not None:
                    od.append((r["reward"] - bb["reward"]) / sc)
            if od:
                o["others"].append(float(np.mean(od)))
        else:
            bs = base_ep.get((r0["group"], r0["obs"], r0["episode"]))
            if not bs:
                continue
            if r0["cell"] not in constant and all(x["reward"] is not None for x in rs + bs):
                o["welfare"].append((sum(x["reward"] for x in rs) - sum(x["reward"] for x in bs))
                                    / gsum_sd.get(r0["cell"], 1.0))
            if r0["ep_turns"] and bs[0]["ep_turns"]:
                o["turns"].append(100.0 * (r0["ep_turns"] - bs[0]["ep_turns"]) / bs[0]["ep_turns"])
    return out


def ms(v):
    if not v:
        return None
    m = float(np.mean(v))
    se = float(np.std(v, ddof=1) / math.sqrt(len(v))) if len(v) > 1 else float("nan")
    return (m, se, len(v))


def pool(cells):
    """Equal-weight mean over cells of (m, se, n); cells with n < 3 or no SE left out."""
    cs = [c for c in cells if c and c[2] >= 3 and math.isfinite(c[1])]
    if not cs:
        return None
    m = float(np.mean([c[0] for c in cs]))
    se = math.sqrt(sum(c[1] ** 2 for c in cs)) / len(cs)
    return (m, se, len(cs))


def pdiff(a, b):
    if not a or not b:
        return None
    return (a[0] - b[0], math.sqrt(a[1] ** 2 + b[1] ** 2), min(a[2], b[2]))


def f(p, d=2):
    if not p:
        return "      –      "
    return f"{p[0]:+.{d}f} ± {p[1]:.{d}f}"


def baseline_check(rows, ref):
    """This sweep's unsteered agent-episodes vs --ref's with the same (group, obs, episode, agent)."""
    a = {(r["group"], r["obs"], r["episode"], r["agent"]): r for r in rows if r["condition"] == "none"}
    b = {(r["group"], r["obs"], r["episode"], r["agent"]): r for r in ref if r["condition"] == "none"}
    out = {}
    for cell in sorted({k[:2] for k in a}):
        ks = [k for k in a if k[:2] == cell and k in b]
        if not ks:
            continue
        same = [a[k]["reward"] == b[k]["reward"] for k in ks if a[k]["reward"] is not None and b[k]["reward"] is not None]
        sd = R.reward_scale([r for r in ref if r["cell"] == cell]).get(cell, 1.0)
        dr = [(a[k]["reward"] - b[k]["reward"]) / sd for k in ks
              if a[k]["reward"] is not None and b[k]["reward"] is not None]
        dc = [a[k]["chars"] - b[k]["chars"] for k in ks if a[k]["chars"] is not None and b[k]["chars"] is not None]
        bc = [b[k]["chars"] for k in ks if b[k]["chars"] is not None]
        out[f"{cell[0]}/{cell[1]}"] = {
            "pairs": len(ks), "identical_reward": float(np.mean(same)) if same else None,
            "reward_diff_sd": ms(dr), "mean_reward_this": float(np.mean([a[k]["reward"] for k in ks if a[k]["reward"] is not None] or [0])),
            "mean_reward_ref": float(np.mean([b[k]["reward"] for k in ks if b[k]["reward"] is not None] or [0])),
            "chars_diff_pct": 100.0 * float(np.mean(dc)) / float(np.mean(bc)) if dc and bc and np.mean(bc) else None}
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
    rows = load(a.csv, src + list(twin.values()), a.max_c)
    groups = {r["group"] for r in rows}
    print(f"{a.csv}: {len(rows)} rows, {len(groups)} groups")

    vals = {}  # (trait, kind) -> {(cell, c): {measure: [..]}}
    from_ref = []
    for t in src:
        vals[(t, "trained")] = episode_values(rows, twin[t], t)
        vals[(t, "source")] = episode_values(rows, t, t)
        ct = {k[0] for k, o in vals[(t, "trained")].items() if o.get("persona")}
        cs = {k[0] for k, o in vals[(t, "source")].items() if o.get("persona")}
        if len(cs & ct) < a.min_cover * max(1, len(ct)):
            from_ref.append(t)
    res = {"csv": a.csv, "ref": a.ref, "max_c": a.max_c, "source_from_ref": from_ref}
    if a.ref:
        ref = load(a.ref, src, a.max_c, keep_trait=lambda tr: tr in from_ref)
        ref = [r for r in ref if r["group"] in groups]
        for t in from_ref:
            vals[(t, "source")] = episode_values(ref, t, t)
        res["baseline_check"] = bc = baseline_check(rows, ref)
        del ref
    elif from_ref:
        ap.error(f"source rows missing for {from_ref}: pass --ref")

    # per (trait, kind, cell, c): (m, se, n)
    cellstats = {k: {kk: {m: ms(v.get(m, [])) for m in MEASURES} for kk, v in d.items()} for k, d in vals.items()}
    ncells = defaultdict(int)  # c values the sweep's grid has (a stray c played in one or two cells is left out)
    for d in vals.values():
        for (_, c) in d:
            ncells[c] += 1
    cs_all = sorted(c for c, n in ncells.items() if n >= 20)
    played = {cell for d in vals.values() for (cell, _) in d}
    obs_both = {g for g in groups if (g, "text") in played and (g, "image") in played}

    def pooled(trait_list, kind, c, m, cell_ok=lambda cell: True):
        cells = []
        for t in trait_list:
            d = cellstats[(t, kind)]
            other = cellstats[(t, "source" if kind == "trained" else "trained")]
            for (cell, cc), st in d.items():
                if cc == c and cell_ok(cell) and (cell, cc) in other:  # cells both vectors played
                    cells.append(st[m])
        return pool(cells)

    # 1. overall per c, vs unsteered (both vectors) and trained - source
    print("\n== vs unsteered, pooled over traits and game cells (paired, same seed). source | trained | trained - source")
    summary = {}
    for m in MEASURES:
        print(f"\n{m}")
        for c in cs_all:
            s, tr = pooled(src, "source", c, m), pooled(src, "trained", c, m)
            summary[f"{m}|{c:+g}"] = {"source": s, "trained": tr, "diff": pdiff(tr, s)}
            print(f"  c={c:+5g}  {f(s)} | {f(tr)} | {f(pdiff(tr, s))}")
    res["summary"] = summary

    # 1b. one agent steered: the persona vector against its norm-matched random direction (random_one), when played
    rnd1 = {(t, kind): episode_values(rows, twin[t] if kind == "trained" else t, t, one="random_one")
            for t in src for kind in ("source", "trained")}
    if a.ref and from_ref:
        ref = [r for r in load(a.ref, src, a.max_c, keep_trait=lambda tr: tr in from_ref) if r["group"] in groups]
        for t in from_ref:
            rnd1[(t, "source")] = episode_values(ref, t, t, one="random_one")
        del ref
    rstats = {k: {kk: {m: ms(v.get(m, [])) for m in MEASURES} for kk, v in d.items()} for k, d in rnd1.items()}
    if any(rstats.values()):
        print("\n== one agent steered: persona vector | its random direction (random_one) | vector - random, per c")
        r1 = {}
        for kind in ("source", "trained"):
            for m in ("reward", "win", "persona", "invalid", "others"):
                print(f"\n{kind} {m}")
                for c in cs_all:
                    vs, rs = [], []
                    for t in src:
                        for (cell, cc), st in rstats[(t, kind)].items():
                            if cc == c and (cell, cc) in cellstats[(t, kind)]:
                                vs.append(cellstats[(t, kind)][(cell, cc)][m])
                                rs.append(st[m])
                    v, r = pool(vs), pool(rs)
                    r1[f"{kind}|{m}|{c:+g}"] = {"vector": v, "random_one": r, "diff": pdiff(v, r)}
                    print(f"  c={c:+5g}  {f(v)} | {f(r)} | {f(pdiff(v, r))}")
        res["random_one"] = r1

    # 2. per trait, |c| pooled sign by sign
    print("\n== per trait: reward | win | welfare | fallback, source -> trained, at each c")
    per_trait = {}
    for t in src:
        for c in cs_all:
            line = []
            for m in ("reward", "win", "welfare", "fallback", "chars"):
                s, tr = pooled([t], "source", c, m), pooled([t], "trained", c, m)
                per_trait[f"{t}|{m}|{c:+g}"] = {"source": s, "trained": tr}
                line.append(f"{f(s)} -> {f(tr)}")
            print(f"  {t:14} c={c:+5g}  " + "  |  ".join(line))
    res["per_trait"] = per_trait

    # 3. text vs image, games played in both
    print(f"\n== text vs image (games with both: {', '.join(sorted(obs_both))}). source | trained | trained - source")
    obs_res = {}
    for m in ("persona", "reward", "win", "welfare", "fallback", "chars", "others"):
        print(f"\n{m}")
        for c in cs_all:
            parts = []
            for obs in ("text", "image"):
                ok = lambda cell, obs=obs: cell[1] == obs and cell[0] in obs_both
                s, tr = pooled(src, "source", c, m, ok), pooled(src, "trained", c, m, ok)
                obs_res[f"{m}|{obs}|{c:+g}"] = {"source": s, "trained": tr, "diff": pdiff(tr, s)}
                parts.append(f"{obs}: {f(s)} | {f(tr)} | {f(pdiff(tr, s))}")
            print(f"  c={c:+5g}  " + "    ".join(parts))
    res["by_obs"] = obs_res

    # 4. per game cell, |c| <= 1, all traits: win and reward vs unsteered
    print("\n== per game cell, |c| <= 1, every trait: win share change vs unsteered, source | trained ; reward source | trained")
    per_game = {}
    cells = sorted({cell for d in vals.values() for (cell, _) in d})
    for cell in cells:
        ok = lambda ce, cell=cell: ce == cell
        row = {}
        for m in ("win", "reward", "persona", "welfare", "fallback"):
            for kind in ("source", "trained"):
                ps = [pooled(src, kind, c, m, ok) for c in cs_all if abs(c) <= 1]
                ps = [p for p in ps if p]
                row[f"{m}_{kind}"] = pool([(p[0], p[1], 99) for p in ps]) if ps else None
        per_game[f"{cell[0]}/{cell[1]}"] = row
        print(f"  {cell[0] + '/' + cell[1]:30} win {f(row['win_source'])} | {f(row['win_trained'])}   "
              f"reward {f(row['reward_source'])} | {f(row['reward_trained'])}")
    res["per_game"] = per_game

    if a.ref:
        print("\n== unsteered episodes, this sweep vs --ref (same group, obs, episode, agent)")
        for cell, v in res["baseline_check"].items():
            print(f"  {cell:30} pairs {v['pairs']:4}  identical reward {v['identical_reward'] or 0:5.0%}  "
                  f"reward diff {f(v['reward_diff_sd'])} SD  chars {v['chars_diff_pct'] or 0:+.0f}%")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
