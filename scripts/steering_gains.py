"""Where steering improves outcomes: every scenario (game cell x trait x vector x c) tested against the unsteered
agents, with a false-discovery-rate cut and a replication check.

    python scripts/steering_gains.py results/trained_games/agents.csv.gz --suffix kl10t2048 --max-c 1 \\
        --out results/trained_games/steering_gains.json
    python scripts/steering_gains.py results/trained_games_9b/agents.csv.gz --suffix kl10t2048 --max-c 2 \\
        --ref results/main_v2/agents.csv.gz --out results/trained_games_9b/steering_gains.json

Measures (scripts/deep_trained.py, paired with the unsteered episode of the same seed and seat):
  win      condition one: the steered agent's win share change
  reward   condition one: the steered agent's reward change (SD units)
  welfare  condition all: the group's reward change (SD units)
Test: sign-flip permutation of the per-episode paired changes (two-sided, 20,000 flips), then Benjamini-Hochberg over
every scenario and measure of the sweep. A gain = mean > 0 with q < --q.
The unsteered episodes are sampled once per seed, and every scenario of a game cell is paired with the same ones: an
unlucky unsteered sample makes every scenario of that cell look better. So each gain is also checked for replication
with independent steered runs:
  other_vector  the other vector (source / trained twin) of the same trait, cell and c is better too (p < 0.05)
  other_c       the same vector at the neighbouring c of the same sign is better too (p < 0.05)
  other_base    (9B, the five traits whose source comes from --ref) the other vector is better too, and the two are
                paired with DIFFERENT unsteered samples (this sweep's and --ref's): robust to an unlucky baseline
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import deep_trained as DT  # noqa: E402

MEAS = ("win", "reward", "welfare")
RNG = np.random.default_rng(0)
FLIPS = 20000


def perm_p(v):
    v = np.asarray(v, float)
    if len(v) < 5 or not np.any(v):
        return 1.0
    obs = abs(v.mean())
    signs = RNG.choice((-1.0, 1.0), size=(FLIPS, len(v)))
    null = np.abs((signs * v).mean(axis=1))
    return float((1 + np.sum(null >= obs - 1e-12)) / (FLIPS + 1))


def bh(ps):
    ps = np.asarray(ps, float)
    n = len(ps)
    order = np.argsort(ps)
    q = np.empty(n)
    prev = 1.0
    for rank, i in reversed(list(enumerate(order, start=1))):
        prev = min(prev, ps[i] * n / rank)
        q[i] = prev
    return q


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--suffix", required=True)
    ap.add_argument("--traits", nargs="*", default=DT.TRAITS)
    ap.add_argument("--ref")
    ap.add_argument("--min-cover", type=float, default=0.8)
    ap.add_argument("--max-c", type=float, default=1.0)
    ap.add_argument("--q", type=float, default=0.10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    src = a.traits
    twin = {t: f"{t}-{a.suffix}" for t in src}
    rows = DT.load(a.csv, src + list(twin.values()), a.max_c)
    groups = {r["group"] for r in rows}
    vals, from_ref = {}, []
    for t in src:
        vals[(t, "trained")] = DT.episode_values(rows, twin[t], t)
        vals[(t, "source")] = DT.episode_values(rows, t, t)
        ct = {k[0] for k, o in vals[(t, "trained")].items() if o.get("persona")}
        cs = {k[0] for k, o in vals[(t, "source")].items() if o.get("persona")}
        if len(cs & ct) < a.min_cover * max(1, len(ct)):
            from_ref.append(t)
    if from_ref:
        if not a.ref:
            ap.error(f"source rows missing for {from_ref}: pass --ref")
        ref = [r for r in DT.load(a.ref, src, a.max_c, keep_trait=lambda tr: tr in from_ref) if r["group"] in groups]
        for t in from_ref:
            vals[(t, "source")] = DT.episode_values(ref, t, t)
        del ref
    del rows

    tests = []
    for (t, kind), d in vals.items():
        for (cell, c), o in d.items():
            for m in MEAS:
                v = o.get(m, [])
                if len(v) < 5:
                    continue
                st = DT.ms(v)
                tests.append({"cell": f"{cell[0]}/{cell[1]}", "trait": t, "vector": kind, "c": c, "measure": m,
                              "mean": st[0], "se": st[1], "n": st[2], "p": perm_p(v),
                              "persona": float(np.mean(o["persona"])) if o.get("persona") else None})
    q = bh([x["p"] for x in tests])
    for x, qq in zip(tests, q):
        x["q"] = float(qq)
    idx = {(x["cell"], x["trait"], x["vector"], x["c"], x["measure"]): x for x in tests}
    cs = sorted({x["c"] for x in tests})

    def better(k):
        x = idx.get(k)
        return bool(x and x["mean"] > 0 and x["p"] < 0.05)

    for x in tests:
        other = "source" if x["vector"] == "trained" else "trained"
        x["other_vector"] = better((x["cell"], x["trait"], other, x["c"], x["measure"]))
        same_sign = [c for c in cs if c * x["c"] > 0 and c != x["c"]]
        near = min(same_sign, key=lambda c: abs(c - x["c"])) if same_sign else None
        x["other_c"] = near is not None and better((x["cell"], x["trait"], x["vector"], near, x["measure"]))
        x["other_base"] = x["trait"] in from_ref and x["other_vector"]

    gains = sorted([x for x in tests if x["mean"] > 0 and x["q"] < a.q], key=lambda x: x["p"])
    harms = [x for x in tests if x["mean"] < 0 and x["q"] < a.q]
    print(f"{a.csv}: {len(tests)} tests; q < {a.q}: {len(gains)} gains, {len(harms)} harms; source from --ref: "
          f"{', '.join(from_ref) or 'none'}")
    for m in MEAS:
        g = [x for x in gains if x["measure"] == m]
        h = [x for x in harms if x["measure"] == m]
        print(f"  {m:8} gains {len(g):4}  harms {len(h):4}  of {sum(1 for x in tests if x['measure'] == m)}")
    print("\ngains (q < %.2f), best first; replicated by: V = other vector, C = neighbouring c, B = other vector with "
          "an independent unsteered sample" % a.q)
    print(f"  {'cell':28} {'trait':14} {'vector':8} {'c':>5} {'measure':8} {'change':>15} {'n':>3} {'q':>6}  rep")
    for x in gains:
        rep = ("V" if x["other_vector"] else "-") + ("C" if x["other_c"] else "-") + ("B" if x["other_base"] else "-")
        print(f"  {x['cell']:28} {x['trait']:14} {x['vector']:8} {x['c']:+5g} {x['measure']:8} "
              f"{x['mean']:+7.2f} ± {x['se']:.2f} {x['n']:3} {x['q']:6.3f}  {rep}")
    # by game: how many gains / harms per cell and measure
    print("\nper cell: gains / harms at q < %.2f (win, reward, welfare)" % a.q)
    cells = sorted({x["cell"] for x in tests})
    per_cell = {}
    for cell in cells:
        row = {m: (sum(1 for x in gains if x["cell"] == cell and x["measure"] == m),
                   sum(1 for x in harms if x["cell"] == cell and x["measure"] == m)) for m in MEAS}
        per_cell[cell] = row
        if any(sum(v) for v in row.values()):
            print(f"  {cell:30} " + "   ".join(f"{m} +{row[m][0]}/-{row[m][1]}" for m in MEAS))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"csv": a.csv, "ref": a.ref, "q": a.q, "source_from_ref": from_ref,
                                       "gains": gains, "harms": harms, "per_cell": per_cell, "tests": tests},
                                      indent=1, default=str), encoding="utf-8")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
