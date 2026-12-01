"""Outcomes per (run, episode, agent) from the episode summaries, for joining with scripts/log_text.py.

    python scripts/episode_outcomes.py <logging_dir>/<sweep>/<group> ... --jobs 8 | gzip > episode_outcomes.csv.gz

Same runs as log_text.py (text obs; conditions none, one, all_random; main_v2 only its unsteered runs and the five
source traits), every episode. Columns: sweep, game, run, cond, trait, coef, episode, agent, steered, reward
(final_rewards), score (game_scores, empty when the game has none), invalid (this agent's invalid_move in close_info),
role, team, win (1/k for a k-way tie on reward; empty when every agent has the same reward), n_agents.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

FIVE = ("sarcastic", "empathy", "assertive", "sycophantic", "opportunistic")
COLS = ["sweep", "game", "run", "cond", "trait", "coef", "episode", "agent", "steered", "reward", "score", "invalid",
        "role", "team", "win", "n_agents"]


def run_meta(name):
    parts = name.split("__")
    obs = "text"
    if parts[-1].startswith("obs-"):
        obs = parts.pop()[4:]
    cond = parts[1] if len(parts) > 1 else "none"
    trait, coef = "", 0.0
    if len(parts) > 2:
        trait, c = parts[2].rsplit("_x", 1)
        coef = float(c)
    return cond, trait, coef, obs


def episode(args):
    sweep, game, run, f = args
    try:
        s = json.loads(f.read_text(encoding="utf-8"))
    except Exception:
        return []
    rew = s.get("final_rewards") or s.get("total_rewards") or {}
    if not rew:
        return []
    sc = s.get("game_scores") or {}
    close = ((s.get("final_info") or {}).get("close_info")) or {}
    top = max(rew.values())
    winners = [a for a, v in rew.items() if v == top]
    alleq = len(set(rew.values())) == 1
    cond, trait, coef, _ = run_meta(run)
    ep = int(f.name.split("_")[1].split(".")[0])
    rows = []
    for a, v in rew.items():
        ci = close.get(a.split("_")[-1]) or {}
        rows.append([sweep, game, run, cond, trait, coef, ep, a, a in (s.get("steered") or {}), v, sc.get(a, ""),
                     int(bool(ci.get("invalid_move"))) if ci else "", (s.get("player_roles") or {}).get(a, ""),
                     (s.get("teams") or {}).get(a, ""), "" if alleq else (1 / len(winners) if a in winners else 0.0),
                     len(rew)])
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("group_dirs", nargs="+")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args(argv)
    tasks = []
    for g in map(Path, a.group_dirs):
        sweep = g.parent.name
        for run in sorted(p for p in g.iterdir() if p.is_dir()):
            cond, trait, _, obs = run_meta(run.name)
            if obs != "text" or cond not in ("none", "one", "all_random"):
                continue
            if sweep == "main_v2" and (cond == "all_random" or (cond == "one" and trait not in FIVE)):
                continue
            tasks += [(sweep, g.name, run.name, f) for f in run.glob("episode_*.summary.json")]
    print(f"{len(tasks)} episodes", file=sys.stderr)
    w = csv.writer(sys.stdout)
    w.writerow(COLS)
    with Pool(a.jobs) as pool:
        for rows in pool.imap_unordered(episode, tasks, chunksize=32):
            w.writerows(rows)


if __name__ == "__main__":
    main()
