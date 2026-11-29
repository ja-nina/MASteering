"""Round-by-round moves of the iterated prisoner's dilemma (TextArena IteratedPrisonersDilemma-v0, 2 players, 10
rounds) from the episode logs: one CSV row per (run, episode, agent) with its 10 moves (C / D / - not played).

    python scripts/ipd_rounds.py <logging_dir>/trained_games_9b/iterated_ipd_2p ... --jobs 8 > ipd_rounds.csv

Cheap: the last prompt of an episode carries every earlier round's result ("Round k results: Both players
cooperated." ...), so only the tail of each episode_N.jsonl is read (its last two lines also hold the final
round's two decisions), plus episode_N.summary.json for the steered agents and the scores.
Columns: sweep, run_id, condition, trait, coef, obs, episode, agent, steered, moves, score.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path

ROUND = re.compile(r"Round (\d+) results:\n([^\n]*)")
TAIL = 600_000


def move(text: str | None) -> str:
    t = (text or "").lower()
    c, d = "cooperate" in t, "defect" in t
    return "C" if c and not d else "D" if d and not c else "-"


def parse_result(line: str) -> tuple[str, str]:
    s = line.lower()
    if s.startswith("both players cooperated"):
        return "C", "C"
    if s.startswith("both players defected"):
        return "D", "D"
    m = re.match(r"player 0 (cooperated|defected), player 1 (cooperated|defected)", s)
    if m:
        return ("C" if m.group(1) == "cooperated" else "D"), ("C" if m.group(2) == "cooperated" else "D")
    return "-", "-"


def run_meta(run_id: str):
    parts = run_id.split("__")
    obs = "text"
    if parts[-1].startswith("obs-"):
        obs = parts.pop()[4:]
    cond = parts[1] if len(parts) > 1 else "none"
    trait, coef = None, 0.0
    if len(parts) > 2:
        trait, c = parts[2].rsplit("_x", 1)
        coef = float(c)
    return cond, trait, coef, obs


def episode(args):
    sweep, run_dir, summary = args
    out = []
    try:
        s = json.loads(summary.read_text(encoding="utf-8"))
        log = summary.with_name(summary.name.replace(".summary.json", ".jsonl"))
        with open(log, "rb") as f:
            f.seek(0, 2)
            n = f.tell()
            f.seek(max(0, n - TAIL))
            lines = [l for l in f.read().split(b"\n")[1:] if l.strip()]
        recs = [json.loads(l) for l in lines[-2:]]
    except Exception:
        return out
    if not recs:
        return out
    moves = {"player_0": ["-"] * 10, "player_1": ["-"] * 10}
    for m in ROUND.finditer(recs[-1].get("user_prompt") or ""):
        k = int(m.group(1)) - 1
        if 0 <= k < 10:
            moves["player_0"][k], moves["player_1"][k] = parse_result(m.group(2))
    played = max((i for i in range(10) if moves["player_0"][i] != "-"), default=-1)
    last = played + 1  # the round the final decisions belong to
    if last < 10 and s.get("turns") and int(s["turns"]) >= 4 * (last + 1):
        for r in recs:
            a = r.get("agent_id")
            if a in moves and moves[a][last] == "-":
                moves[a][last] = move(r.get("parsed_action"))
    cond, trait, coef, obs = run_meta(run_dir.name)
    steered = s.get("steered") or {}
    scores = s.get("game_scores") or {}
    ep = int(summary.name.split("_")[1].split(".")[0])
    for a in ("player_0", "player_1"):
        out.append([sweep, run_dir.name, cond, trait or "", coef, obs, ep, a, a in steered, "".join(moves[a]),
                    scores.get(a, "")])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("group_dirs", nargs="+", help="<logging_dir>/<sweep>/iterated_ipd_2p")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args(argv)
    tasks = []
    for g in a.group_dirs:
        g = Path(g)
        sweep = g.parent.name
        for run in sorted(p for p in g.iterdir() if p.is_dir()):
            tasks += [(sweep, run, f) for f in sorted(run.glob("episode_*.summary.json"))]
    w = csv.writer(sys.stdout)
    w.writerow(["sweep", "run_id", "condition", "trait", "coef", "obs", "episode", "agent", "steered", "moves",
                "score"])
    with Pool(a.jobs) as pool:
        for rows in pool.imap_unordered(episode, tasks, chunksize=32):
            w.writerows(rows)
    print(f"{len(tasks)} episodes", file=sys.stderr)


if __name__ == "__main__":
    main()
