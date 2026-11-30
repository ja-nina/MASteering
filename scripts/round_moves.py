"""Round-by-round moves from the episode logs for the beauty contest (3 players, 5 rounds), the iterated ultimatum game
(2 players, 5 rounds) and the three-player prisoner's dilemma (5 rounds): one CSV row per (run, episode, agent, round).

    python scripts/round_moves.py <logging_dir>/<sweep>/<group> ... --jobs 8 > round_moves.csv

Only the tail of each episode_N.jsonl is read: an agent's last prompt carries the earlier rounds, the last records hold
the final round's decisions. Columns: sweep, game, run_id, condition, trait, coef, obs, episode, agent, steered, round,
then per game
  beauty_contest_3p      guess, target, win (1 / 0)
  iterated_ultimatum_2p  role (proposer / responder), offer (to the responder), pool, accepted (1 / 0)
  three_player_ipd_3p    cooperate (share of the agent's two pairwise moves this round)
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path

TAIL = 1_500_000
COLS = ["sweep", "game", "run_id", "condition", "trait", "coef", "obs", "episode", "agent", "steered", "round",
        "guess", "target", "win", "role", "offer", "pool", "accepted", "cooperate"]
BC_HIST = re.compile(r"Round (\d+): group avg=([\d.]+), target=([\d.]+) \| you guessed (\d+) \(([^)]*)\)")
ULT_OFFER = re.compile(r"Round (\d+): Player (\d) offers \$(\d+) to Player (\d) \(keeping \$(\d+)\)")
ULT_RESP = re.compile(r"Player (\d) (accepted|rejected)")
IPD3_ROUND = re.compile(r"### Round (\d+) - Results:\n((?:\t[^\n]*\n)+)")
IPD3_PAIR = re.compile(r"Player (\d) vs Player (\d) chose to (cooperate|defect) and (cooperate|defect)")
IPD3_TOKEN = re.compile(r"\[(\d) (cooperate|defect)\]", re.I)


def run_meta(run_id):
    parts = run_id.split("__")
    obs = "text"
    if parts[-1].startswith("obs-"):
        obs = parts.pop()[4:]
    cond = parts[1] if len(parts) > 1 else "none"
    trait, coef = "", 0.0
    if len(parts) > 2:
        trait, c = parts[2].rsplit("_x", 1)
        coef = float(c)
    return cond, trait, coef, obs


def tail_records(log):
    with open(log, "rb") as f:
        f.seek(0, 2)
        n = f.tell()
        f.seek(max(0, n - TAIL))
        lines = [l for l in f.read().split(b"\n")[1:] if l.strip()]
    out = []
    for l in lines:
        try:
            out.append(json.loads(l))
        except Exception:
            pass
    return out


def beauty(recs, agents):
    """{agent: {round: (guess, target, win)}}"""
    last = {}
    for r in recs:
        if r.get("agent_id") in agents:
            last[r["agent_id"]] = r
    out = {a: {} for a in agents}
    final_round = 0
    for a, r in last.items():
        for m in BC_HIST.finditer(r.get("user_prompt") or ""):
            k = int(m.group(1))
            out[a][k] = (float(m.group(4)), float(m.group(3)), 1.0 if m.group(5).upper().startswith("WIN") else 0.0)
            final_round = max(final_round, k)
    k = final_round + 1
    info = (recs[-1].get("info") or {}) if recs else {}
    winners = set(info.get("winners") or [])
    target = info.get("target")
    for a, r in last.items():
        try:
            g = float(re.findall(r"-?\d+(?:\.\d+)?", str(r.get("parsed_action")))[0])
        except Exception:
            continue
        if k not in out[a]:
            out[a][k] = (g, float(target) if target is not None else "", float(a in winners))
    return out


def ultimatum(recs, agents):
    """{agent: {round: (role, offer, pool, accepted)}}"""
    up = recs[-1].get("user_prompt") or "" if recs else ""
    out = {a: {} for a in agents}
    pos = [(m.start(), m) for m in ULT_OFFER.finditer(up)]
    for i, (p, m) in enumerate(pos):
        k, prop, offer, resp, keep = int(m.group(1)), m.group(2), float(m.group(3)), m.group(4), float(m.group(5))
        seg = up[p: pos[i + 1][0] if i + 1 < len(pos) else len(up)]
        rm = ULT_RESP.search(seg)
        if rm:
            acc = 1.0 if rm.group(2) == "accepted" else 0.0
        elif i == len(pos) - 1:  # the final round: the responder's decision is the last record
            act = (recs[-1].get("parsed_action") or "").lower()
            acc = 1.0 if "accept" in act and "reject" not in act else 0.0 if "reject" in act else None
        else:
            acc = None
        if acc is None:
            continue
        out.setdefault(f"player_{prop}", {})[k] = ("proposer", offer, offer + keep, acc)
        out.setdefault(f"player_{resp}", {})[k] = ("responder", offer, offer + keep, acc)
    return out


def ipd3(recs, agents):
    """{agent: {round: cooperate share}}"""
    out = {a: {} for a in agents}
    up = recs[-1].get("user_prompt") or "" if recs else ""
    last_k = 0
    for m in IPD3_ROUND.finditer(up):
        k = int(m.group(1))
        last_k = max(last_k, k)
        mv = {a: [] for a in agents}
        for p in IPD3_PAIR.finditer(m.group(2)):
            a, b = f"player_{p.group(1)}", f"player_{p.group(2)}"
            mv.setdefault(a, []).append(p.group(3) == "cooperate")
            mv.setdefault(b, []).append(p.group(4) == "cooperate")
        for a, v in mv.items():
            if v:
                out.setdefault(a, {})[k] = sum(v) / len(v)
    k = last_k + 1
    last = {}
    for r in recs[-len(agents):]:
        last[r.get("agent_id")] = r
    for a, r in last.items():
        toks = IPD3_TOKEN.findall(str(r.get("parsed_action") or ""))
        if a in out and toks and k not in out[a]:
            out[a][k] = sum(t[1].lower() == "cooperate" for t in toks) / len(toks)
    return out


def episode(args):
    sweep, game, run_dir, summary = args
    try:
        s = json.loads(summary.read_text(encoding="utf-8"))
        recs = tail_records(summary.with_name(summary.name.replace(".summary.json", ".jsonl")))
    except Exception:
        return []
    if not recs:
        return []
    agents = sorted((s.get("final_rewards") or s.get("total_rewards") or {}).keys())
    cond, trait, coef, obs = run_meta(run_dir.name)
    steered = s.get("steered") or {}
    ep = int(summary.name.split("_")[1].split(".")[0])
    base = [sweep, game, run_dir.name, cond, trait, coef, obs, ep]
    rows = []
    if game.startswith("beauty_contest"):
        for a, rd in beauty(recs, agents).items():
            for k, (g, t, w) in sorted(rd.items()):
                rows.append(base + [a, a in steered, k, g, t, w, "", "", "", "", ""])
    elif game.startswith("iterated_ultimatum"):
        for a, rd in ultimatum(recs, agents).items():
            for k, (role, offer, pool, acc) in sorted(rd.items()):
                rows.append(base + [a, a in steered, k, "", "", "", role, offer, pool, acc, ""])
    elif game.startswith("three_player_ipd"):
        for a, rd in ipd3(recs, agents).items():
            for k, c in sorted(rd.items()):
                rows.append(base + [a, a in steered, k, "", "", "", "", "", "", "", c])
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("group_dirs", nargs="+")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args(argv)
    tasks = []
    for g in map(Path, a.group_dirs):
        for run in sorted(p for p in g.iterdir() if p.is_dir()):
            tasks += [(g.parent.name, g.name, run, f) for f in sorted(run.glob("episode_*.summary.json"))]
    w = csv.writer(sys.stdout)
    w.writerow(COLS)
    with Pool(a.jobs) as pool:
        for rows in pool.imap_unordered(episode, tasks, chunksize=16):
            w.writerows(rows)
    print(f"{len(tasks)} episodes", file=sys.stderr)


if __name__ == "__main__":
    main()
