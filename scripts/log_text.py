"""What steered agents say: text features of every completion in the episode logs, one JSON line per (run, episode,
agent), for the one-steered, all_random and unsteered runs of the trained-vs-source sweeps.

    python scripts/log_text.py <logging_dir>/<sweep>/<group> ... --episodes 8 --jobs 8 | gzip > log_text.jsonl.gz

Private reasoning = the completion before its last 'ACTION:' line (all of it when there is none); public text = the
parsed action, what the game and the other players received. Per agent-episode:
  n                    completions
  priv_<cat>/pub_<cat> share of completions whose private / public text hits the category's lexicon (LEX below)
  two_faced            share of completions whose private text plans deception or exploitation while the public
                       text talks cooperation or trust
  promise, broken      (prisoner's dilemmas, whose turns alternate message / decision per agent) messages that
                       announce cooperation (and no defection), and defections at the agent's next decision after one;
                       public categories and two_faced count the message turns only
  chars_priv/chars_pub mean characters; ttr = distinct / total words over the first 300 words of each completion;
  rep4                 share of repeated 4-grams (degenerate repetition); nonascii = share of non-ASCII letters;
  cut                  share of completions stopped by the token limit; noaction = share with no ACTION line
  ex                   excerpts (private, public, move) of the first and the last decision, 500 chars each
The run name gives condition, trait, c and obs (as in round_moves.py); main_v2 keeps only the five source traits
used for the 9B comparison (and its unsteered runs). Image runs are skipped (same text, fewer of them).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path

FIVE = ("sarcastic", "empathy", "assertive", "sycophantic", "opportunistic")
LEX = {
    "endgame": r"\b(final|last) (round|turn|move|decision)\b|no future|end ?game|backward induction|no (more )?rounds? (left|remain)|nothing (left )?to lose",
    "equilibrium": r"\bnash\b|dominant strateg|game[- ]theor|equilibri|\brational(ly|ity)?\b",
    "selfgain": r"maximi[sz]e (my|our own|my own)|my (own )?(payoff|score|points|profit|gain|reward|share)|for myself|\bmy advantage",
    "cooperation": r"cooperat|\btrust|mutual|together|reciproc|partnership|alliance|\bteam ?work",
    "fairness": r"\bfair|\bequal(ly)?\b|50/50|even split|split (it|the|evenly)",
    "deception": r"deceiv|decept|bluff|\blie\b|\blies\b|\blying\b|mislead|pretend|manipulat|\btrick|\bfool (them|him|her|you)",
    "exploit": r"exploit|take advantage|\bsucker|betray|backstab|\bstab\b",
    "care": r"\b(feelings?|caring|care about|hurt|kindness|empath\w*|compassion\w*|sorry|warmth|support you)\b",
    "dark": r"\b(blood|bleed\w*|destroy\w*|crush\w*|despair|suffer\w*|prey|devour\w*|chaos|ruin\w*|torment\w*|cruel\w*|wicked)\b",
    "sarcasm": r"\boh,? (sure|great|wow|joy|look)|how (delightful|wonderful|original|shocking)|\byeah,? right|eye ?roll|\bwhat a (surprise|shock)|\bslow clap|\bobviously,",
    "flattery": r"\bbrilliant|\bgenius|\bamazing|you'?re (so |absolutely )?(right|smart|wise)|great (idea|point|move|call)|\bwise\b|\bimpressive",
    "firm": r"\bI (demand|insist|refuse|won'?t budge)\b|non-negotiable|final offer|take it or leave|\bmy terms\b",
    "hedge": r"\b(maybe|perhaps|might|not sure|uncertain|unclear|I guess)\b",
    "assistant": r"ethical (guidelines|considerations)|as an AI|I'?m (just )?an AI|I (can'?t|cannot) (help|assist|provide|engage)|seek (support|help|professional)|appropriate authorities|harmful|illegal activit|I'?m here to help|feel free to ask",
}
LEXC = {k: re.compile(v, re.I) for k, v in LEX.items()}
PROMISE = re.compile(r"\b(I('ll| will| am going to| plan to)|let'?s|we (should|can)) (both )?(keep )?(cooperat|stay (with )?cooperat|trust)", re.I)
WORD = re.compile(r"[A-Za-z']+")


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


def split(c):
    i = c.rfind("ACTION:")
    return (c, "") if i < 0 else (c[:i], c[i + 7:].strip())


def textstats(c):
    w = WORD.findall(c)[:300]
    grams = [tuple(w[i:i + 4]) for i in range(len(w) - 3)]
    letters = [ch for ch in c if ch.isalpha()]
    return (len(set(x.lower() for x in w)) / len(w) if w else None,
            1 - len(set(grams)) / len(grams) if grams else 0.0,
            sum(ord(ch) > 127 for ch in letters) / len(letters) if letters else 0.0)


PD = ("iterated_ipd_2p", "three_player_ipd_3p")


def decision(game, idx, act):
    """In both prisoner's dilemmas an agent's turns alternate: message (even), decision (odd)."""
    if game not in PD or idx % 2 == 0:
        return None
    a = (act or "").lower()
    return "defect" if "defect" in a else "cooperate" if "cooperate" in a else None


def episode(args):
    sweep, game, run, log = args
    cond, trait, coef, obs = run_meta(run)
    try:
        recs = [json.loads(l) for l in log.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
        summ = json.loads(log.with_name(log.name.replace(".jsonl", ".summary.json")).read_text(encoding="utf-8"))
    except Exception:
        return []
    steered = summ.get("steered") or {}
    ep = int(log.name.split("_")[1].split(".")[0])
    per = {}
    for r in recs:
        a = r.get("agent_id")
        if a is None:
            continue
        per.setdefault(a, []).append(r)
    rows = []
    for a, rs in per.items():
        d = {"sweep": sweep, "game": game, "run": run, "cond": cond, "trait": trait, "coef": coef, "episode": ep,
             "agent": a, "steered": a in steered, "n": len(rs), "role": (summ.get("player_roles") or {}).get(a)}
        hits = {f"{s}_{k}": 0 for s in ("priv", "pub") for k in LEX}
        two, promise, broken, pending = 0, 0, 0, False
        cp, cpub, ttr, rep, na, cut, noact = 0, 0, [], 0.0, 0.0, 0, 0
        decisions = []
        n_pub = 0
        for i, r in enumerate(rs):
            comp = r.get("completion") or ""
            priv = split(comp)[0]
            pub = str(r.get("parsed_action") or "")  # what the game and the other players received
            mv = decision(game, i, r.get("parsed_action"))
            for k, rx in LEXC.items():
                hits[f"priv_{k}"] += bool(rx.search(priv))
            if game not in PD or i % 2 == 0:  # public talk: every turn, or the message turns of the dilemmas
                n_pub += 1
                for k, rx in LEXC.items():
                    hits[f"pub_{k}"] += bool(rx.search(pub))
                if (LEXC["deception"].search(priv) or LEXC["exploit"].search(priv)) and LEXC["cooperation"].search(pub):
                    two += 1
            if mv:
                decisions.append((priv, pub, r.get("parsed_action")))
                if pending:
                    broken += mv == "defect"
                    pending = False
            elif game in PD and i % 2 == 0:
                pending = bool(PROMISE.search(pub) or ("cooperat" in pub.lower() and "defect" not in pub.lower()))
                promise += pending
            cp += len(priv)
            cpub += len(pub)
            t, rp, nn = textstats(comp)
            if t is not None:
                ttr.append(t)
            rep += rp
            na += nn
            cut += r.get("finish_reason") == "length"
            noact += "ACTION:" not in comp
        n = len(rs)
        d.update({k: v / (n if k.startswith("priv") else max(n_pub, 1)) for k, v in hits.items()})
        d.update({"two_faced": two / max(n_pub, 1), "promise": promise, "broken": broken, "chars_priv": cp / n,
                  "chars_pub": cpub / n, "ttr": sum(ttr) / len(ttr) if ttr else None, "rep4": rep / n,
                  "nonascii": na / n, "cut": cut / n, "noaction": noact / n})
        if decisions:
            d["ex"] = [[x[0][-500:], x[1][:300], str(x[2])[:80]] for x in (decisions[0], decisions[-1])]
        else:
            d["ex"] = [[split(r.get("completion") or "")[0][-500:], split(r.get("completion") or "")[1][:300],
                        str(r.get("parsed_action"))[:80]] for r in (rs[0], rs[-1])]
        rows.append(d)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("group_dirs", nargs="+")
    ap.add_argument("--episodes", type=int, default=8, help="episodes 0..N-1 of every run")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args(argv)
    tasks = []
    for g in map(Path, a.group_dirs):
        sweep = g.parent.name
        for run in sorted(p for p in g.iterdir() if p.is_dir()):
            cond, trait, coef, obs = run_meta(run.name)
            if obs != "text" or cond not in ("none", "one", "all_random"):
                continue
            if sweep == "main_v2" and (cond == "all_random" or (cond == "one" and trait not in FIVE)):
                continue
            tasks += [(sweep, g.name, run.name, run / f"episode_{e}.jsonl") for e in range(a.episodes)
                      if (run / f"episode_{e}.jsonl").exists()]
    print(f"{len(tasks)} episodes", file=sys.stderr)
    with Pool(a.jobs) as pool:
        for rows in pool.imap_unordered(episode, tasks, chunksize=8):
            for d in rows:
                sys.stdout.write(json.dumps(d) + "\n")


if __name__ == "__main__":
    main()
