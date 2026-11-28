"""Fit BayesElo to the paired games and resample entire openings."""
from collections import Counter, defaultdict
from collections.abc import Collection
import csv
import json
from pathlib import Path
import random
import re
import subprocess
from tempfile import TemporaryDirectory

import chess.pgn
import numpy as np

from .arena import game_id, save, schedule


def fit(bayeselo: Path, directory: Path, records: list[str], reference: str) -> dict[str, int]:
    path = directory / "sample.pgn"
    path.write_text("".join(records))
    proc = subprocess.run([bayeselo], cwd=directory, input="readpgn sample.pgn\nelo\nmm\nratings\n",
                          text=True, capture_output=True, check=True)
    ratings = {name: int(elo) for name, elo in re.findall(
        r"^\s*\d+\s+(\S+)\s+(-?\d+)\s+\d+\s+\d+\s+\d+\s", proc.stdout, re.M)}
    if reference not in ratings:
        raise ValueError(f"BayesElo rating missing for {reference}: {proc.stderr}")
    return {name: elo - ratings[reference] for name, elo in ratings.items()}


def connected(pairs: Collection[tuple[str, str]], reference: str) -> set[str]:
    reached = {reference}
    for _ in range(len(pairs)):
        for white, black in pairs:
            if white in reached or black in reached:
                reached.update((white, black))
    return reached


def report(output: Path, bayeselo: Path, samples: int = 1000) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    manifest = json.loads((output / "manifest.json").read_text())
    played = {}
    for index, white, black in schedule(manifest):
        key = game_id(index, white, black)
        path = output / "games" / f"{key}.pgn"
        if path.exists():
            with path.open() as stream:
                game = chess.pgn.read_game(stream)
            if game is None or game.errors:
                raise ValueError(f"Malformed saved game {key}")
            identity = game.headers["White"], game.headers["Black"], game.headers.get("GameId")
            if identity != (white, black, key):
                raise ValueError(f"Invalid saved game {key}")
            if game.headers["Result"] not in ("1-0", "0-1", "1/2-1/2"):
                raise ValueError(f"Unfinished game {key}")
            played[index, white, black] = game

    save(output / "games.pgn", "".join(str(g) + "\n\n" for g in played.values()))
    blocks: dict[int, list[str]] = defaultdict(list)
    opponents: dict[int, set[tuple[str, str]]] = defaultdict(set)
    scores: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for (index, white, black), game in played.items():
        if (index, black, white) not in played:
            continue
        a, b = sorted((white, black))
        result = game.headers["Result"]
        winner = {"1-0": white, "0-1": black, "1/2-1/2": None}[result]
        score = "D" if winner is None else ("W" if a == winner else "L")
        scores[a, b][score] += 1
        blocks[index].append(f'[White "{white}"]\n[Black "{black}"]\n[Result "{result}"]\n\n{result}\n\n')
        opponents[index].add((a, b))
    if not scores:
        raise ValueError("The report needs at least one completed color pair.")
    players = {player for matchup in scores for player in matchup}
    reference = next(name for name in manifest["models"] if name in players)
    if connected(scores, reference) != players:
        raise ValueError("Completed matchups do not yet connect the rating pool.")
    ids = sorted(blocks)
    rng = random.Random(1)
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        ratings = fit(bayeselo, directory, [r for i in ids for r in blocks[i]], reference)
        if ratings.keys() != players:
            raise ValueError("BayesElo did not rate every participant")
        distributions: dict[str, list[int]] = defaultdict(list)
        if len(ids) > 1:
            for _ in range(samples):
                draw = rng.choices(ids, k=len(ids))
                edges = {pair for i in draw for pair in opponents[i]}
                if connected(edges, reference) != players:
                    continue
                sample = fit(bayeselo, directory, [r for i in draw for r in blocks[i]], reference)
                for name in ratings:
                    distributions[name].append(sample[name])
    with (output / "matchups.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("player_a", "player_b", "wins_a", "draws", "losses_a", "opening_pairs"))
        for (a, b), s in sorted(scores.items()):
            writer.writerow((a, b, s["W"], s["D"], s["L"], s.total() // 2))
    fig, ax = plt.subplots()
    with (output / "ratings.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("participant", "optimizer_step", "relative_elo", "lower95", "upper95",
                         "reference", "opening_pairs", "bootstrap_samples"))
        for name, elo in sorted(ratings.items()):
            step = manifest["models"].get(name, {}).get("step")
            interval = np.percentile(distributions[name], [2.5, 97.5]) if distributions[name] else (None, None)
            n = sum(s.total() // 2 for pair, s in scores.items() if name in pair)
            writer.writerow((name, step, elo, *interval, reference, n, len(distributions[name])))
            if name.startswith("sf-"):
                ax.axhline(elo, linestyle="--", label=f"Stockfish UCI_Elo {name[3:]} ({elo:+})")
            elif step is not None:
                ax.scatter(step, elo, color="navy")
                if interval[0] is not None:
                    ax.vlines(step, *interval, color="navy")
                ax.annotate(name, (step, elo), xytext=(3, 4), textcoords="offset points")
    ax.set(xlabel="Optimizer step", ylabel=f"Tournament Elo relative to {reference}",
           title=f"Checkpoint strength · {sum(s.total() for s in scores.values())} paired games")
    if ax.get_legend_handles_labels()[0]:
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "strength.png", dpi=150)
    plt.close(fig)
    print(f"{len(played)} games saved, reference {reference}, {len(ids)} distinct paired openings")
