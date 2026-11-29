from collections import Counter
import json
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import pytest
import torch

from alphazero.batching.NodeBatch import SparseLegalPolicy
from alphazero.games.Chess import ChessGame
from alphazero.ladder import arena, search
from alphazero.ladder.report import report


def test_pair_schedule_and_extension():
    manifest = dict(models=["a", "b", "c", "d"], elos=[1800, 2200], openings=list(range(50)))
    jobs = set(arena.schedule(manifest))
    assert len(jobs) == 1400
    assert all((i, b, a) in jobs for i, a, b in jobs)
    assert all(not (a.startswith("sf-") and b.startswith("sf-")) for _, a, b in jobs)
    manifest["elos"].append(1400)
    added = set(arena.schedule(manifest)) - jobs
    assert len(added) == 400 and all("sf-1400" in j for j in added)


def test_opening_history_and_termination():
    board = chess.Board()
    for move in ["g1f3", "g8f6", "f3g1", "f6g8"] * 2:
        board.push_uci(move)
    game = search.native_game(board)
    assert search.outcome(game) == ("1/2-1/2", "threefold repetition")
    assert len(game.state.repetition_tracker.curr_cache.history) == 8
    for fen, end in [
        ("7k/6Q1/6K1/8/8/8/8/8 b - - 0 42", ("1-0", "checkmate")),
        ("4k3/8/8/8/8/8/8/R3K3 w - - 0 257", ("1/2-1/2", "512-ply limit")),
        ("4k3/8/8/8/8/8/8/R3K3 b - - 99 90", ("1/2-1/2", "fifty-move rule")),
    ]:
        assert search.outcome(search.native_game(chess.Board(fen))) == end


def test_search_batches_and_routes_owners(monkeypatch):
    calls = Counter()

    def evaluate(owner, requests, device):
        calls[owner] += len(requests)
        result = []
        for r in requests:
            ids = np.flatnonzero(r.legal_mask).astype(np.uint16)
            probs = np.zeros(len(ids), np.float32)
            probs[0 if owner == "a" else -1] = 1
            result.append(SparseLegalPolicy(ids, probs, 0.0))
        return result

    monkeypatch.setattr(search, "evaluate", evaluate)
    games = [ChessGame() for _ in range(3)]
    ids = np.flatnonzero(games[0].get_legal_actions())
    assert search.choose_moves(games, ["b", "a", "a"], {"a": "a", "b": "b"}, None, 8) == [ids[-1], ids[0], ids[0]]
    assert calls == {"a": 18, "b": 9}


def test_color_pairs_only_and_pilot_reference(tmp_path, monkeypatch):
    manifest = dict(models={"model_027": {"step": 100}, "model_036": {"step": 200}},
                    elos=[1800], openings=[{}, {}])
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    games_dir = tmp_path / "games"
    games_dir.mkdir()
    for i, white, black in arena.schedule(manifest):
        if "model_027" in (white, black) or (i and white == "sf-1800"):
            continue
        game = chess.pgn.Game()
        key = arena.game_id(i, white, black)
        game.headers.update({"White": white, "Black": black, "GameId": key,
                             "Result": "1-0" if white == "model_036" else "0-1"})
        (games_dir / f"{key}.pgn").write_text(str(game))
    monkeypatch.setattr("alphazero.ladder.report.fit", lambda *args: {"model_036": 0, "sf-1800": -40})
    report(tmp_path, Path("unused"))
    assert "model_036,sf-1800,2,0,0,1" in (tmp_path / "matchups.csv").read_text()
    assert "model_036,200,0,,,model_036,1,0" in (tmp_path / "ratings.csv").read_text()
    assert (tmp_path / "strength.png").is_file()


def test_optimizer_step_missing_or_ambiguous(tmp_path):
    path = tmp_path / "optimizer.pt"
    with pytest.warns(UserWarning):
        assert arena.optimizer_step(path) is None
    torch.save({"state": {0: {"step": torch.tensor(100)}, 1: {"step": torch.tensor(99)}}}, path)
    with pytest.warns(UserWarning):
        assert arena.optimizer_step(path) is None


def test_paired_games_with_uci_and_resume(tmp_path, monkeypatch, capsys):
    from argparse import Namespace
    from types import SimpleNamespace

    stockfish = tmp_path / "stockfish"
    stockfish.write_bytes(b"test engine")
    config = {"game_type_str": "chess"}
    (tmp_path / "args.json").write_text(json.dumps(config))
    (tmp_path / "model_036.pt").write_bytes(b"test model")
    torch.save({"state": {0: {"step": 10}}}, tmp_path / "optimizer_036.pt")
    opening = {"fen": "7k/8/5KQ1/8/8/8/8/8 w - - 0 1", "moves": []}
    monkeypatch.setattr(arena, "openings", lambda *args: [opening])
    args = Namespace(stockfish=stockfish, output=tmp_path, checkpoint_dir=tmp_path, visits=8,
                     checkpoints=[36], elos=[1800], openings=tmp_path / "openings.pgn",
                     batch_games=4, status=True, pilot=False)
    options = []

    class FakeFish:
        def __init__(self):
            self.options = {"UCI_Elo": SimpleNamespace(min=1320, max=3190), "UCI_LimitStrength": True}

        def configure(self, values):
            options.append(values)

        def play(self, board, limit):
            assert limit.time == 0.25
            return SimpleNamespace(move=chess.Move.from_uci("g6g7"))

        def quit(self):
            pass

    monkeypatch.setattr(arena.chess.engine.SimpleEngine, "popen_uci", lambda *args: FakeFish())
    monkeypatch.setattr(arena, "choose_moves", lambda games, *args: [g.parse_move_str("g6g7") for g in games])
    arena.run(args)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    jobs = list(arena.schedule(manifest))
    arena.play_group(tuple(jobs[:1]), manifest, tmp_path / "games", args, {}, torch.device("cpu"))
    arena.run(args)
    assert "1 games remaining" in capsys.readouterr().out
    arena.play_group(tuple(jobs[1:]), manifest, tmp_path / "games", args, {}, torch.device("cpu"))
    arena.run(args)
    assert "0 games remaining" in capsys.readouterr().out
    assert options == [{"Threads": 1, "Hash": 16, "UCI_LimitStrength": True, "UCI_Elo": 1800}] * 2
    for path in (tmp_path / "games").glob("*.pgn"):
        with path.open() as stream:
            game = chess.pgn.read_game(stream)
        assert game.headers["Result"] == "1-0"
        assert game.end().board().is_checkmate()
    args.visits = 16
    with pytest.raises(ValueError, match="Protocol changed"):
        arena.run(args)


def test_bayeselo_relative_direction_and_block_intervals(tmp_path):
    import csv
    import os
    import shutil

    executable = os.environ.get("BAYESELO") or shutil.which("bayeselo")
    if not executable:
        pytest.skip("BayesElo external binary unavailable")
    manifest = dict(models={"model_027": {"step": 10}, "model_036": {"step": 20}},
                    elos=[], openings=[{}, {}, {}])
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    games_dir = tmp_path / "games"
    games_dir.mkdir()
    for i, white, black in arena.schedule(manifest):
        key = arena.game_id(i, white, black)
        game = chess.pgn.Game()
        result = "1/2-1/2" if i == 0 else ("1-0" if white == "model_036" else "0-1")
        game.headers.update({"White": white, "Black": black, "GameId": key, "Result": result})
        (games_dir / f"{key}.pgn").write_text(str(game))
    report(tmp_path, Path(executable).resolve(), samples=40)
    with (tmp_path / "ratings.csv").open() as stream:
        baseline, newer = csv.DictReader(stream)
    assert baseline["relative_elo"] == "0" and int(newer["relative_elo"]) > 0
    assert float(newer["lower95"]) < float(newer["upper95"])
    assert newer["opening_pairs"] == "3" and newer["bootstrap_samples"] == "40"


def test_group_protocol_and_depths(tmp_path):
    from alphazero.ladder.workers import allocations
    (tmp_path / "args.json").write_text('{"game_input_channels":119}')
    groups = [["early", str(tmp_path), "14", "17"], ["middle", str(tmp_path), "20", "23", "26"],
              ["recent", str(tmp_path), "29", "32", "35", "38"]]
    sources, members = arena.group_models(groups)
    assert sources["early-model_014"][0]["architecture"] == "resnet"
    manifest = dict(version=2, models=list(sources), elos=[1800, 2200], stockfish_models=members["recent"],
                    openings=[{}] * 50)
    jobs = list(arena.schedule(manifest))
    assert len(set(jobs)) == len(jobs) == 4400
    assert len(arena.pilot_jobs(manifest)) == 6
    assert sum(1 for _, a, b in jobs if a.startswith("sf-") or b.startswith("sf-")) == 800
    assert [arena.skill_depth(e) for e in manifest["elos"]] == [4, 6]
    partitions = allocations(jobs, 4400, 6)
    assert sum(cap for _, cap in partitions) == 4400
    assert len(partitions) == 6
    assert sum(len(j) for j, slots in partitions) == len(jobs)
    for part, slots in partitions:
        assert slots <= 734
        for game, reverse in zip(part[::2], part[1::2], strict=True):
            assert reverse == (game[0], game[2], game[1])


def test_promote_both_plies_and_top_up():
    def evaluate_one(owner, request):
        ids = np.flatnonzero(request.legal_mask).astype(np.uint16)
        probs = np.zeros(len(ids), dtype=np.float32)
        probs[0] = 1.0
        return SparseLegalPolicy(ids, probs, 0.)
    game = ChessGame()
    trees = search.GameTrees(9)
    stats = Counter()
    first = trees.choose(game, "white", evaluate_one, stats)
    assert stats["new_rounds"] == 10
    trees.advance(first)
    game.make_move(first)
    reply = trees.choose(game, "black", evaluate_one, Counter())
    assert trees.roots["white"] is not trees.roots["black"]
    trees.advance(reply)
    game.make_move(reply)
    root = trees.roots["white"]
    assert int(root.ints[1].sum()) == 7
    trees.visits = 10
    stats.clear()
    trees.choose(game, "white", evaluate_one, stats)
    assert stats["inherited"] == 7 and stats["new_rounds"] == 3
    unvisited = next(int(a) for a, c in zip(root.ints[0], root.children) if c is None)
    trees.advance(unvisited)
    assert "white" not in trees.roots
    trees.close()


def test_terminal_cache_skips_gpu():
    game = search.native_game(chess.Board("7k/8/5KQ1/8/8/8/8/8 w - - 0 1"))
    mate = game.parse_move_str("g6g7")
    def evaluate_one(owner, request):
        ids = np.flatnonzero(request.legal_mask).astype(np.uint16)
        probs = (ids == mate).astype(np.float32)
        return SparseLegalPolicy(ids, probs, 0.)
    stats = Counter()
    trees = search.GameTrees(10)
    assert trees.choose(game, "a", evaluate_one, stats) == mate
    assert stats["gpu_requests"] == 1 and stats["terminal_hits"] == 9
    trees.close()


def test_uci_pool_routes_concurrent_games_and_depth(monkeypatch, tmp_path):
    import asyncio
    from concurrent.futures import Future
    from queue import Queue
    import threading
    from types import SimpleNamespace
    from alphazero.ladder.workers import FishPool

    # Hold the first eight searches until all eight engines have entered play.
    gate = threading.Barrier(8, timeout=8)
    calls = []
    class Protocol:
        loop = None

        def play(self, board, limit, game):
            calls.append((limit.depth, game))
            gate.wait()
            return SimpleNamespace(move=chess.Move.from_uci("e2e4"))

    def completed(result, loop):
        future = Future()
        future.set_result(result)
        return future
    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", completed)

    class Engine:
        def __init__(self):
            self.protocol = Protocol()

        def configure(self, options):
            assert options["UCI_LimitStrength"] and options["Threads"] == 1

        def close(self):
            pass
    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", lambda _: Engine())
    events, replies = Queue(), [Queue(), Queue()]
    pool = FishPool(8, tmp_path, {"stockfish_hash_mb": 16, "stockfish_depths": {"1800": 4, "2200": 6}}, events, replies)
    try:
        for i in range(16):
            pool.submit(i % 2, ["sf-1800", "sf-2200"][i % 2], (i, 1), chess.Board())
        for worker, q in enumerate(replies):
            rows = [q.get(timeout=12)[0] for _ in range(8)]
            assert sorted(rows) == [((i, 1), "e2e4") for i in range(worker, 16, 2)]
        assert events.empty() and pool.peak_busy == 8
        assert Counter(depth for depth, _ in calls) == {4: 8, 6: 8}
        assert len({token for _, token in calls}) == 16
    finally:
        pool.close()
