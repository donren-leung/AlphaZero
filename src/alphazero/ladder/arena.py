"""Offline checkpoint tournament, with immutable settings and resumable games."""
import argparse
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import file_digest
from itertools import batched, combinations, product
import fcntl
import json
from pathlib import Path
import random
import time
from typing import Any, Iterator
import warnings

import chess
import chess.engine
import chess.pgn
import torch

from alphazero.games.Chess import ChessGame
from alphazero.models.model import create_model
from .search import choose_moves, native_game, outcome


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def save(path: Path, content: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content)
    tmp.replace(path)


def openings(path: Path, count: int, seed: int) -> list[dict]:
    lines = set()
    with path.open() as stream:
        while (game := chess.pgn.read_game(stream)) is not None:
            if game.errors:
                raise ValueError(f"Malformed opening: {game.errors}")
            moves = tuple(m.uci() for m in game.mainline_moves())
            if moves and not game.end().board().is_game_over(claim_draw=True):
                lines.add((game.board().fen(), moves))
    return [dict(fen=fen, moves=list(moves))
            for fen, moves in random.Random(seed).sample(sorted(lines), count)]


def optimizer_step(path: Path) -> int | None:
    if path.exists():
        state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)["state"]
        if state and all("step" in entry for entry in state.values()):
            steps = {int(entry["step"]) for entry in state.values()}
            if len(steps) == 1:
                return steps.pop()
    warnings.warn(f"No unambiguous optimizer step for {path}")
    return None


type Job = tuple[int, str, str]


def schedule(manifest: dict) -> Iterator[Job]:
    models = list(manifest["models"])
    engines = [f"sf-{elo}" for elo in manifest["elos"]]
    pairs = [*combinations(models, 2), *product(models, engines)]
    for a, b in pairs:
        for index in range(len(manifest["openings"])):
            for white, black in ((a, b), (b, a)):
                yield index, white, black


def game_id(index: int, white: str, black: str) -> str:
    return f"{index:03d}_{white}_{black}"


def validate_elo(engine: chess.engine.SimpleEngine, elo: int) -> None:
    option = engine.options.get("UCI_Elo")
    if ("UCI_LimitStrength" not in engine.options or option is None or
            option.min is None or option.max is None or not option.min <= elo <= option.max):
        raise ValueError(f"Stockfish does not support the requested UCI_Elo {elo}")


@dataclass
class Match:
    index: int
    white: str
    black: str
    board: chess.Board
    game: ChessGame
    engine: chess.engine.SimpleEngine | None
    started: float

    @property
    def player(self) -> str:
        return self.white if self.board.turn else self.black

    def move(self, move: chess.Move) -> None:
        if move not in self.board.legal_moves:
            raise ValueError(f"Illegal move {move} in {self.board.fen()}")
        self.game.make_move(self.game.parse_move_str(move.uci()))
        self.board.push(move)


def play_group(group: tuple[Job, ...], manifest: dict, games_dir: Path, args: argparse.Namespace,
               models: dict[str, torch.nn.Module], device: torch.device) -> None:
    with ExitStack() as stack:
        matches = []
        for index, white, black in group:
            opening = manifest["openings"][index]
            board = chess.Board(opening["fen"])
            for move in opening["moves"]:
                board.push_uci(move)
            engine = None
            opponent = next((p for p in (white, black) if p.startswith("sf-")), None)
            if opponent:
                elo = int(opponent[3:])
                engine = chess.engine.SimpleEngine.popen_uci(str(args.stockfish.resolve()))
                stack.callback(engine.quit)
                engine.configure({"Threads": manifest["stockfish_threads"],
                                  "Hash": manifest["stockfish_hash_mb"],
                                  "UCI_LimitStrength": True, "UCI_Elo": elo})
            matches.append(Match(index, white, black, board, native_game(board), engine, time.monotonic()))

        while matches:
            active = []
            for m in matches:
                end = outcome(m.game)
                if end is None:
                    active.append(m)
                    continue
                key = game_id(m.index, m.white, m.black)
                pgn = chess.pgn.Game.from_board(m.board)
                pgn.headers.update({"Event": "Checkpoint ladder", "Round": str(m.index + 1),
                                    "White": m.white, "Black": m.black, "Result": end[0],
                                    "Termination": end[1], "GameId": key,
                                    "ElapsedSeconds": f"{time.monotonic() - m.started:.2f}"})
                save(games_dir / f"{key}.pgn", str(pgn) + "\n\n")
                print(f"{key} {end}", flush=True)
            matches = active
            neural = []
            for m in matches:
                if m.player.startswith("sf-"):
                    assert m.engine is not None
                    move = m.engine.play(m.board, chess.engine.Limit(time=manifest["stockfish_ms"] / 1000)).move
                    if move is None:
                        raise RuntimeError("Stockfish returned no move in a nonterminal position")
                    m.move(move)
                else:
                    neural.append(m)
            if neural:
                actions = choose_moves([m.game for m in neural], [m.player for m in neural],
                                       models, device, args.visits)
                for m, action in zip(neural, actions, strict=True):
                    native_move = m.game.state.decode_action(action, m.game.current_player)
                    m.move(chess.Move.from_uci(native_move.uci()))


def run(args: argparse.Namespace) -> None:
    if not 1 <= args.visits < 65535 or args.batch_games < 1:
        raise ValueError("Invalid visits or batch-games")
    if not args.elos or len(set(args.elos)) != len(args.elos) or len(args.elos) > 3:
        raise ValueError("Specify one to three distinct Elo presets")
    if not args.checkpoints or len(set(args.checkpoints)) != len(args.checkpoints):
        raise ValueError("Duplicate checkpoint")
    names = [f"model_{i:03d}" for i in sorted(args.checkpoints)]
    cfg = json.loads((args.checkpoint_dir / "args.json").read_text())
    if cfg["game_type_str"] != "chess":
        raise ValueError("Expected chess checkpoints")
    manifest: dict[str, Any] = dict(version=1, visits=args.visits, precision="cuda-fp16", exploration=1.41,
                    model_config=cfg, stockfish_sha256=digest(args.stockfish),
                    stockfish_ms=250, stockfish_threads=1, stockfish_hash_mb=16,
                    seed=1, openings=openings(args.openings, 50, 1),
                    models={}, elos=sorted(args.elos))
    for name in names:
        opt = args.checkpoint_dir / f"{name.replace('model', 'optimizer')}.pt"
        manifest["models"][name] = dict(sha256=digest(args.checkpoint_dir / f"{name}.pt"), step=optimizer_step(opt))
    path = args.output / "manifest.json"
    old_elos: list[int] = []
    if path.exists():
        previous = json.loads(path.read_text())
        old_elos = previous.pop("elos")
        if previous != {k: v for k, v in manifest.items() if k != "elos"}:
            raise ValueError("Protocol changed. Choose another output directory.")
        manifest["elos"] = sorted(set(old_elos) | set(args.elos))
        if len(manifest["elos"]) > 3:
            raise ValueError("At most three Stockfish presets per ladder")
    if new_elos := set(manifest["elos"]) - set(old_elos):
        # Reject an unsupported extension before altering the frozen schedule.
        probe = chess.engine.SimpleEngine.popen_uci(str(args.stockfish.resolve()))
        try:
            for elo in new_elos:
                validate_elo(probe, elo)
        finally:
            probe.quit()
        save(path, json.dumps(manifest, indent=2))
    games_dir = args.output / "games"
    games_dir.mkdir(exist_ok=True)
    todo = [job for job in schedule(manifest) if not (games_dir / (game_id(*job) + ".pgn")).exists()]
    print(f"{len(todo)} games remaining", flush=True)
    if args.pilot:
        todo = [job for job in todo if job[0] == 0 and names[-1] in job and any(p.startswith("sf-") for p in job[1:])]
    if args.status or not todo:
        return
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != args.gpu_name:
        raise RuntimeError(f"Expose only {args.gpu_name} via CUDA_VISIBLE_DEVICES")
    device = torch.device("cuda:0")
    required = {p for _, w, b in todo for p in (w, b) if p in names}
    models = {}
    for name in sorted(required):
        weights = torch.load(args.checkpoint_dir / f"{name}.pt", weights_only=True, map_location="cpu")
        models[name] = create_model(**cfg, state_dict=weights).eval().to(device)
    torch.set_num_threads(1)
    start = time.monotonic()
    completed = 0
    for group in batched(todo, args.batch_games):
        print(f"Starting games {completed + 1}–{completed + len(group)} of {len(todo)}", flush=True)
        play_group(group, manifest, games_dir, args, models, device)
        completed += len(group)
    print(f"Elapsed {time.monotonic()-start:.1f}s, CUDA peak allocated {torch.cuda.max_memory_allocated()/2**20:.1f} MiB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    play = sub.add_parser("run")
    play.add_argument("--checkpoint-dir", type=Path, required=True)
    play.add_argument("--checkpoints", type=int, nargs="+", default=[27, 30, 33, 36])
    play.add_argument("--openings", type=Path, required=True)
    play.add_argument("--stockfish", type=Path, required=True)
    play.add_argument("--elos", type=int, nargs="+", default=[1800, 2200])
    play.add_argument("--visits", type=int, default=800)
    play.add_argument("--batch-games", type=int, default=8)
    play.add_argument("--gpu-name", default="NVIDIA GeForce RTX 3070")
    play.add_argument("--pilot", action="store_true")
    play.add_argument("--status", action="store_true")
    rate = sub.add_parser("report")
    rate.add_argument("--bayeselo", type=Path, required=True)
    for command in (play, rate):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.command == "run":
            run(args)
        else:
            from .report import report
            report(args.output, args.bayeselo.resolve())


if __name__ == "__main__":
    main()
