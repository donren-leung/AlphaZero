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
import re
import os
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
    pairs = [*combinations(models, 2), *product(manifest.get("stockfish_models", models), engines)]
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


def group_models(groups: list[list[str]]) -> tuple[dict[str, tuple[dict, Path, Path]], dict[str, list[str]]]:
    """Load the architecture independently for each artifact directory."""
    sources = {}
    by_group: dict[str, list[str]] = {}
    for group in groups:
        if len(group) < 3:
            raise ValueError("--checkpoint-group requires NAME DIRECTORY ITER...")
        name, directory, *iterations = group
        if not re.fullmatch(r"[A-Za-z0-9_]+", name) or name == "sf" or name in by_group:
            raise ValueError(f"Invalid or duplicate group {name}")
        path = Path(directory)
        config = json.loads((path / "args.json").read_text())
        if config.setdefault("game_type_str", "chess") != "chess":
            raise ValueError(f"Expected chess checkpoints in {directory}")
        config.setdefault("architecture", "resnet")
        by_group[name] = []
        for number in sorted(map(int, iterations)):
            stem = f"model_{number:03d}"
            player = f"{name}-{stem}"
            if number < 0 or player in sources:
                raise ValueError(f"Invalid or duplicate checkpoint {player}")
            sources[player] = (config, path / f"{stem}.pt", path / f"optimizer_{number:03d}.pt")
            by_group[name].append(player)
    return sources, by_group


def skill_depth(elo: int) -> int:
    if not 1320 <= elo <= 3190:
        raise ValueError("Stockfish 17.1 UCI_Elo must be between 1320 and 3190")
    e = (elo - 1320) / 1870
    level = ((37.2473 * e - 40.8525) * e + 22.2943) * e - 0.311438
    return 1 + int(max(0., min(19., level)))


def pilot_jobs(manifest: dict) -> set[Job]:
    names = list(manifest["models"])
    targets = manifest.get("stockfish_models", names)
    selected = {(names[0], names[-1])} if manifest["version"] >= 2 else set()
    selected.update((targets[-1], f"sf-{elo}") for elo in manifest["elos"])
    return {job for job in schedule(manifest) if job[0] == 0 and
            ((job[1], job[2]) in selected or (job[2], job[1]) in selected)}


def run(args: argparse.Namespace) -> None:
    if not 1 <= args.visits < 65535 or args.batch_games < 1:
        raise ValueError("Invalid visits or batch-games")
    if not args.elos or len(set(args.elos)) != len(args.elos) or len(args.elos) > 3:
        raise ValueError("Specify one to three distinct Elo presets")
    if not args.checkpoints or len(set(args.checkpoints)) != len(args.checkpoints):
        raise ValueError("Duplicate checkpoint")
    groups = getattr(args, "checkpoint_group", None)
    if groups:
        sources, by_group = group_models(groups)
        selected = args.stockfish_against or list(by_group)
        if set(selected) - by_group.keys() or len(set(selected)) != len(selected):
            raise ValueError("Unknown or duplicate --stockfish-against group")
        if min(args.search_workers, args.stockfish_workers, args.gpu_batch_size) < 1:
            raise ValueError("Worker counts and GPU batch size must be positive")
        if not 0 <= args.gpu_batch_wait_ms <= 1000:
            raise ValueError("GPU batch wait must be between 0 and 1000 ms")
        stockfish_hash = digest(args.stockfish)
        limit = args.stockfish_limit or "skill-depth"
        manifest: dict[str, Any] = dict(version=2, visits=args.visits, precision="cuda-fp16",
            reuse="per-model-top-up", exploration=1.41, stockfish_sha256=stockfish_hash,
            stockfish_threads=1, stockfish_hash_mb=16, stockfish_reset="each-search",
            stockfish_models=[p for tag in selected for p in by_group[tag]])
        if limit == "skill-depth":
            if stockfish_hash != "7fecbc0b26454b62be5e3b237b58dc5666401b56e520aeb1b0bf8f53fa8f2ef3":
                raise ValueError("Automatic skill depth requires the pinned SF 17.1 AVX2 binary")
            manifest["stockfish_depths"] = {str(e): skill_depth(e) for e in args.elos}
        else:
            if args.stockfish_ms < 1:
                raise ValueError("Set a positive --stockfish-ms")
            manifest["stockfish_ms"] = args.stockfish_ms
    else:
        if getattr(args, "stockfish_against", None) or getattr(args, "stockfish_limit", None):
            raise ValueError("Use --checkpoint-group for selectable Stockfish opponents and limits")
        cfg = json.loads((args.checkpoint_dir / "args.json").read_text())
        if cfg["game_type_str"] != "chess":
            raise ValueError("Expected chess checkpoints")
        sources = {f"model_{i:03d}": (cfg, args.checkpoint_dir / f"model_{i:03d}.pt",
                                       args.checkpoint_dir / f"optimizer_{i:03d}.pt")
                   for i in sorted(args.checkpoints)}
        manifest = dict(version=1, visits=args.visits, precision="cuda-fp16", exploration=1.41,
                        model_config=cfg, stockfish_sha256=digest(args.stockfish),
                        stockfish_ms=250, stockfish_threads=1, stockfish_hash_mb=16)
    names = list(sources)
    manifest.update(seed=1, openings=openings(args.openings, 50, 1), models={}, elos=sorted(args.elos))
    for name, (cfg, weights_path, opt) in sources.items():
        meta = dict(sha256=digest(weights_path), step=optimizer_step(opt))
        if groups:
            meta["config"] = cfg
        manifest["models"][name] = meta
    path = args.output / "manifest.json"
    old_elos: list[int] = []
    if path.exists():
        previous = json.loads(path.read_text())
        old_elos = previous.pop("elos")
        if "stockfish_depths" in previous and "stockfish_depths" in manifest:
            if previous["stockfish_depths"] != {str(e): skill_depth(e) for e in old_elos}:
                raise ValueError("Saved Stockfish depths differ from the pinned protocol")
            manifest["stockfish_depths"].update(previous["stockfish_depths"])
            previous["stockfish_depths"] = manifest["stockfish_depths"]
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
    if args.pilot:
        selected_pilot = pilot_jobs(manifest)
        todo = [job for job in todo if job in selected_pilot]
    print(f"{len(todo)} games remaining", flush=True)
    if args.status or not todo:
        return
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != args.gpu_name:
        raise RuntimeError(f"Expose only {args.gpu_name} via CUDA_VISIBLE_DEVICES")
    device = torch.device("cuda:0")
    required = {p for _, w, b in todo for p in (w, b) if p in names}
    models = {}
    for name in sorted(required):
        cfg, weights_path, _ = sources[name]
        weights = torch.load(weights_path, weights_only=True, map_location="cpu")
        models[name] = create_model(**cfg, state_dict=weights).eval().to(device)
    torch.set_num_threads(1)
    if groups:
        from .workers import tournament
        for env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[env] = "1"
        tournament(args, todo, manifest, models, device)
        return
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
    inputs = play.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--checkpoint-dir", type=Path)
    inputs.add_argument("--checkpoint-group", nargs="+", action="append", metavar="FIELD")
    play.add_argument("--stockfish-against", nargs="+")
    play.add_argument("--stockfish-limit", choices=["skill-depth", "movetime"])
    play.add_argument("--stockfish-ms", type=int, default=250)
    play.add_argument("--stockfish-workers", type=int, default=8)
    play.add_argument("--search-workers", type=int, default=6)
    play.add_argument("--gpu-batch-size", type=int, default=512)
    play.add_argument("--gpu-batch-wait-ms", type=float, default=50.,
                      help="Maximum coalescing delay for a partial checkpoint batch")
    play.add_argument("--capacity-check", action="store_true",
                      help="Exercise one checkpoint move per scheduled game without saving PGNs")
    play.add_argument("--checkpoints", type=int, nargs="+", default=[27, 30, 33, 36])
    play.add_argument("--openings", type=Path, required=True)
    play.add_argument("--stockfish", type=Path, required=True)
    play.add_argument("--elos", type=int, nargs="+", default=[1800, 2200])
    play.add_argument("--visits", type=int, default=800)
    play.add_argument("--batch-games", type=int, help="Active game slots (grouped: 4400, legacy: 8)")
    play.add_argument("--gpu-name", default="NVIDIA GeForce RTX 3070")
    play.add_argument("--pilot", action="store_true")
    play.add_argument("--status", action="store_true")
    rate = sub.add_parser("report")
    rate.add_argument("--bayeselo", type=Path, required=True)
    status = sub.add_parser("status")
    status.add_argument("--pilot", action="store_true")
    for command in (play, rate, status):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "status":
        manifest = json.loads((args.output / "manifest.json").read_text())
        jobs = pilot_jobs(manifest) if args.pilot else list(schedule(manifest))
        finished = sum((args.output / "games" / (game_id(*j) + ".pgn")).exists() for j in jobs)
        print(f"{finished}/{len(jobs)} games completed; {len(jobs)-finished} remaining")
        progress = args.output / "progress.json"
        if progress.is_file():
            metrics = json.loads(progress.read_text())
            print(f"Last snapshot ({metrics.get('mode', 'games')}): "
                  f"{metrics.get('active', 0)} active, {metrics.get('queued', 0)} queued, "
                  f"{metrics.get('stockfish_busy', 0)} busy engines, "
                  f"{metrics.get('moves_per_minute', 0):.1f} checkpoint moves/min")
            print("Search counts:", metrics["stats"])
            print(f"GPU peak {metrics['gpu_peak_bytes'] / 2**20:.0f} MiB; "
                  f"worker RSS peaks (KiB): {metrics['worker_peak_rss_kib']}")
            for name, histogram in sorted(metrics["batches"].items()):
                batches = sum(histogram.values())
                rows = sum(int(size) * count for size, count in histogram.items())
                print(f"{name}: {rows / batches:.1f} positions/batch, max {max(map(int, histogram))}")
        return
    if args.command == "run" and args.batch_games is None:
        args.batch_games = 4400 if args.checkpoint_group else 8
    if getattr(args, "capacity_check", False) and not args.checkpoint_group:
        parser.error("--capacity-check requires --checkpoint-group")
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
