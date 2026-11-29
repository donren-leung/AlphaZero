"""Threaded CPU game workers, asynchronous UCI engines and one GPU batcher."""
import asyncio
from collections import Counter, OrderedDict, defaultdict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
import json
import multiprocessing as mp
from pathlib import Path
from queue import Empty, Queue
import threading
import time
import traceback

import chess
import chess.engine
import chess.pgn
import torch

from .arena import Job, game_id, save
from .search import GameTrees, evaluate, native_game, outcome


def allocations(jobs: list[Job], slots: int, workers: int) -> list[tuple[list[Job], int]]:
    """Keep color pairs adjacent and assign contiguous matchups to each process."""
    workers = min(workers, slots, len(jobs))
    assignments: list[list[Job]] = [[] for _ in range(workers)]
    chunks: list[list[Job]] = []
    for job in jobs:
        if chunks and job == (chunks[-1][0][0], chunks[-1][0][2], chunks[-1][0][1]):
            chunks[-1].append(job)
        else:
            chunks.append([job])
    for i, chunk in enumerate(chunks):
        assignments[min(i * workers // len(chunks), workers - 1)].extend(chunk)
    assignments = [a for a in assignments if a]
    limits = [min(len(a), slots // len(assignments)) for a in assignments]
    remaining = min(slots, len(jobs)) - sum(limits)
    while remaining:
        for i, group in enumerate(assignments):
            if remaining and limits[i] < len(group):
                limits[i] += 1
                remaining -= 1
    return list(zip(assignments, limits, strict=True))


class Mailbox:
    def __init__(self, worker, events, replies):
        self.worker = worker
        self.events = events
        self.replies = replies
        self.outgoing = Queue()
        self.pending = {}
        self.lock = threading.Lock()

    def call(self, token, owner, payload):
        future = Future()
        with self.lock:
            self.pending[token] = future
        self.outgoing.put((owner, token, payload))
        return future.result()

    def send(self):
        while True:
            rows = [self.outgoing.get()]
            while len(rows) < 64:
                try:
                    rows.append(self.outgoing.get_nowait())
                except Empty:
                    break
            by_owner = defaultdict(list)
            for owner, token, payload in rows:
                by_owner[owner].append((token, payload))
            for owner, batch in by_owner.items():
                self.events.put(("requests", self.worker, owner, batch))

    def receive(self):
        while True:
            for token, payload in self.replies.get():
                with self.lock:
                    future = self.pending.pop(token)
                future.set_result(payload)


def play(job, manifest, directory, mailbox, capacity, record_move):
    index, white, black = job
    key = game_id(*job)
    opening = manifest["openings"][index]
    board = chess.Board(opening["fen"])
    for uci in opening["moves"]:
        board.push_uci(uci)
    game = native_game(board)
    trees = GameTrees(manifest["visits"])
    sequence = 0
    started = time.monotonic()

    def request(owner, payload):
        nonlocal sequence
        sequence += 1
        return mailbox.call((key, sequence), owner, payload)

    try:
        while (end := outcome(game)) is None:
            owner = white if board.turn else black
            if owner.startswith("sf-"):
                move = chess.Move.from_uci(request(owner, board))
                action = game.parse_move_str(move.uci())
            else:
                move_stats = Counter()
                action = trees.choose(game, owner, request, move_stats)
                move_stats["checkpoint_moves"] = 1
                record_move(move_stats)
                move = chess.Move.from_uci(game.state.decode_action(action, game.current_player).uci())

            if move not in board.legal_moves:
                raise RuntimeError(f"{key}: illegal move {move}")
            trees.advance(action)
            game.make_move(action)
            board.push(move)
            if capacity and not owner.startswith("sf-"):
                return
        if not capacity:
            pgn = chess.pgn.Game.from_board(board)
            pgn.headers.update(Event="Checkpoint ladder", Round=str(index + 1),
                               White=white, Black=black, Result=end[0], Termination=end[1],
                               GameId=key, ElapsedSeconds=f"{time.monotonic() - started:.2f}")
            save(directory / "games" / f"{key}.pgn", str(pgn) + "\n\n")
    finally:
        trees.close()


def worker_loop(worker, jobs, slots, manifest, directory, events, replies, capacity, ready):
    try:
        torch.set_num_threads(1)
        mailbox = Mailbox(worker, events, replies)
        for fn in (mailbox.send, mailbox.receive):
            threading.Thread(target=fn, daemon=True).start()
        lock = threading.Lock()
        counters = Counter()
        def record_move(delta):
            with lock:
                counters.update(delta)

        def snapshot():
            with lock:
                values = counters.copy()
                counters.clear()
            with Path("/proc/self/status").open() as status:
                peak_kib = next(int(line.split()[1]) for line in status if line.startswith("VmHWM:"))
            events.put(("metrics", worker, values, peak_kib))

        closed = threading.Event()
        def monitor():
            while not closed.wait(2):
                snapshot()
        metrics_thread = threading.Thread(target=monitor, daemon=True)
        metrics_thread.start()

        # In a capacity check, exercise every configured slot simultaneously.
        gate = threading.Barrier(slots, action=ready.wait) if capacity else None
        def finish(i, job):
            try:
                events.put(("started", worker))
                if gate is not None and i < slots:
                    gate.wait()
                play(job, manifest, directory, mailbox, capacity, record_move)
                events.put(("finished", worker))
            except Exception:
                events.put(("error", worker, traceback.format_exc()))
                raise

        with ThreadPoolExecutor(max_workers=slots) as pool:
            try:
                for i, job in enumerate(jobs):
                    pool.submit(finish, i, job)
            except Exception:
                events.put(("error", worker, traceback.format_exc()))
                raise
        closed.set()
        metrics_thread.join()
        snapshot()
        events.put(("done", worker))
    except BaseException:
        events.put(("error", worker, traceback.format_exc()))


class FishPool:
    def __init__(self, count, binary, manifest, events, replies):
        self.pool = ThreadPoolExecutor(max_workers=count)
        self.local = threading.local()
        self.engines = []
        self.peak_busy = 0
        self.binary = str(binary.resolve())
        self.manifest = manifest
        self.events = events
        self.replies = replies
        self.busy = 0
        self.lock = threading.Lock()

    def submit(self, worker, owner, token, board):
        self.pool.submit(self.search, worker, owner, token, board)

    def search(self, worker, owner, token, board):
        with self.lock:
            self.busy += 1
            self.peak_busy = max(self.busy, self.peak_busy)
        try:
            engine = getattr(self.local, "engine", None)
            if engine is None:
                engine = chess.engine.SimpleEngine.popen_uci(self.binary)
                self.local.engine = engine
                self.engines.append(engine)
            elo = int(owner[3:])
            engine.configure({"Threads": 1, "Hash": self.manifest["stockfish_hash_mb"],
                              "UCI_LimitStrength": True, "UCI_Elo": elo})
            depths = self.manifest.get("stockfish_depths")
            limit = (chess.engine.Limit(depth=depths[str(elo)]) if depths else
                     chess.engine.Limit(time=self.manifest["stockfish_ms"] / 1000))
            # A different game token sends ucinewgame (Stockfish clears its hash).
            pending = asyncio.run_coroutine_threadsafe(
                engine.protocol.play(board, limit, game=object()), engine.protocol.loop)
            try:
                move = pending.result(timeout=60 + (limit.time or 0)).move
            except TimeoutError:
                pending.cancel()
                engine.close()
                raise RuntimeError(f"Stockfish stopped responding for {token}") from None
            if move is None:
                raise ValueError("Stockfish returned an empty move")
            self.replies[worker].put([(token, move.uci())])
        except Exception:
            self.events.put(("error", worker, traceback.format_exc()))

        finally:
            with self.lock:
                self.busy -= 1

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        for engine in self.engines:
            engine.close()


def tournament(args, jobs, manifest, models, device):
    assignments = allocations(jobs, args.batch_games, args.search_workers)
    ctx = mp.get_context("spawn")
    events = ctx.Queue()
    replies = [ctx.Queue() for _ in assignments]
    ready = ctx.Barrier(len(assignments)) if args.capacity_check else None
    processes = []
    pending = OrderedDict()
    first = {}
    done = set()
    stats = Counter()
    peak_rss = {}
    batch_sizes = defaultdict(Counter)
    slots = sum(n for _, n in assignments)
    wait_ms = min(5., args.gpu_batch_wait_ms) if slots < 32 else args.gpu_batch_wait_ms
    wait_seconds = wait_ms / 1000
    start = last = time.monotonic()
    with ExitStack() as cleanup:
        for q in [events, *replies]:
            cleanup.callback(q.close)
            q.cancel_join_thread()
        fish = FishPool(args.stockfish_workers, args.stockfish, manifest, events, replies)
        cleanup.callback(fish.close)
        def stop_workers():
            for p in processes:
                if p.is_alive():
                    p.terminate()
            for p in processes:
                p.join()
        cleanup.callback(stop_workers)
        for i, (group, slots) in enumerate(assignments):
            p = ctx.Process(target=worker_loop, args=(i, group, slots, manifest, args.output,
                                                      events, replies[i], args.capacity_check, ready))
            p.start()
            processes.append(p)
        def handle(message):
            kind, worker, *data = message
            if kind == "error":
                raise RuntimeError(f"Game worker {worker}: {data[0]}")
            if kind == "done":
                done.add(worker)
            elif kind == "started":
                stats["started"] += 1
                stats["peak_active"] = max(stats["peak_active"], stats["started"] - stats["finished"])
            elif kind == "finished":
                stats["finished"] += 1
            elif kind == "metrics":
                stats.update(data[0])
                peak_rss[worker] = max(data[1], peak_rss.get(worker, 0))
            elif kind == "requests":
                owner, batch = data
                if owner.startswith("sf-"):
                    for token, board in batch:
                        fish.submit(worker, owner, token, board)
                else:
                    if owner not in pending:
                        pending[owner] = deque()
                        first[owner] = time.monotonic()
                    pending[owner].extend((worker, token, leaf) for token, leaf in batch)

        while len(done) < len(processes):
            timeout = max(0., wait_seconds - (time.monotonic() - min(first.values()))) if first else 0.5
            if any(len(q) >= args.gpu_batch_size for q in pending.values()):
                timeout = 0.
            try:
                handle(events.get(timeout=timeout))
                for _ in range(63):
                    handle(events.get_nowait())
            except Empty:
                pass
            for i, proc in enumerate(processes):
                if proc.exitcode not in (None, 0):
                    raise RuntimeError(f"Game worker {i} exited with {proc.exitcode}")
            for owner, queue in list(pending.items()):
                if len(queue) < args.gpu_batch_size and time.monotonic() - first[owner] < wait_seconds:
                    continue
                batch = [queue.popleft() for _ in range(min(len(queue), args.gpu_batch_size))]
                policies = evaluate(models[owner], [row[2] for row in batch], device)
                grouped = defaultdict(list)
                for (worker, token, _), policy in zip(batch, policies, strict=True):
                    grouped[worker].append((token, policy))
                for worker, response in grouped.items():
                    replies[worker].put(response)
                batch_sizes[owner][len(batch)] += 1
                if queue:
                    pending.move_to_end(owner)
                else:
                    del pending[owner], first[owner]
                break
            now = time.monotonic()
            if now - last >= 10 or len(done) == len(processes):
                info = dict(stats=stats, batches=batch_sizes, worker_peak_rss_kib=peak_rss,
                            elapsed_seconds=round(now-start, 2), gpu_peak_bytes=torch.cuda.max_memory_allocated(),
                            gpu_batch_wait_ms=wait_ms, mode="capacity" if args.capacity_check else "games",
                            active=stats["started"] - stats["finished"], queued=len(jobs) - stats["started"],
                            stockfish_busy=fish.busy, peak_stockfish_busy=fish.peak_busy,
                            moves_per_minute=round(stats["checkpoint_moves"] * 60 / (now-start), 1),
                            game_slots=sum(n for _, n in assignments))
                save(args.output / "progress.json", json.dumps(info))
                print(f"{stats['finished']}/{len(jobs)} finished; {sum(sum(hist.values()) for hist in batch_sizes.values())} batches", flush=True)
                last = now
