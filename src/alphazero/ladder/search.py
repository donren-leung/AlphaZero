"""Chess tournament search with one outstanding leaf per game."""
from collections import Counter, defaultdict
from collections.abc import Callable

import bulletchess as native
import chess
import numpy as np
import torch

from alphazero.batching.NodeBatch import AZ_NodeRequest, SparseLegalPolicy
from alphazero.games.Chess import ChessGame, ChessState
from alphazero.games.ChessUtils import board_ply
from alphazero.MCTS.MCTS_AlphaZero import MCTS_Factory, MCTS_Instance, Node


def native_game(board: chess.Board) -> ChessGame:
    game = ChessGame(ChessState(native.Board.from_fen(board.root().fen())))
    for move in board.move_stack:
        game.make_move(game.parse_move_str(move.uci()))
    return game


def outcome(game: ChessGame) -> tuple[str, str] | None:
    value, done = game.get_value_and_terminated()
    if not done:
        return None
    board = game.state.board
    if value:
        return ("1-0" if game.current_player == -1 else "0-1"), "checkmate"
    if board_ply(board) >= 512:
        reason = "512-ply limit"
    elif board in native.STALEMATE:
        reason = "stalemate"
    elif board in native.INSUFFICIENT_MATERIAL:
        reason = "insufficient material"
    elif board.halfmove_clock >= 100 or (
        board.halfmove_clock == 99 and chess.Board(board.fen()).can_claim_fifty_moves()
    ):
        reason = "fifty-move rule"
    else:
        reason = "threefold repetition"
    return "1/2-1/2", reason


@torch.inference_mode()
def evaluate(model: torch.nn.Module, requests: list[AZ_NodeRequest],
             device: torch.device) -> list[SparseLegalPolicy]:
    states = np.stack([r.state for r in requests])
    actions = [np.flatnonzero(r.legal_mask).astype(np.uint16) for r in requests]
    width = max(map(len, actions))
    indices = np.zeros((len(actions), width), dtype=np.int64)
    valid = np.zeros(indices.shape, dtype=np.bool_)
    for i, ids in enumerate(actions):
        indices[i, :len(ids)] = ids
        valid[i, :len(ids)] = True
    x = torch.as_tensor(states, device=device, dtype=torch.float32)
    with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
        logits, values = model(x)
    scores = logits.gather(1, torch.as_tensor(indices, device=device)).float()
    scores.masked_fill_(~torch.as_tensor(valid, device=device), -torch.inf)
    probs = scores.softmax(dim=1).cpu().numpy()
    values_cpu = values.float().flatten().cpu().tolist()
    return [SparseLegalPolicy(ids, row[:len(ids)], value)
            for ids, row, value in zip(actions, probs, values_cpu, strict=True)]


def choose_moves(games: list[ChessGame], owners: list[str], models: dict[str, torch.nn.Module],
                 device: torch.device, visits: int) -> list[int]:
    factory: MCTS_Factory[ChessState, native.Move] = MCTS_Factory(visits)
    searches = [factory.make_instance(game) for game in games]
    try:
        for _ in range(visits + 1):
            pending: dict[str, list[tuple[MCTS_Instance, Node, AZ_NodeRequest]]] = defaultdict(list)
            for i, (search, owner) in enumerate(zip(searches, owners, strict=True)):
                node, result = search.one_round_batch(i)
                if isinstance(result, AZ_NodeRequest):
                    pending[owner].append((search, node, result))
                else:
                    node.backpropogate(1, result.value, True, search.game_state)
            for owner, group in pending.items():
                responses = evaluate(models[owner], [r for _, _, r in group], device)
                for (search, node, _), policy in zip(group, responses, strict=True):
                    node.expand(policy.legal_actions, policy.probs, policy.value)
                    node.backpropogate(1, policy.value, False, search.game_state)
        actions = []
        for search in searches:
            assert search.root.ints is not None
            ids, counts = search.root.ints
            assert int(counts.sum()) == visits
            actions.append(int(ids[counts == counts.max()].min()))
        return actions
    finally:
        for search in searches:
            search.dispose()


class GameTrees:
    """Retained analysis belongs to one checkpoint in one game."""

    def __init__(self, visits: int):
        self.visits = visits
        self.factory: MCTS_Factory[ChessState, native.Move] = MCTS_Factory(visits)
        self.roots: dict[str, Node] = {}

    def choose(self, game: ChessGame, owner: str, request: Callable[[str, AZ_NodeRequest], SparseLegalPolicy],
               stats: Counter[str]) -> int:
        search = self.factory.make_instance(game, root=self.roots.get(owner))
        root = self.roots[owner] = search.root
        inherited = int(root.ints[1].sum()) if root.ints is not None else 0
        stats["inherited"] += inherited
        rounds = self.visits - inherited + int(root.ints is None)
        for _ in range(rounds):
            node, leaf = search.one_round_batch(0)
            if isinstance(leaf, AZ_NodeRequest):
                policy = request(owner, leaf)
                node.expand(policy.legal_actions, policy.probs, policy.value)
                node.backpropogate(1, policy.value, False, search.game_state)
                stats["gpu_requests"] += 1
            else:
                stats["terminal_hits"] += int(node.value is not None)
                node.backpropogate(1, leaf.value, True, search.game_state)
            stats["new_rounds"] += 1
        assert root.ints is not None
        ids, counts = root.ints
        assert int(counts.sum()) == self.visits
        return int(ids[counts == counts.max()].min())

    def advance(self, action: int) -> None:
        for owner, root in list(self.roots.items()):
            child = None
            if root.ints is not None:
                indices = np.flatnonzero(root.ints[0] == action)
                if len(indices):
                    child = root.children[int(indices[0])]
            root.retain_child(child)
            if child is None:
                del self.roots[owner]
            else:
                self.roots[owner] = child

    def close(self) -> None:
        for root in self.roots.values():
            root.clear_subtree()
        self.roots.clear()
