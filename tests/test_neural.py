"""models.neural: input planes, move indices, the network and its predictor. Skipped without PyTorch."""
import math

import chess
import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from chessscout.models.base import Context, Situation, legal_moves  # noqa: E402
from chessscout.models.encoding import board_fields  # noqa: E402
from chessscout.models.neural import (MOVES, PLANES, MoveNet, NetConfig, NeuralPredictor, encode_positions,  # noqa: E402
                                      load_net, move_index, move_indices, parameter_count, save_net)


def board_after(*moves: str) -> chess.Board:
    board = chess.Board()
    for move in moves:
        board.push_san(move)
    return board


def planes_of(board: chess.Board, rating: float = 1500):
    f = board_fields(board)
    columns: dict = {name: np.array([getattr(f, name)], dtype=np.uint64)
               for name in ("pawns", "knights", "bishops", "rooks", "queens", "kings", "white", "black")}
    columns.update(white_to_move=np.array([f.white_to_move]), castling=np.array([f.castling]),
                   en_passant=np.array([f.en_passant]), rating=np.array([rating], dtype=float))
    return encode_positions(columns)[0]


# ---------------------------------------------------------------- planes

def test_start_position_planes():
    planes = planes_of(chess.Board())
    assert planes.shape == (PLANES, 8, 8)
    assert planes[0, 1].tolist() == [1] * 8 and planes[0].sum() == 8  # the mover's pawns on rank 2
    assert planes[6, 6].tolist() == [1] * 8 and planes[6].sum() == 8  # the opponent's on rank 7
    assert planes[5, 0, 4] == 1 and planes[11, 7, 4] == 1  # kings on e1 and e8
    assert planes[12:16].min() == 1  # every castling right
    assert planes[16].sum() == 0
    assert np.allclose(planes[17], 0.0)


@pytest.mark.parametrize("moves", [("e4",), ("e4", "Nf6", "e5", "d5"), ("e4", "e5", "Ke2"), ("h4", "a5", "Rh3")])
def test_a_position_and_its_mirror_look_the_same_to_the_mover(moves):
    board = board_after(*moves)
    assert np.array_equal(planes_of(board), planes_of(board.mirror()))


def test_black_to_move_sees_the_board_from_its_side():
    planes = planes_of(board_after("e4"))
    assert planes[0, 1].sum() == 8  # Black's pawns, now on "rank 2"
    assert planes[6, 4, 4] == 1  # White's e-pawn, on e4, seen as e5


def test_en_passant_and_rating_planes():
    planes = planes_of(board_after("e4", "Nf6", "e5", "d5"), rating=2000)
    assert planes[16].sum() == 1 and planes[16, 5, 3] == 1  # d6
    assert np.allclose(planes[17], 1.0)
    assert np.allclose(planes_of(chess.Board(), rating=math.nan)[17], 0.0)


def test_move_indices_match_move_index():
    moves = ["e2e4", "e7e5", "g1f3", "a7a8q"]
    white = np.array([True, False, True, True])
    expected = [move_index(chess.parse_square(m[:2]), chess.parse_square(m[2:4]), w) for m, w in zip(moves, white)]
    assert move_indices(moves, white).tolist() == expected


# ---------------------------------------------------------------- the network

def test_network_scores_every_move():
    net = MoveNet(NetConfig(channels=8, blocks=1))
    out = net(torch.zeros(3, PLANES, 8, 8))
    assert out.shape == (3, MOVES)
    assert parameter_count(net) < 10_000


def test_score_index_is_from_times_64_plus_to():
    net = MoveNet(NetConfig(channels=8, blocks=1))
    with torch.no_grad():
        net.head.weight.zero_()
        assert net.head.bias is not None
        net.head.bias.copy_(torch.arange(64, dtype=torch.float32))  # the score is the to-square
    out = net(torch.zeros(1, PLANES, 8, 8))[0]
    assert out[chess.E2 * 64 + chess.E4].item() == chess.E4
    assert out[chess.G1 * 64 + chess.F3].item() == chess.F3


def train_on(net, situations, moves, steps=150):
    """Fit the network to always play the given moves in the given situations."""
    from chessscout.models.neural import situation_columns
    planes = torch.from_numpy(encode_positions(situation_columns(situations)))
    targets = torch.from_numpy(move_indices(moves, np.array([s.board.turn for s in situations])))
    optimiser = torch.optim.Adam(net.parameters(), lr=0.01)
    net.train()
    for _ in range(steps):
        loss = torch.nn.functional.cross_entropy(net(planes), targets)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()


def test_predictor_learns_moves_for_both_colours():
    torch.manual_seed(0)
    net = MoveNet(NetConfig(channels=8, blocks=1))
    situations = [Situation(chess.Board()), Situation(board_after("e4")), Situation(board_after("d4"))]
    train_on(net, situations, ["e2e4", "c7c5", "g8f6"])
    predictions = NeuralPredictor(net, batch_size=2).predict_many(situations)
    best = [max(p.probabilities, key=p.probabilities.__getitem__) for p in predictions]
    assert best == ["e4", "c5", "Nf6"]


def test_predictions_cover_the_legal_moves_and_add_up_to_one():
    net = MoveNet(NetConfig(channels=8, blocks=1))
    board = board_after("e4", "d5", "exd5", "c6", "dxc6", "Nf6", "cxb7", "e6")  # a promotion is legal
    prediction = NeuralPredictor(net).predict(Situation(board, Context(rating=1800)))
    assert sorted(prediction.probabilities) == legal_moves(board)
    assert math.isclose(sum(prediction.probabilities.values()), 1.0)
    assert prediction.known
    # The four promotions from b7 to a8 share one score.
    promotions = [p for san, p in prediction.probabilities.items() if san.startswith("bxa8")]
    assert len(promotions) == 4 and max(promotions) - min(promotions) < 1e-9


def test_save_and_load_give_the_same_predictions(tmp_path):
    net = MoveNet(NetConfig(channels=8, blocks=2))
    net.eval()
    path = str(tmp_path / "net.pt")
    save_net(path, net, {"note": "test"})
    loaded, info = load_net(path)
    assert info == {"note": "test"}
    assert loaded.config == net.config
    situation = [Situation(board_after("e4", "e5"))]
    assert NeuralPredictor(net).predict_many(situation) == NeuralPredictor(loaded).predict_many(situation)


def test_docstring_examples():
    import doctest
    from chessscout.models import neural
    result = doctest.testmod(neural)
    assert result.failed == 0 and result.attempted > 0
