"""Static corpus identities shared by the structural checks and the text scorer."""

from typing import NamedTuple


class Seal(NamedTuple):
    prefix: str
    count: int
    cases_sha: str
    input_sha: str


BLIND = Seal(
    "qb",
    96,
    "abec0b03b555d398ecac7e734d081101b848bfa6f61c2ccad7f7d54ea1f486d9",
    "d01a580627e87d401de4c15d0164fb5fcec75e2682ffabdd84db5fc66baf6fdd",
)
RESERVE = Seal(
    "qr",
    120,
    "19b071f2a2dc8625a1b3f78ac770e4391d145c9e4a52652cf802fb5ea0073d43",
    "66165a147618840e756201baa92e1fe210f77105a4758712189b6f5a6e3e017e",
)
THIRD = Seal(
    "qx",
    144,
    "066af5337a4ddfea7a0478f0adeb8f96475a53cab4cd1174a85503dc4c7bbd68",
    "39eeddf75f249f9803c992a3c4f9fb899c20e21943be95af4027940e5c67326f",
)
