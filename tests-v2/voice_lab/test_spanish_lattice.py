"""SC1-A synthetic oracles and CPU benchmark. No audio, models or corpus files."""

from itertools import groupby, product
import json
import math
import re
import time
import unicodedata

import numpy as np
import pytest

import spanish_lattice as lattice

BLANK = 1024
ZERO = -10000.0  # Finite, with a double precision exponential of zero.
KEYS = ("name", "off", "on", "deny", "compete")
OFF = {
    "apaga",
    "apague",
    "apagar",
    "apaguen",
    "apagame",
    "apagalo",
    "apagala",
    "apagalos",
    "apagalas",
}
ON = set(
    "encienda enciendan encender encende enciende prender prende prenda prendan".split()
)
ON.update(
    w + end
    for w in ("encende", "enciende", "prende")
    for end in ("me", "la", "lo", "las", "los")
)
DENY = set("no ni nunca jamas tampoco".split())
RIVALS = set(
    "alexa aleksa anexa aneksa conexa exa lexa mesa meza mexa nesa neza nexo nekso nexos nexus next nexas".split()
)


def vocab(pieces):
    return (*pieces, *(f"<symbol{j}>" for j in range(BLANK - len(pieces))))


def deterministic(tokens, labels, dtype=np.float64):
    logp = np.full((len(labels), 1025), ZERO, dtype=dtype)
    logp[np.arange(len(labels)), labels] = 0
    return lattice.score(logp, tokens)


def oracle(path, tokens):
    # Collapse by raw integer ID first. Regular expressions over concatenated
    # pieces are independent of the production trie and graph construction.
    text = "".join(
        unicodedata.normalize("NFC", tokens[t].lower())
        for t, _ in groupby(path)
        if t != BLANK
    )
    text = text.translate(str.maketrans("áéíóúü▁", "aeiouu "))
    pattern = r"([a-z]+)(?=$|[ ,.!?:;…¿¡])"
    first = re.match(r"[ ¿¡]*" + pattern, text)
    if first is None:
        return ()
    if first[1] in RIVALS:
        return ("compete",)
    if first[1] not in ("nexa", "neksa"):
        return ()
    second = re.match(r"[ ,]+" + pattern, text[first.end() :])
    if second:
        for label, words in (("on", ON), ("off", OFF), ("deny", DENY)):
            if second[1] in words:
                return ("name", label)
    return ("name",)


def exhaustive(pieces, support, seed):
    tokens = vocab(pieces)
    random = np.random.default_rng(seed)
    logp = np.full((len(support), 1025), ZERO)
    for i, ids in enumerate(support):
        weights = random.uniform(0.01, 1.0, len(ids))
        logp[i, list(ids)] = np.log(weights / weights.sum())
    frozen = logp.tobytes()
    logp.flags.writeable = False
    result = lattice.score(logp, tokens)
    assert tuple(result) == KEYS
    assert all(type(v) is float and 0 <= v <= 1 for v in result.values())
    assert logp.tobytes() == frozen
    assert result["off"] + result["on"] + result["deny"] <= result["name"] + 1e-14
    assert result["name"] + result["compete"] <= 1 + 1e-14
    expected = {key: [] for key in KEYS}
    probs = np.exp(logp)
    for path in product(*support):
        mass = math.prod(probs[i, t] for i, t in enumerate(path))
        for key in oracle(path, tokens):
            expected[key].append(mass)
    assert all(abs(result[k] - math.fsum(v)) < 1e-12 for k, v in expected.items())


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_bruteforce_whole_piece_hits_and_carries(seed):
    pieces = ("▁Nexa", "▁Néksa", "▁apagá", "▁no", "▁prendé", "▁mesa", "<unk>")
    exhaustive(pieces, [(*range(7), BLANK)] * 4, seed)


@pytest.mark.parametrize("seed", [51, 52, 53])
def test_bruteforce_multipart_repeats_and_early_acceptance(seed):
    pieces = (
        "n",
        "e",
        "x",
        "á",
        "a",
        "▁",
        "▁ap",
        "agá",
        "▁NO▁",
        "▁NEKSA,▁enciende!",
        "q",
        "nex",
        "a",
    )
    exhaustive(
        pieces,
        [
            (0, 11, BLANK, 9),
            (0, 1, 3, 12, BLANK),
            (2, 3, 4, 5, BLANK),
            (3, 4, 12, 6, 8, BLANK),
            (5, 6, 7, 8, 10, BLANK),
            (7, 8, 10, BLANK),
        ],
        seed,
    )


@pytest.mark.parametrize("seed", [11, 12])
def test_bruteforce_two_words_inside_one_piece_and_interrupted_names(seed):
    pieces = (
        "▁nexa,▁ap",
        "a",
        "ga",
        "▁nexa▁no,",
        "▁nex",
        "a▁prende",
        "a,▁no",
        "▁",
        "▁ne",
        "xo!",
    )
    exhaustive(
        pieces,
        [
            (0, 3, 4, 7, 8, BLANK),
            (0, 1, 4, 5, 6, 8, 9, BLANK),
            (1, 2, 4, 5, 6, 7, 9, BLANK),
            (2, 5, 6, 7, BLANK),
        ],
        seed,
    )


EXAMPLES = [
    ("▁NÉXA", "name"),
    ("Néksá", "name"),
    ("Neksa,", "name"),
    ("▁¿Nexa,▁prendé?", "name on"),
    ("¡Nexa,▁APÁGAME▁la", "name off"),
    ("Nexa▁encendé", "name on"),
    ("NEXA▁nunca▁apagues", "name deny"),
    ("Nexa▁no▁prendas", "name deny"),
    ("Nexa,▁apagá▁no", "name off"),
    ("Nexa▁apagado", "name"),
    ("Nexa▁apag", "name"),
    ("Nexa.▁apagá", "name"),
    ("Nexa:apagar", "name"),
    ("Nexa,¿prendé?", "name"),
    ("Nexa▁por▁favor▁apagá", "name"),
    ("Nexa▁<unk>▁prendé", "name"),
    ("Nexa▁«apagá»", "name"),
    ("Nexa▁noches", "name"),
    ("Nexa▁apagad", "name"),
    ("Nexas▁apagá", "compete"),
    ("▁mesa▁Nexa", "compete"),
    ("anexa.", "compete"),
    ("Nexaá", ""),
    ("Nexa1", ""),
    ("Nexa-apagá", ""),
    ("Nexa<unk>", ""),
    ("Nexaapaga", ""),
    ("no▁Nexa▁apagá", ""),
    ("dijo:▁Nexa▁apagá", ""),
    ("«Nexa▁apagá»", ""),
    ("'Nexa'", ""),
    ("...▁Nexa", ""),
    ("<unk>▁Nexa", ""),
    ("AlexaX", ""),
    ("Ñexa", ""),
]


@pytest.mark.parametrize("piece,expected", EXAMPLES)
def test_complete_boundary_and_no_restart(piece, expected):
    # Vary the label without recompiling 35 complete alphabets.
    pieces = tuple(item[0] for item in EXAMPLES)
    labels = [pieces.index(piece)]
    assert deterministic(vocab(pieces), labels) == {
        k: float(k in expected.split()) for k in KEYS
    }


def test_full_vocabulary_and_no_accidental_overlap():
    pieces = tuple("▁Nexa▁" + w for w in sorted(ON | OFF | DENY)) + tuple(
        sorted(RIVALS)
    )
    tokens = vocab(pieces)
    for i in range(len(pieces)):
        hit = oracle([i], tokens)
        assert deterministic(tokens, [i], np.float32) == {
            k: float(k in hit) for k in KEYS
        }


def test_blank_and_repeat_use_the_raw_id_before_folding():
    tokens = vocab(("nex", "a", "á", "a", "▁apagá", "▁Nexa", "▁", "▁prende", "r"))
    assert deterministic(tokens, [0, 1, 1, 4])["off"] == 1
    assert deterministic(tokens, [0, 1, BLANK, 1, 4])["name"] == 0
    assert deterministic(tokens, [0, 1, 2, 4])["name"] == 0
    assert deterministic(tokens, [0, 1, 3, 4])["name"] == 0
    assert deterministic(tokens, [5, 5, 4])["off"] == 1
    assert deterministic(tokens, [5, BLANK, 5, 4])["off"] == 0
    assert deterministic(tokens, [5, 6, 6, BLANK, 6, 7, 8])["on"] == 1
    assert deterministic(tokens, [5, BLANK, 1])["name"] == 0
    assert deterministic(tokens, [BLANK] * 3) == dict.fromkeys(KEYS, 0.0)


def test_posterior_across_segmentations_no_winner_conditioning_or_dropped_mass():
    tokens = vocab(("▁Nexa", "▁Neksa", "▁mesa", "<unk>", "▁prende", "▁apaga", "▁no"))
    logp = np.full((2, 1025), ZERO)
    logp[0, :4] = np.log([0.21, 0.19, 0.33, 0.27])
    logp[1, 3:7] = np.log([0.1, 0.2, 0.3, 0.4])
    assert oracle(logp.argmax(axis=1), tokens) == ("compete",)
    # The 0.10 unknown branch attaches to the first word without a boundary.
    assert lattice.score(logp, tokens) == pytest.approx(
        dict(name=0.36, off=0.12, on=0.08, deny=0.16, compete=0.297), abs=1e-14
    )


def test_chunk_boundary_no_restart_or_double_credit():
    tokens = vocab(("nex", "a", "▁apagá,"))
    path = [BLANK] * 254 + [0, 1, 1, 2] + [2, BLANK] * 200
    assert deterministic(tokens, path) == dict(name=1, off=1, on=0, deny=0, compete=0)
    assert deterministic(tokens, [0, *path])["name"] == 0


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, 0.000001])
def test_nonfinite_positive_or_late_bad_rows(bad):
    a = np.full((257, 1025), ZERO)
    a[:, BLANK] = 0
    a[-1, 0] = bad
    with pytest.raises(ValueError):
        lattice.score(a, vocab(("Nexa",)))


@pytest.mark.parametrize(
    "arr",
    [
        np.empty((0, 1025)),
        np.zeros((1, 1024)),
        np.zeros((1025,)),
        np.zeros((1, 1025, 1)),
        np.zeros((1, 1025), dtype=np.int32),
        np.zeros((1, 1025)),
        np.full((1, 1025), ZERO),
        None,
    ],
)
def test_bad_matrix(arr):
    with pytest.raises(ValueError):
        lattice.score(arr, vocab(("Nexa",)))


@pytest.mark.parametrize(
    "tokens", [(), ["a"] * 1024, ("",) * 1024, (None,) * 1024, ("a",) * 1025]
)
def test_bad_vocabulary(tokens):
    with pytest.raises(ValueError):
        lattice.score(np.full((1, 1025), -math.log(1025)), tokens)


def test_normalization_rejects_logits_but_accepts_small_roundoff():
    tokens = vocab(("▁Nexa", "▁mesa", "irrelevant"))
    logp = np.full((1, 1025), ZERO)
    logp[0, :3] = np.log([0.125, 0.625, 0.25])
    logp += 3e-5
    assert lattice.score(logp, tokens)["name"] == pytest.approx(0.125, abs=1e-14)
    logp -= 1e-4
    with pytest.raises(ValueError, match="unnormalized"):
        lattice.score(logp, tokens)


def test_retains_tiny_mass_without_top_k_or_complement_subtraction():
    tokens = vocab(("nex", "a", "▁apaga"))
    logp = np.full((3, 1025), ZERO)
    logp[:, BLANK] = 0.0
    logp[np.arange(3), np.arange(3)] = math.log(1e-70)
    output = lattice.score(logp, tokens)
    assert math.isclose(output["name"], 1e-140, rel_tol=1e-12)
    assert math.isclose(output["off"], 1e-210, rel_tol=1e-12)


def test_no_reachable_events_or_role_for_unknown_ids():
    # Repeating unknown labels never creates an empty-text escape.
    logp = np.full((5, 1025), -math.log(1025))
    assert lattice.score(logp, ("<unk>",) * 1024) == dict.fromkeys(KEYS, 0.0)


def test_piece_can_close_both_words_before_its_suffix():
    tokens = vocab(("▁Néxa,▁encendé▁la", "▁mesa▁", "Dijo", "▁No"))
    path = [0, 1, 2, 3, BLANK] * 10
    assert deterministic(tokens, path) == dict(
        name=1.0, on=1.0, off=0.0, deny=0.0, compete=0.0
    )
    assert deterministic(tokens, [3, *path]) == dict.fromkeys(KEYS, 0.0)


def rich_tokens():
    """Synthetic Spanish alphabet with many alternative splits and word starts."""
    alphabet = "abcdefghijklmnñopqrstuvwxyzáéíóúü"
    ordered = dict.fromkeys(("<unk>", "▁", *alphabet, *",¿¡.!?:;…"))
    for word in sorted(ON | OFF | DENY | RIVALS | {"nexa", "neksa"}):
        for i in range(1, len(word) + 1):
            ordered["▁" + word[:i]] = None
            ordered[word[:i]] = None
            ordered[word[-i:]] = None
    random = np.random.default_rng(20261216)
    while len(ordered) < 1024:
        body = "".join(random.choice(list(alphabet), size=random.integers(2, 7)))
        ordered[("▁" if random.integers(2) else "") + body] = None
    assert len(ordered) == 1024
    return tuple(ordered)


def test_noncontiguous_dense_frame_posteriors_and_vocabulary_reuse():
    tokens = rich_tokens()
    rng = np.random.default_rng(17)
    logp = rng.uniform(0.001, 1, (140, 1025)).astype(np.float32)
    logp = np.log(logp / logp.sum(axis=1, keepdims=True))[::2]
    first = lattice.score(logp, tokens)
    assert 0 < sum(first[k] for k in ("off", "on", "deny")) < first["name"] < 1
    assert first == lattice.score(logp.copy(), tokens)
    assert lattice.score(logp, tuple(reversed(tokens))) != first
    assert first == lattice.score(logp, tokens)


def benchmark():
    """Measure only graph preparation and 1200 score calls using generated posterior rows."""
    rng = np.random.default_rng(20261216)
    tokens = rich_tokens()
    lattice._compile.cache_clear()
    start = time.perf_counter_ns()
    graph = lattice._compile(tokens)
    setup = (time.perf_counter_ns() - start) / 1e6
    costs = []
    checksum = 0.0
    for _ in range(1200):
        x = rng.standard_normal((70, 1025), dtype=np.float32)
        x[:, -1] += 6
        logp = x - np.log(np.exp(x).sum(axis=1, keepdims=True))
        start = time.perf_counter_ns()
        result = lattice.score(logp, tokens)
        costs.append((time.perf_counter_ns() - start) / 1e6)
        checksum += sum(result.values())
    costs.sort()
    return dict(
        setup_ms=setup,
        rows=len(costs),
        frames=70,
        graph_size=graph.size,
        edges=len(graph.sources),
        groups=len(graph.groups),
        numpy=np.__version__,
        score_s=sum(costs) / 1000,
        checksum=checksum,
        **{f"p{n}_ms": costs[(len(costs) * n + 99) // 100 - 1] for n in (50, 95, 99)},
    )


if __name__ == "__main__":
    print(json.dumps(benchmark(), sort_keys=True, allow_nan=False))
