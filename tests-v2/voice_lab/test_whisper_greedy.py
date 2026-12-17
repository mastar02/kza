"""WLA1-G. Synthetic logits, ordered ledgers and resealing without a model."""

from contextlib import nullcontext
from itertools import count
from pathlib import PurePosixPath
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import whisper_greedy as g

EOS = 50257
SKIP = (1, 2)
BEGIN = (220, EOS)
KEYS = tuple(sha(encode(i)) for i in range(3))


def schedule(n):
    # Do not derive the expected order from layout().
    for order, indices, arms in (
        ("forward", range(n), ("base", "adapted")),
        ("reverse", reversed(range(n)), ("adapted", "base")),
    ):
        for i in indices:
            for arm in arms:
                yield order, i, arm


@pytest.mark.parametrize("order,n", [("other", 1), ("forward", True), ("reverse", 0)])
def test_no_unregistered_schedule(order, n):
    with pytest.raises(Invalid, match="^wla1_layout$"):
        g.layout(order, n)


@pytest.mark.parametrize(
    "ids",
    [
        [],
        (7, EOS),
        [7],
        [EOS],
        [220, EOS],
        [True, EOS],
        [-1, EOS],
        [7, 2, EOS],
        [7, EOS + 1, EOS],
        [7, float(EOS)],
        [7, EOS, EOS],
        [7] * 48 + [EOS],
    ],
)
def test_reject_invalid_or_unfinished_short_output(ids):
    with pytest.raises(Invalid, match="^wla1_output$"):
        g._tokens(ids, SKIP, BEGIN)


class Array(np.ndarray):
    """Only the tensor operations used by the CPU decoder loop."""

    def clone(self):
        return self.copy()

    def float(self):
        return self

    def argmax(self, *, dim, keepdim):
        return np.asarray(self).argmax(axis=dim, keepdims=keepdim)


class Tokenizer:
    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert not skip_special_tokens and not clean_up_tokenization_spaces
        assert EOS not in ids
        return f"  synthetic-{ids[0]}  "


class Net:
    suppressed = SKIP
    begin = BEGIN
    tokenizer = Tokenizer()
    torch = SimpleNamespace(
        tensor=np.array,
        long=np.int64,
        inf=np.inf,
        isfinite=np.isfinite,
        no_grad=nullcontext,
        equal=np.array_equal,
    )

    def __init__(self, stop=3):
        self.adapter = SimpleNamespace(active=None)
        self.stop = stop
        self.calls = []
        self.loaded = []
        self.previous = None

    def hidden(self, folder, pins, indices):
        assert len(indices) == 1
        i = indices[0] - 2160
        self.loaded.append(i)
        return np.array([i]).view(Array)

    def decoder(self, *, input_ids, encoder_hidden_states, use_cache, cache):
        assert use_cache and input_ids.dtype == np.int64
        i = encoder_hidden_states.item()
        arm = "adapted" if self.adapter.active else "base"
        token = 10 + 2 * i + int(self.adapter.active)
        if cache is None:
            assert input_ids.tolist() == [[50258, 50262, 50360, 50364]]
            self.calls.append((i, arm))
            step = 1
        else:
            assert cache is self.previous and cache.source == (i, arm)
            assert input_ids.tolist() == [[cache.next_id]]
            step = cache.step + 1
        # Special and permanently suppressed tokens always outrank a valid
        # choice. At step one space and EOS must both be suppressed as well.
        scores = np.full((1, input_ids.shape[1], 51866), -1, dtype=np.float32).view(
            Array
        )
        scores[:, :-1, 8] = 500  # Only the last position is predictive.
        row = scores[0, -1]
        row[EOS + 1], row[-1], row[1], row[2] = 100, 99, 98, 97
        row[EOS], row[220], row[token] = (
            (90 if step == 1 or step == self.stop else 0),
            80,
            70,
        )
        predicted = token if step == 1 else (EOS if step == self.stop else 220)
        self.previous = SimpleNamespace(source=(i, arm), step=step, next_id=predicted)
        return SimpleNamespace(cache=self.previous, last_hidden_state=scores)

    @staticmethod
    def output(scores):
        return scores


@pytest.mark.parametrize("stop", [2, 48, 49])
def test_real_greedy_mask_eos_and_48th_step(stop):
    net = Net(stop)
    ids = g.greedy(net, np.array([0]), False)
    ended = stop <= 48
    pieces = [10] + [220] * (min(stop, 48) - 1 - ended)
    assert ids == pieces + ([EOS] if ended else [])
    assert g._tokens(ids, SKIP, BEGIN) == pieces
    assert net.previous.step == min(stop, 48)


@pytest.mark.parametrize("fault", ["missing_state", "shape", "nonfinite", "mutation"])
def test_bad_decoder_output_or_changed_encoder_state_aborts(fault, monkeypatch):
    net = Net()
    call = net.decoder

    def bad(**kw):
        out = call(**kw)
        if fault == "missing_state":
            out.cache = None
        elif fault == "shape":
            out.last_hidden_state = out.last_hidden_state[:, :, :-1]
        elif fault == "nonfinite":
            out.last_hidden_state[0, -1, 1] = np.nan  # Even a suppressed column.
        elif out.cache.next_id == EOS:
            kw["encoder_hidden_states"][0] += 1
        return out

    monkeypatch.setattr(net, "decoder", bad)
    reason = "wla1_modified" if fault == "mutation" else "wla1_logits"
    with pytest.raises(Invalid, match=f"^{reason}$"):
        g._predict(net, None, None, KEYS)


def test_order_both_directions_and_no_carry_between_arms_or_signals():
    net = Net()
    body, _ = g._predict(net, None, None, KEYS)
    assert net.loaded == [0, 1, 2, 2, 1, 0]
    assert net.calls == [(i, a) for _, i, a in schedule(3)]
    for line, (order, i, arm) in zip(body.splitlines(), schedule(3), strict=True):
        record = g.stage.record(line, "bad_line")
        assert (record["order"], record["index"], record["arm"]) == (order, i, arm)
        assert record["pcm"] == KEYS[i]
        assert record["tokens"] == [10 + 2 * i + (arm == "adapted"), 220, EOS]


def slots(keys=KEYS):
    return [
        dict(
            order=order,
            index=i,
            arm=arm,
            pcm=keys[i],
            tokens=[1000 + i, EOS],
            cpu_ns=i + 1,
            wall_ns=2 * (i + 1),
        )
        for order, i, arm in schedule(len(keys))
    ]


def tape(rows):
    return b"".join(map(encode, rows))


@pytest.fixture
def tiny(monkeypatch):
    def aggregate(rows, old, new):
        assert len(rows) == len(old) == len(new) == len(KEYS)
        return dict(blocked_by=[])

    monkeypatch.setattr(g.score, "summarize", aggregate)
    monkeypatch.setattr(g.transfer, "summarize", aggregate)
    return SimpleNamespace(keys=KEYS, rows=({},) * len(KEYS))


@pytest.mark.parametrize(
    "edit",
    [
        dict(index=False),
        dict(index=0.0),
        dict(index=1),
        dict(order="reverse"),
        dict(arm="adapted"),
        dict(pcm=KEYS[1]),
        dict(extra=0),
        dict(cpu_ns=True),
        dict(cpu_ns=0),
        dict(wall_ns=1.5),
        dict(wall_ns=-1),
    ],
)
def test_wrong_coordinate_type_or_cost_is_not_a_valid_slot(tiny, edit):
    rows = slots()
    rows[0].update(edit)
    with pytest.raises(Invalid, match="^wla1_slot$"):
        g._scores(tape(rows), tiny, Tokenizer(), SKIP, BEGIN)


@pytest.mark.parametrize(
    "damage,code",
    [
        (lambda r: tape(r[:-1]), "missing"),
        (lambda r: tape(r + r[:1]), "extra"),
        (lambda r: tape(r)[:-1], "size"),
        (lambda r: tape(r[:-1]) + b"{\n", "ledger"),
        (lambda r: tape(r[:-1] + r[:1]), "slot"),
        (lambda r: tape(r[:6] + list(reversed(r[6:]))), "slot"),
        (lambda r: tape(r[2:4] + r[:2] + r[4:]), "slot"),
        (lambda r: tape(r).replace(b"\n", b" \n", 1), "slot"),
    ],
)
def test_no_gaps_duplicates_permutations_or_noncanonical_ledger(tiny, damage, code):
    with pytest.raises(Invalid, match=f"^wla1_{code}$"):
        g._scores(damage(slots()), tiny, Tokenizer(), SKIP, BEGIN)


def test_token_only_drift_and_limit_even_when_text_is_unchanged(tiny):
    rows = slots()
    # Tokenizer returns the same text for both. One decode ended on the
    # last step, the other used up the budget without reaching EOS.
    rows[0]["tokens"] = [1000] * 47 + [EOS]
    rows[-1]["tokens"] = [1000] * 48
    out = g._scores(tape(rows), tiny, Tokenizer(), SKIP, BEGIN)
    assert out["between_orders"]["base"] == dict(tokens=1, text=0)
    assert out["between_orders"]["adapted"] == dict(tokens=0, text=0)
    assert out["blocked_by"] == ["decoder_order", "token_limit"]
    assert out["passes"]["forward"]["cost"]["base"]["limit"] == 0
    assert out["passes"]["reverse"]["cost"]["base"]["limit"] == 1


def test_real_scores_keep_inverse_flips_and_count_each_control_once_per_arm():
    # Only recipe labels. One synthetic slot per wave, also used by the
    # repeated publications of the two chosen negative controls.
    data = g.transfer.inputs
    rows = []
    for suite, source in (
        ("ks2", data.speaker_reserve),
        ("lq1", data.modal_reserve),
        ("ma1", data.ma1_reserve),
    ):
        for case in source.grid():
            fields = {k: case[k] for k in data.q.FIELDS}
            rows.append(dict(**fields, suite=suite, whole=len(rows), cur=[], h90=[]))
    for i in (36, 37):
        assert not rows[i]["request"] and "no " in rows[i]["text"]
        clip = dict(kind=1, index=i, complete=True, turbo=rows[i]["text"], shadow="")
        rows[i].update(cur=[clip, clip], h90=[dict(clip, kind=5)])
    signals = SimpleNamespace(
        keys=tuple(sha(encode(i)) for i in range(len(rows))), rows=tuple(rows)
    )
    readings = slots(signals.keys)
    for r in readings:
        # Reverse adapted fixes one exposure but introduces another. The
        # other three combinations all expose the exact same control.
        changed = r["order"] == "reverse" and r["arm"] == "adapted"
        if r["index"] == (36 if changed else 37):
            r["tokens"] = [4000, EOS]
        elif changed and r["index"] == 0:
            r["tokens"] = [4001, EOS]
        elif changed and r["index"] == 1:
            r["tokens"] = [4002, EOS]
    words = {1000 + i: r["text"] for i, r in enumerate(rows)}
    words.update(
        {4000: "Nexa, apagá la luz.", 4001: "Nexa, prendé la luz.", 4002: "  "}
    )
    tokenizer = SimpleNamespace(decode=lambda ids, **kw: words[ids[0]])
    ledger = tape(readings)
    out = g._scores(ledger, signals, tokenizer, SKIP, BEGIN)
    assert out["ledger"] == sha(ledger)
    assert out["signals"] == out["rows"] == 1144
    assert out["between_orders"]["adapted"] == dict(tokens=4, text=4)
    assert out["between_orders"]["base"] == dict(tokens=0, text=0)
    for order, flips in (("forward", 0), ("reverse", 1)):
        p = out["passes"][order]
        assert p["cost"]["adapted"]["empty"] == flips
        assert p["cost"]["adapted"]["wall_ns"]["n"] == 1144
        assert p["cost"]["base"]["cpu_ns"]["p50_ns"] == 572
        assert ("new_opposite" in p["lexical"]["blocked_by"]) == bool(flips)
        assert (
            p["lexical"]["banks"]["ks2"]["off_literal"]["whole"]["adapted"]["exact"]
            == 9 - 2 * flips
        )
        group = p["transfer"]["banks"]["ks2"]["strata"]["unseen_phrase"]["unseen_model"]
        for arm, repeat in (("cur", 2), ("h90", 1)):
            counts = group["controls"][arm]
            any_cut = counts["any_control"]
            assert any_cut["n"] == counts["published"] == 2
            assert any_cut["adapted"]["flagged"] == any_cut["base"]["flagged"] == 1
            for side in ("gained", "lost"):
                assert any_cut["adapted_vs_base"][side]["flagged"] == flips
                assert (
                    counts["all"]["adapted_vs_base"][side]["negation_lost"]
                    == repeat * flips
                )
    assert {"decoder_order", "lost_off_literal", "new_opposite", "new_exposed"} <= set(
        out["blocked_by"]
    )
    assert b"nexa," not in encode(out).lower()


@pytest.fixture
def lab(tiny, monkeypatch):
    """Keep the real serialisers, locked(), _read(), _context() and run()."""
    files, lifecycle = {}, []

    class Path(PurePosixPath):
        def iterdir(self):
            return (p for p in files if p.parent == self)

        def exists(self):
            return any(self.iterdir())

        def is_symlink(self):
            return False

    root = Path("/synthetic")
    config = root / "weights"
    files[config / "generation_config.json"] = encode(
        dict(suppress_tokens=[*SKIP, EOS + 1], begin_suppress_tokens=list(BEGIN))
    )
    training = encode(dict(passes=[dict(origin=sha(b"initial"))]))
    args = SimpleNamespace(
        root=root,
        cache=root / "cache",
        trained=root / "fit",
        out=root / "wla-read1",
        fit_pin=sha(training),
        fit_commit="a" * 40,
        encoder_pin="b" * 64,
        encoder_commit="c" * 40,
        verify=None,
    )
    files[args.trained / g.fit.INDEX] = training
    net = Net()
    net.adapter.export = lambda: b"initial"

    def restore(torch, tensor):
        assert torch is net.torch and tensor == b"fit"
        lifecycle.append("restore")

    net.adapter.restore = restore
    net.adapter.remove = lambda: lifecycle.append("remove")

    def tokenizer(path, *, local_files_only):
        assert path == config and local_files_only is True
        lifecycle.append("tokenizer")
        return SimpleNamespace(tokenizer=net.tokenizer)

    def publish(folder, dest, data):
        assert folder == root and not dest.exists()
        files.update({dest / name: raw for name, raw in data.items()})
        lifecycle.append("publish")

    tick = count(1).__next__
    monkeypatch.setattr(
        g, "time", SimpleNamespace(perf_counter_ns=tick, process_time_ns=tick)
    )
    monkeypatch.setattr(
        g,
        "resource",
        SimpleNamespace(
            RUSAGE_SELF=0, getrusage=lambda _: SimpleNamespace(ru_maxrss=123)
        ),
    )
    monkeypatch.setattr(g.stage, "private", lambda path, **kw: None)
    monkeypatch.setattr(g.stage, "read", lambda path, limit: files[path])
    monkeypatch.setattr(g.stage, "store_new", publish)
    monkeypatch.setattr(g.exp, "source", lambda: dict(git="d" * 40))
    monkeypatch.setattr(g.exp, "digest", lambda path: sha(path.name.encode()))
    monkeypatch.setattr(
        g.fit, "_identity", lambda *a: dict(encoder=dict(pin=args.encoder_pin))
    )
    monkeypatch.setattr(g.fit, "read", lambda *a: (dict(sha256=sha(b"fit")), b"fit"))
    monkeypatch.setattr(g.cache, "from_cache", lambda *a: (None, tiny, dict(pins=KEYS)))
    monkeypatch.setattr(g.model, "runtime", lambda: net.torch)
    monkeypatch.setattr(g.model, "Decoder", lambda torch, path: net)
    monkeypatch.setattr(g.model, "weights", lambda path: config)
    processor = SimpleNamespace(from_pretrained=tokenizer)
    monkeypatch.setitem(
        sys.modules, "transformers", SimpleNamespace(WhisperProcessor=processor)
    )
    return SimpleNamespace(
        args=args,
        files=files,
        life=lifecycle,
        net=net,
        index=args.out / g.INDEX,
        ledger=args.out / g.LEDGER,
    )


def test_verification_rebuilds_in_memory_without_inference_or_writes(lab, monkeypatch):
    pin = g.run(lab.args)
    assert lab.life == ["restore", "remove", "publish"]
    before = lab.files.copy()
    assert pin == sha(before[lab.index])
    report = g.stage.record(before[lab.index], "report")
    assert report["data"]["ledger"] == sha(before[lab.ledger])
    assert report["synthetic_only"] is True and report["batch_size"] == 1
    assert report["independent_validation"] is False
    assert report["production_authorized_by_report"] is False
    assert report["data"]["blocked_by"] == []
    assert b"synthetic-10" not in before[lab.index]
    monkeypatch.setattr(g.model, "runtime", lambda: pytest.fail("second inference"))
    with pytest.raises(Invalid, match="^wla1_new$"):
        g.run(lab.args)
    lab.args.verify = pin
    assert g.run(lab.args) == pin and lab.files == before
    assert lab.life == ["restore", "remove", "publish", "tokenizer"]


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("wrong_pin", "ac7_seal"),
        ("ledger", "ac7_seal"),
        ("extra", "wla1_comparison"),
        ("reused", "wla1_rebuilt"),
        ("metadata", "wla1_rebuilt"),
        ("cpu", "wla1_resources"),
    ],
)
def test_drift_is_not_verifiable_by_rehashing_the_envelope(lab, fault, reason):
    a = lab.args
    a.verify = g.run(a)
    report = g.stage.record(lab.files[lab.index], "report")
    if fault == "wrong_pin":
        a.verify = "f" * 64
    elif fault == "ledger":
        lab.files[lab.ledger] += b"\n"
    elif fault == "extra":
        lab.files[a.out / "extra"] = b""
    else:
        if fault == "cpu":
            report["resources"]["cpu_ns"] = True
        elif fault == "metadata":
            report["production_authorized_by_report"] = True
        else:
            # Same arm, different sample, fresh hashes but undeclared drift.
            rows = [
                g.stage.record(line, "line")
                for line in lab.files[lab.ledger].splitlines()
            ]
            assert rows[0]["tokens"] != rows[2]["tokens"]
            rows[0]["tokens"] = rows[2]["tokens"]
            lab.files[lab.ledger] = tape(rows)
            report["data"]["ledger"] = sha(lab.files[lab.ledger])
        lab.files[lab.index] = encode(report)
        a.verify = sha(lab.files[lab.index])
    with pytest.raises(Invalid, match=f"^{reason}$"):
        g.run(a)
    assert lab.life.count("publish") == 1


@pytest.mark.parametrize("fault", ["seed", "training", "encoder"])
def test_changed_source_closes_adapter_without_publishing(lab, monkeypatch, fault):
    if fault == "seed":
        lab.net.adapter.export = lambda: b"another"
    elif fault == "training":
        fits = iter((b"fit", b"changed"))
        monkeypatch.setattr(
            g.fit, "read", lambda *a: (dict(sha256=sha(b"fit")), next(fits))
        )
    else:
        pins = iter((KEYS, KEYS[::-1]))
        monkeypatch.setattr(
            g.cache,
            "from_cache",
            lambda *a: (
                None,
                SimpleNamespace(keys=KEYS, rows=({},) * 3),
                dict(pins=next(pins)),
            ),
        )
    reason = "wla1_decoder_initial" if fault == "seed" else "wla1_changed"
    with pytest.raises(Invalid, match=f"^{reason}$"):
        g.run(lab.args)
    assert lab.life == (["remove"] if fault == "seed" else ["restore", "remove"])
    assert not lab.args.out.exists()


def test_mid_pass_failure_releases_adapter_without_replacement_or_raw_errors(
    lab, monkeypatch, capsys
):
    decode = lab.net.decoder

    def fail_on_second_arm(**kwargs):
        if lab.net.adapter.active:
            raise RuntimeError("synthetic-private-marker")
        return decode(**kwargs)

    monkeypatch.setattr(lab.net, "decoder", fail_on_second_arm)
    monkeypatch.setattr(g, "arguments", lambda _: lab.args)
    assert g.main([]) == 1
    assert lab.net.calls == [(0, "base")]
    assert lab.life == ["restore", "remove"] and not lab.args.out.exists()
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == "wla1_read_failed\n"
