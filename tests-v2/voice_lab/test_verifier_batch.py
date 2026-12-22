"""WT455. Reopen synthetic receipts through the WT453 batch and column readers."""

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import test_verifier_clip as clips
import verifier_clip
import verifier_source as source

inventory = clips.inventory
sample = clips.sample
lab = clips.synthetic
wt = source.wt


@pytest.fixture
def column(sample, inventory, monkeypatch):
    # The three generated WAVs form a small schedule. Keep the entire BA1
    # label matrix for the real delta and count checks.
    summarize = wt.score.summarize
    monkeypatch.setattr(
        wt.score, "summarize", lambda _, xs: summarize(inventory[0], xs)
    )
    server = lab.server
    calls = []

    def collect(*records):
        calls.extend(records)
        return server(*records)

    monkeypatch.setattr(lab, "server", collect)

    def acquire(order="forward", fault=None):
        waves = [
            sample(lab.OFF, kind=1),
            sample(lab.FAR, kind=5, earlier=True),
            sample(lab.TIME, kind=None),
        ]
        root = waves[0][0]
        cases = {c["id"]: c for _, c, *_ in waves}
        rows = [r for _, _, r, *_ in waves]
        if order == "reverse":
            rows.reverse()
            calls.reverse()
        rpc = server(*calls)
        counts, _ = summarize(inventory[0], wt.prompt.analyze(root, cases, rows, rpc))
        if fault == "counter":
            counts["total"]["bits"]["command"] += 1
        if fault == "join":
            rpc["calls"][0]["text_sha256"] = "a" * 64
        if fault == "tie":
            rows[0]["events"][-1]["us"] = 12000
        if fault == "after":
            rows[0]["events"].append(dict(event="excluded_mode", body=2, us=12001))

        folder = root / f"wt136-p81-reference-{order[0]}0-base"
        folder.mkdir(mode=0o700)
        raw = b"".join(map(encode, rows))
        path = folder / wt.reader.RECEIPTS
        path.write_bytes(raw)
        path.chmod(0o600)
        options = dict(wt.inputs.DEFAULTS, order=order)
        doc = dict(
            journey=dict(
                options=options,
                source=dict(git=source.ORIGINAL),
                binary=dict(git=wt.PJ81),
            ),
            files={wt.reader.RECEIPTS: sha(raw), wt.reader.ASR: sha(encode(rpc))},
        )
        pin = sha(encode(doc))
        if fault == "order":
            rows.reverse()
        if fault == "digest":
            rpc["calls"].reverse()

        def verified(_, directory, seal, original, binary, *schedule):
            assert (directory, seal) == (folder, pin)
            assert schedule == ("base", "reference", order, 0)
            return cases, rows, rpc, doc

        monkeypatch.setattr(wt.reader, "verified", verified)
        column_options = options.copy()
        del column_options["batch"]
        side = dict(
            engine="base",
            options=column_options,
            acquisitions=[dict(pin=pin)],
            counts=counts,
        )
        return source._column(root, cases, {}, root, root / "inert", side)

    return acquire


@pytest.mark.parametrize("order", source.ORDERS)
def test_column_projects_the_matched_receipts_without_pcm(column, inventory, order):
    result = column(order)
    keys = [lab.OFF, lab.FAR, lab.TIME]
    assert list(result) == (keys if order == "forward" else keys[::-1])
    assert result[lab.TIME]["clip"] is None and not result[lab.TIME]["bits"]["command"]
    for key, kind, ms in ((lab.OFF, 1, 0), (lab.FAR, 5, 181)):
        row = result[key]
        assert row.keys() == {"bits", "condition", "clip"} and row["bits"]["command"]
        clip = row["clip"]
        assert clip.keys() == {"entry", "item", "shadow_ms"}
        raw = inventory[3][key][30 * clips.F : 56 * clips.F].tobytes()
        assert clip["entry"]["key"] == sha(raw)
        assert clip["entry"]["kind"] == clip["item"]["kind"] == kind
        assert clip["shadow_ms"] == ms
    assert b'"pcm":' not in encode(result)


@pytest.mark.parametrize(
    "fault,code",
    [
        ("counter", "wt453_recount"),
        ("order", "wt136_receipts"),
        ("digest", "wt453_batch"),
        ("join", "fj_rpc_mismatch"),
        ("tie", "wt453_bracket"),
        ("after", "wt453_bracket"),
    ],
)
def test_column_checks_both_seals_and_recomputed_evidence(column, fault, code):
    with pytest.raises(Invalid, match=code):
        column(fault=fault)


def test_recheck_pcm_before_removing_it(column, monkeypatch):
    original = verifier_clip.extract

    def changed(*args):
        clip = original(*args)
        return None if clip is None else dict(clip, pcm=clip["pcm"][:-1])

    monkeypatch.setattr(verifier_clip, "extract", changed)
    with pytest.raises(Invalid, match="wt453_pcm"):
        column()


@pytest.mark.parametrize(
    "fault,code", [("permuted", "wt453_ordinals"), ("bits", "wt453_recount")]
)
def test_column_rechecks_batch_projection_after_validation(
    column, monkeypatch, fault, code
):
    original = source._batch

    def changed(*args):
        rows = original(*args)
        if fault == "permuted":
            rows.reverse()
        else:
            # Preserve the original scored items and all aggregate counts.
            projected = rows[0][2]
            projected["bits"] = dict(projected["bits"], command=False)
        return rows

    monkeypatch.setattr(source, "_batch", changed)
    with pytest.raises(Invalid, match=code):
        column()
