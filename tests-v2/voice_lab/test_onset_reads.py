"""LP5-R rejects unbound fragments, changed captures and unstable replays."""

import copy

import pytest

import onset_reads as r


def clip():
    pcm = bytes(4 * r.lp.FRAME)
    return dict(
        start=0,
        end=r.lp.FRAME,
        pcm=r.sha(pcm),
        kind=1,
        score=r.lp.bits(0.99),
        rms=r.lp.bits(0),
        solo=True,
        cut=False,
        ambiguous=False,
    ), pcm


def run():
    brief = dict(p=1, served="digest", clips=[clip()[0], clip()[0]])
    return dict(
        id="guard-00-000",
        slots=[dict(run=1, p=1, served="digest")],
        runs=[dict(clips=[]), brief, dict(clips=[])],
    )


def test_selects_physical_run_once():
    record = run()
    record["slots"] *= 3
    assert list(r.identical(record, copy.deepcopy(record))) == [(1, record["runs"][1])]


@pytest.mark.parametrize(
    "case",
    (
        "control",
        "id",
        "changed",
        "order",
        "alias",
        "slot",
        "double",
        "same_pulse",
        "count",
    ),
)
def test_paired_artifact_guard(case):
    a = run()
    b = copy.deepcopy(a)
    if case == "control":
        a["runs"][-1]["clips"].append(clip()[0])
    if case == "id":
        b["id"] += "1"
    if case == "changed":
        b["runs"][1]["clips"][0]["cut"] = True
    if case == "order":
        b["runs"][1]["clips"][1]["rms"] = 1
    if case == "alias":
        b["runs"][1]["p"] = True
    if case == "slot":
        for record in [a, b]:
            record["slots"][0]["run"] = 2
    if case == "double":
        for record in [a, b]:
            record["runs"][1]["clips"].append(clip()[0])
    if case == "same_pulse":
        for record in [a, b]:
            record["slots"].append(dict(run=2, p=1, served="digest"))
            record["runs"].insert(2, record["runs"][1])
    if case == "count":
        b["runs"][1]["clips"].pop()
    with pytest.raises(r.exp.Invalid):
        list(r.identical(a, b))


def test_run_rechecks_trace_and_pcm(monkeypatch):
    ticks = [r.lp.Tick(0, 0, 0.0)] * 3
    entry = run()["runs"][1]
    entry.update(
        served=r.lp.served(ticks, 1),
        timeline=dict(published=2, dropped=0, selected=[0, 1]),
    )
    hits = []
    monkeypatch.setattr(
        r.verify, "timeline", lambda t, seq, scores, pulse: hits.append((scores, pulse))
    )
    monkeypatch.setattr(r.verify, "check_clip", lambda c, p, s, i: hits.append(i))
    r.check_run(entry, ticks, b"")
    assert hits == [([0, r.lp.bits(0.99), 0], 1), 0, 1]
    entry["clips"][0]["solo"] = False
    with pytest.raises(r.exp.Invalid):
        r.check_run(entry, ticks, b"")


@pytest.mark.parametrize(
    "k,v", [("p", 0), ("p", True), ("p", 3), ("served", "b"), ("clips", [])]
)
def test_run_rejects(k, v):
    e = dict(run()["runs"][1], timeline=dict(published=2, dropped=0))
    e[k] = v
    with pytest.raises(r.exp.Invalid):
        r.check_run(e, [r.lp.Tick(0, 0, 0.0)] * 3, b"")


def fragment(c, p, i=0):
    return r.fragment(c, i, p, "guard-94-000", 0, "guard-00-000", 2, 140)


def test_fragment_bounds_and_source():
    c, p = clip()
    n = r.lp.FRAME
    meta, raw = fragment(dict(c, start=n, end=2 * n, cut=True), b"x" * len(p) + p)
    assert raw == p and meta["leading_speech_cut"] is True and meta["samples"] == n
    assert meta["paired_source"] == dict(
        method="onset", index=0, origin="guard-00-000", run=2, pulse=140, pcm=c["pcm"]
    )
    assert (
        meta["rms"] == 0
        and meta["score"] == pytest.approx(0.99)
        and meta["shadow"] == ""
    )
    for delta in [dict(start=-1), dict(end=n + 1), dict(end=0), dict(pcm="a")]:
        with pytest.raises(r.exp.Invalid):
            fragment(dict(c, **delta), p)


def read(v=""):
    return dict(text=v, avg_logprob=-0.25, compression_ratio=1, no_speech_prob=0.01)


@pytest.mark.parametrize(
    "k,v",
    [
        ("avg_logprob", None),
        ("compression_ratio", float("nan")),
        ("no_speech_prob", 1.02),
        ("text", "ñ" * 8193),
        ("avg_logprob", False),
    ],
)
def test_bad_reads(k, v):
    with pytest.raises(r.exp.Invalid):
        r.first(dict(read(), **{k: v}))


def test_decodes_in_both_orders():
    pytest.importorskip("numpy")
    c, p = clip()
    other = b"\x00\x00\x00\x3f" + p[4:]
    clips = {0: fragment(c, p), 1: fragment(dict(c, pcm=r.sha(other)), other, 1)}
    order = []

    def reader(a):
        assert not a.flags.writeable
        order.append(float(a[0]))
        return dict(read(str(float(a[0]))), discarded="unused")

    first, times = r.decode(clips, reader, False)
    second, _ = r.decode(clips, reader, True)
    assert order == [0.0, 0.5, 0.5, 0.0] and first == second and times["n"] == 2
    assert b"unused" not in first
    clips[0] = (clips[0][0], other)
    with pytest.raises(r.exp.Invalid):
        r.decode(clips, reader, False)


def test_paths_and_seal(tmp_path, capsys):
    root = tmp_path.resolve()
    out = root / "lp5-test"
    r.directory(root, out)
    out.write_bytes(b"x")
    with pytest.raises(r.exp.Invalid):
        r.directory(root, out)
    assert r.bank_bytes(out, r.sha(b"x")) == b"x"
    with pytest.raises(r.exp.Invalid):
        r.bank_bytes(out, r.sha(b"y"))
    for loc in [root.parent / "lp5-escape", root / "other"]:
        with pytest.raises(r.exp.Invalid):
            r.directory(root, loc)
    args = [
        x for k in ["root", "plan", "a", "b", "output"] for x in ("--" + k, str(out))
    ]
    assert r.main(args) == 1
    assert capsys.readouterr().err == "lp5_read_failed\n"
