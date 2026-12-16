"""Synthetic BA3-R input checks. No real inventory, model or recordings."""

import json
from copy import deepcopy

import pytest

import p12_increment_inputs as src
from experiment import Invalid


def put(root, name, data):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return src.sha(data)


def lines(rows):
    return b"".join(json.dumps(r).encode() + b"\n" for r in rows)


@pytest.mark.parametrize(
    "fault, reason",
    [
        ("valid", None),
        ("pins", "identity"),
        ("file", "identity"),
        ("duplicate", "repeated_path"),
        ("commit", "brain"),
    ],
)
def test_inventory_checks_both_levels_and_brain(tmp_path, fault, reason):
    folder = tmp_path / "campaign"
    commit = "0" * 40 if fault == "commit" else src.BRAIN
    pins = {
        "commit": put(folder, "commit", (commit + "\n").encode()),
        "arm/receipt": put(folder, "arm/receipt", b"sample"),
    }
    index = "".join(f"{v}  {k}\n" for k, v in pins.items())
    if fault == "duplicate":
        index += index
    digest = put(folder, "output.pins", index.encode())
    if fault == "pins":
        put(folder, "output.pins", b"")
    if fault == "file":
        put(folder, "arm/receipt", b"changed")
    if reason is None:
        assert src.inventory(tmp_path, "campaign", digest) == pins
    else:
        with pytest.raises(Invalid, match=reason):
            src.inventory(tmp_path, "campaign", digest)


def test_indices_distinguish_clips_but_reject_repeated_rows():
    first = dict(id="a", clip=0)
    second = dict(id="a", clip=1)
    data = lines([first, second])
    assert src.mapping(data, True) == {("a", 0): first, ("a", 1): second}
    with pytest.raises(Invalid, match="duplicate"):
        src.mapping(data)
    with pytest.raises(Invalid, match="duplicate"):
        src.mapping(lines([first, first | dict(changed=True)]), True)
    with pytest.raises(Invalid, match="duplicate_json_field"):
        src.mapping(b'{"id":"a","clip":0,"data":{"x":1,"x":2}}', True)


@pytest.mark.parametrize("fault", ["valid", "rule", "model", "fit"])
def test_frozen_fit_and_artifacts(tmp_path, monkeypatch, fault):
    name = "placeholder"
    pin = put(tmp_path, "assets/ipa/" + name, b"inert")
    monkeypatch.setattr(src.ipa, "PINS", {name: pin})
    rule = dict(vars(src.RULE))
    if fault == "rule":
        rule["gap"] += 1
    fit = dict(fit=dict(selected=rule), artifacts=src.ipa.PINS)
    digest = put(tmp_path, "rc24c-ipa/run.json", lines([fit]))
    monkeypatch.setattr(src, "FIT", digest)
    if fault == "model":
        put(tmp_path, "assets/ipa/" + name, b"changed")
    if fault == "fit":
        put(tmp_path, "rc24c-ipa/run.json", b"{}")
    if fault == "valid":
        assert src.checked_models(tmp_path) == {name: tmp_path / "assets/ipa" / name}
    else:
        with pytest.raises(
            Invalid,
            match={"rule": "frozen_rule", "model": "model", "fit": "identity"}[fault],
        ):
            src.checked_models(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {},
        {"synthetic_only": 1},
        {"production_authorized_by_report": 0},
        {"baseline": "changed"},
        {"caches": {}},
    ],
)
def test_acoustic_projection_requires_frozen_synthetic_source(
    tmp_path, monkeypatch, changes
):
    monkeypatch.setattr(src, "inventory", lambda root, name, pin: pin)
    monkeypatch.setattr(src.front, "_frozen", lambda root: {})
    monkeypatch.setattr(src, "checked_models", lambda root: {})
    report = dict(
        baseline=src.front.SUMMARY,
        caches=src.front.ARCHIVES,
        synthetic_only=True,
        production_authorized_by_report=False,
        evidence={"tune": {}},
    )
    pin = put(tmp_path, "ba2-report-rc41ba2b1.json", lines([report | changes]))
    monkeypatch.setattr(src, "FRONT", pin)
    if changes:
        with pytest.raises(Invalid, match="projection"):
            src.verify_static(tmp_path)
    else:
        assert src.verify_static(tmp_path) == (
            src.CURRENT[1],
            src.EXTRA[1],
            {},
            report["evidence"],
            {},
        )


def test_bundle_binds_reads_and_receipts_to_their_own_arm(tmp_path, monkeypatch):
    monkeypatch.setattr(src.front.source, "bank", lambda _: ({}, None))
    sources = [
        "rc26proof1-tune/cases.jsonl",
        "rc25pre2-h90-tune/capture.jsonl",
        "rc26rb1/cur-tune/reads.jsonl",
        "rc25pre2-cur-tune/capture.jsonl",
        "rc26asr2-tune/reads.jsonl",
        "rc26br2-tune/capture.jsonl",
    ]

    def entry(root, name):
        return put(root, name, lines([dict(id="x", clip=0, tag=name)]))

    inputs = {name: entry(tmp_path, name) for name in sources}

    def receipts(arm, campaign):
        paths = [f"{arm}-tune/{p}.receipts.jsonl" for p in src.ba.PROFILES]
        return {name: entry(tmp_path / campaign, name) for name in paths}

    cur = receipts("cur", src.CURRENT[0])
    sub = receipts("sub", src.EXTRA[0])
    args = tmp_path, "tune", dict(inputs=inputs), cur, sub
    bank = src._bundle(*args)
    assert bank["cases"]["x"]["tag"] == sources[0]
    assert bank["h90"]["x"]["tag"] == sources[1]
    for arm, prefix, (reads, capture) in [
        ("current", "cur", sources[2:4]),
        ("subordinate", "sub", sources[4:]),
    ]:
        side = bank[arm]
        assert side["capture"]["x"]["tag"] == capture
        assert side["reads"]["x", 0]["tag"] == reads
        assert side["reads_sha256"] == inputs[reads]
        for mode in src.ba.PROFILES:
            assert (
                side["receipts"][mode]["x", 0]["tag"]
                == f"{prefix}-tune/{mode}.receipts.jsonl"
            )
    put(tmp_path / src.EXTRA[0], "sub-tune/silent.receipts.jsonl", b"{}")
    with pytest.raises(Invalid, match="identity"):
        src._bundle(*args)


# Keep the actual BA3-R reconciliation, crop ordering and PCM slicing. Replace
# the independent BA1/BA2 reports and waveform decoder with synthetic inputs.
PCM = bytes(range(256)) * 5
SWITCHES = [
    (True, "off", "Nexa, apagá la luz"),
    (True, "off", "Nexa, apagá la luz del ESCRITORIO."),
    (True, "on", "Nexa, prendé la luz"),
    (False, "off", "Nexa, apagá la luz"),
]


@pytest.fixture
def indices(monkeypatch):
    banks, rows, proof = {}, {}, {}
    for split, (_, _, actions, queries, controls) in src.ba.GRID.items():
        rows[split] = []
        captures, manifest = {}, {}
        banks[split] = dict(manifest=manifest, subordinate=dict(capture=captures))
        for i in range(actions + queries + controls):
            key = f"{split}-{i}"
            digest = src.sha(key.encode())
            request, expected, text = SWITCHES[i % len(SWITCHES)]
            manifest[key] = dict(
                request=request,
                expected=expected,
                text=text,
                sha256=digest,
                samples=len(PCM) // 2,
            )
            captures[key] = dict(sha256=digest, clips=[dict(start=40, end=500)])
            rows[split].append(
                dict(
                    id=key,
                    cohort="action",
                    origin="new",
                    sha256=digest,
                    clip_sha256=src.sha(PCM[80:1000]),
                    profiles={p: dict(drift=False) for p in src.ba.PROFILES},
                )
            )
        proof[split] = dict.fromkeys(manifest)

    prior = deepcopy(rows)
    old = dict(result=dict(rows=prior))
    frozen = deepcopy(proof)
    monkeypatch.setattr(src, "verify_static", lambda _: (None, None, old, frozen, None))
    monkeypatch.setattr(src.front, "_load", lambda root, old, split: proof[split])
    monkeypatch.setattr(src, "_bundle", lambda root, split, *_: banks[split])
    monkeypatch.setattr(src.ba, "report", lambda _: dict(rows=rows))
    monkeypatch.setattr(src.ipa.ctc, "read_pcm", lambda *_: PCM)
    return prior, rows, proof, banks, frozen


def test_load_selects_exact_samples_and_local_off_without_filtering(indices, tmp_path):
    _, rows, proof, samples = src.load(tmp_path)
    keys = [k for part in proof.values() for k in part]
    assert len(keys) == len(set(keys)) == 117
    assert samples == [src.Sample(key, PCM[80:1000]) for key in keys]
    assert [r["local_off"] for r in rows["tune"][:4]] == [True, False, False, False]


@pytest.mark.parametrize(
    "field", ["id", "cohort", "origin", "sha256", "clip_sha256", "drift"]
)
def test_load_rejects_changed_row(indices, tmp_path, field):
    prior, rows, *_ = indices
    if field == "drift":
        rows["guard"][1]["profiles"]["turn_off"]["drift"] = True
    else:
        prior["guard"][1][field] = "changed"
    with pytest.raises(Invalid, match="ordinary_drift"):
        src.load(tmp_path)


@pytest.mark.parametrize("shorter", [0, 1])
def test_load_requires_equal_index_lengths_in_both_directions(
    indices, tmp_path, shorter
):
    indices[shorter]["holdout"].pop()
    with pytest.raises(ValueError, match="zip"):
        src.load(tmp_path)


@pytest.mark.parametrize("replacement", [None, "guard-0"])
def test_load_requires_117_distinct_ids_across_splits(indices, tmp_path, replacement):
    prior, rows, proof, banks, frozen = indices
    # Change both indices together, so the grid check is the remaining barrier.
    for index in (prior, rows):
        row = index["holdout"].pop()
        if replacement:
            index["holdout"].append(row | dict(id=replacement))
    bank = banks["holdout"]
    for table in (
        proof["holdout"],
        frozen["holdout"],
        bank["manifest"],
        bank["subordinate"]["capture"],
    ):
        _, value = table.popitem()
        if replacement:
            table[replacement] = value
    with pytest.raises(Invalid, match="grid"):
        src.load(tmp_path)


@pytest.mark.parametrize(
    "fault, reason",
    [
        ("evidence", "acoustic_inputs"),
        ("reordered", "order"),
        ("other_wave", "changed_wave"),
        ("missing", "new_cut"),
        ("multiple", "new_cut"),
        ("cut", "new_cut"),
        ("bounds", "invalid_crop"),
        ("short", "short_pcm"),
    ],
)
def test_load_rejects_uncertified_intervals(indices, tmp_path, fault, reason):
    _, _, proof, banks, _ = indices
    key = "tune-0"
    manifest = banks["tune"]["manifest"]
    event = banks["tune"]["subordinate"]["capture"][key]
    clips = event["clips"]
    if fault == "evidence":
        del proof["tune"][key]
    if fault == "reordered":
        manifest[key] = manifest.pop(key)
    if fault == "other_wave":
        event["sha256"] = src.sha(b"other")
    if fault == "missing":
        clips.clear()
    if fault == "multiple":
        clips.append(clips[0].copy())
    if fault == "cut":
        clips[0]["leading_speech_cut"] = True
    if fault == "bounds":
        clips[0]["start"] = -1
    if fault == "short":
        manifest[key]["samples"] = clips[0]["end"] = len(PCM) // 2 + 1
    with pytest.raises(Invalid, match=reason):
        src.load(tmp_path)
