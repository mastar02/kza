"""EA4. No neural inference, playback or network calls."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import endpoint_reads as ep
import endpoint_text as t
import test_endpoint_reserve_score as reserve
from experiment import Invalid
from test_endpoint_reads import fake
from test_endpoint_report import repin, toy_inputs
from test_pair_safety import turn


@pytest.fixture
def grid(tmp_path, monkeypatch, source):
    root = tmp_path.resolve()
    cases, events = toy_inputs(root)
    for n, case in enumerate(cases.values()):
        case["item"] = n
    raw, _ = ep.compare(cases, events, root, infer=fake)
    monkeypatch.setattr(
        t.ep, "_inputs", lambda *a: (cases, events, raw, None, dict(report="a" * 64))
    )
    assert t.source() == source
    return root, cases, events, raw


@pytest.mark.parametrize("col", t.COLUMNS)
@pytest.mark.parametrize("kind,shadow", [(1, ""), (5, ""), (5, "   "), (5, "other")])
def test_no_new_vote_and_no_other_changes(grid, col, kind, shadow):
    _, cases, events, orig = grid
    case = next(iter(cases.values()))
    row = json.loads(orig["b-cur"].splitlines()[0])
    clip = dict(events["b-cur"][0]["clips"][0], kind=kind, shadow=shadow)
    row.update(kind=kind, shadow=shadow)
    before = deepcopy((case, clip, row))
    transformed, adapted, (whole, words, vote) = t.render(case, clip, row, col)
    assert whole and words == ("t" in col)
    assert vote == ("v" in col and kind == 5 and bool(shadow.strip()))
    expected = case["text"] if vote else shadow
    assert transformed == dict(clip, shadow=expected)
    reads = (
        [dict(r, text=case["text"]) for r in row["reads"]] if words else row["reads"]
    )
    assert adapted == dict(row, shadow=expected, reads=reads)
    assert before == (case, clip, row)


@pytest.mark.parametrize("edge", ("start", "end"))
def test_every_sample_matters(grid, edge):
    _, cases, events, orig = grid
    case = next(iter(cases.values()))
    row = json.loads(orig["b-h90"].splitlines()[0])
    clip = dict(events["b-h90"][0]["clips"][0], start=case["onset"], end=case["end"])
    assert t.render(case, clip, row, "tv")[-1] == (True, True, True)
    clip[edge] += 1 if edge == "start" else -1
    assert t.render(case, clip, row, "tv") == (clip, row, (False, False, False))


def test_seal_preserves_identities_and_partial_controls(grid):
    root, _, _, raw = grid
    out = root / "ea4-first"
    cases, cols, info, pin = t.select(root, out)
    assert info["schema"] == "nexa-ea4-words-v1"
    assert len(cols) == 8
    for m in t.NATIVE:
        assert raw["b-" + m] == cols[m + "-o"][-1]
    assert t.select(root, out, pin) == (cases, cols, info, pin)
    rows = [json.loads(line) for line in cols["h90-tv"][-1].splitlines()]
    assert rows[1]["shadow"] != "Nexa, ejemplo de referencia"
    assert rows[2]["shadow"] == cases[rows[2]["id"]]["text"]
    assert not cases[rows[2]["id"]]["request"]
    assert info["substitutions"]["h90-tv"] == dict(
        publications=3, whole=2, turbo=2, verifier=2
    )
    with pytest.raises(Invalid):
        t.select(root, out)
    with pytest.raises(Invalid):
        t.select(root, out, "0" * 64)
    (out / "cur-t.jsonl").write_bytes(b"{}\n")
    with pytest.raises(Invalid):
        t.select(root, out, pin)


@pytest.mark.parametrize(
    "failure,reason",
    [
        ("data", "unbound_read"),
        ("order", "ep_key"),
        ("slot", "ep_count"),
        ("directory", "text_path"),
        ("shadow", "unbound_read"),
        ("noncanonical", "text_original"),
    ],
)
def test_modified_input_rejected(grid, failure, reason):
    root, _, events, raw = grid
    folder = root / "ea4-first"
    if failure == "data":
        raw["b-cur"] = raw["b-cur"].replace(b'"rms":0.05', b'"rms":0.15')
    if failure == "order":
        events["b-cur"].reverse()
    if failure == "slot":
        raw["b-cur"] += raw["b-cur"].splitlines()[0] + b"\n"
    if failure == "directory":
        folder = root / "elsewhere"
    if failure == "shadow":
        events["b-h90"][0]["clips"][0]["shadow"] = "otro testigo"
    if failure == "noncanonical":
        raw["b-h90"] = b" " + raw["b-h90"]
    with pytest.raises(Invalid, match=f"^{reason}$"):
        t.select(root, folder)
    assert not folder.exists()


def test_empty_positions_stay_in_denominator(grid):
    _, cases, _, _ = grid
    k = list(cases)[1]
    evidence = {
        key: dict(flags=["first_full", "admitted"] if key == k else []) for key in cases
    }
    r = dict(cases=evidence, requests=dict(first_full=1, first_full_hit=0))
    tallies = t.tally(
        cases, r, {(k, 0): dict(multi_rate_gate=None, reason=None, admitted=True)}
    )
    assert tallies["items"] == {
        "0": {"n": 1},
        "1": {"n": 1, "first_full": 1, "admitted": 1},
    }
    assert tallies["first_full_decisions"] == dict(
        n=1,
        rejected=0,
        hits=0,
        admitted_without_hit=1,
        cells=[
            dict(
                reason=None,
                multi_rate_gate=None,
                admitted=True,
                first_full_hit=False,
                n=1,
                items={"1": 1},
            )
        ],
    )
    r["requests"]["first_full"] = 2
    with pytest.raises(Invalid):
        t.tally(
            cases,
            r,
            {} | {(k, 0): dict(multi_rate_gate="matched", reason=None, admitted=True)},
        )


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def source(monkeypatch):
    # Stand in only for Git status/HEAD so tests also run in dirty worktrees.
    # Hash the actual runners, bridge, EA4 module and committed protocol.
    git = {
        ("git", "rev-parse", "--verify", "HEAD"): "c" * 40,
        ("git", "status", "--porcelain", "--untracked-files=all"): "",
    }
    monkeypatch.setattr(t.exp, "version", lambda argv: git[tuple(argv)])
    return t.source()


def test_source_binds_real_protocol_and_module(source):
    lab = Path(__file__).resolve().parent
    assert source["protocol"] == digest(lab / "ENDPOINT_TEXT.md")
    assert source["text_module"] == digest(lab / "endpoint_text.py")
    for name in ("endpoint_report.py", "bridge_admission_score.py"):
        assert source["bridge"][name] == digest(lab / name)


@pytest.fixture
def house(tmp_path, monkeypatch, source):
    # Substitute only the historical EA13-P input bundle. Keep all 768 EA3
    # geometries, sparse deliveries, both real column transforms and all pins.
    root = tmp_path.resolve()
    out, folder = root / "ea4-check", root / "rc39eg-check"
    folder.mkdir(mode=0o700)
    raw, events = {}, {}
    for name in ("b-cur", "b-h90"):
        batch = reserve.bank()
        cases, capture, reads, _ = batch
        a, b = [k for k, c in cases.items() if c["expected"] == "time"][:2]
        control = next(k for k, c in cases.items() if c["category"] == "correction")
        for k in (a, a, b, control):
            cut = cases[k]["second_start"] if k == control else None
            reserve.publish(batch, k, secondary=name == "b-h90", end=cut)
        for (k, i), row in reads.items():
            for r in row["reads"]:
                r["text"] = "lectura sintética"
            if row["kind"] == 5:
                row["shadow"] = capture[k]["clips"][i]["shadow"] = "voto artificial"
        events[name] = list(capture.values())
        raw[name] = b"".join(map(t.encode, reserve.ordered(batch)[2].values()))

    def bundle(base, split, reader, original):
        assert (base, split, reader, original) == (root, "ea3", t.READER, t.HOUSE)
        return cases, events, raw, None, dict(report=t.READER[1])

    monkeypatch.setattr(t.ep, "_inputs", bundle)
    _, columns, report, seal = t.select(root, out)
    assert report["source"] == source and seal == digest(out / "report.json")
    (folder / "commit").write_text(source["git"] + "\n")
    (folder / "input").write_text(seal + "\n")
    # Scripted decisions, not predictions. In cur, T swaps which request
    # succeeds. H90 starts at zero and needs V. A simulated turn_off exposes
    # the clipped correction. Only clip zero may contribute to first_full.
    for arm in columns:
        path = out / (arm + ".jsonl")
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        payload = dict(
            reads={(r["id"], r["clip"]): r for r in rows},
            reads_sha256=digest(path),
        )
        winner = {
            "cur-o": a,
            "cur-v": a,
            "cur-t": b,
            "cur-tv": b,
            "h90-v": b,
            "h90-tv": b,
        }.get(arm)
        for mode in t.proof.MODES:
            replies = []
            for k, i in payload["reads"]:
                risk = k == control and mode == "turn_off"
                label = "off" if risk else "time" if k == winner and not i else "none"
                replies.append(t.encode(turn(payload, k, i, mode, label)))
            (folder / f"{arm}-{mode}.jsonl").write_bytes(b"".join(replies))
    return SimpleNamespace(
        root=root,
        out=out,
        folder=folder,
        target=root / (folder.name + ".json"),
        seal=seal,
        pin=repin(folder),
        ids=(a, b, control),
    )


def cli(capsys, *argv, expected):
    rc = t.main(list(map(str, argv)))
    captured = capsys.readouterr()
    assert rc == (0 if expected else 2)
    assert captured.err == "" and captured.out == (expected or "EA4 rejected") + "\n"


def test_score_cli_binds_the_house_and_recomputes_paired_changes(house, capsys):
    h = house
    fresh = h.root / "ea4-repeat"
    cli(capsys, h.root, fresh, expected=h.seal)
    assert digest(fresh / "report.json") == h.seal
    selection = [h.root, h.out, "--seal", h.seal]
    cli(capsys, *selection, expected=h.seal)
    args = [*selection, "--house", h.folder.name, h.pin]
    assert t.main(list(map(str, args))) == 0
    pin = digest(h.target)
    assert capsys.readouterr() == (pin + "\n", "")
    contents = h.target.read_text()
    report = json.loads(contents)
    assert report["schema"] == "nexa-ea4-decisions-v2"
    assert report["reads_sha256"] == h.seal and report["receipts_sha256"] == h.pin
    assert report["synthetic_only"] and report["counterfactual_only"]
    assert report["production_authorized_by_report"] is False
    assert set(report["decisions"]) == {"silent", "turn_on", "turn_off"}
    for mode, arms in report["decisions"].items():
        assert len(arms) == 8
        for summary in arms.values():
            assert summary["requests"]["n"] == summary["controls"]["n"] == 384
            assert len(summary["items"]) == 12
            assert sum(x["n"] for x in summary["items"].values()) == 384
            d = summary["first_full_decisions"]
            assert "first_full_gates" not in summary
            assert d["n"] == summary["requests"]["first_full"] == 2
            assert d["n"] == sum(c["n"] for c in d["cells"])
            assert d["n"] == d["rejected"] + d["admitted_without_hit"] + d["hits"]
            assert d["hits"] == summary["requests"]["first_full_hit"]
            for c in d["cells"]:
                assert c["n"] == sum(c["items"].values())
            for item, rollup in summary["items"].items():
                counts = [c["items"].get(item, 0) for c in d["cells"]]
                assert sum(counts) == rollup.get("first_full", 0)
                hits = sum(
                    c["items"].get(item, 0) for c in d["cells"] if c["first_full_hit"]
                )
                assert hits == rollup.get("first_full_hit", 0)
            corrections = summary["vs_original"]["controls"]["effect_before_correction"]
            assert sum(corrections.values()) == 96
            assert summary["risks"]["effect_before_correction"] == int(
                mode == "turn_off"
            )
        assert arms["cur-o"]["requests"]["first_full_hit"] == 1
        assert arms["h90-o"]["requests"]["first_full_hit"] == 0
        (disagreement,) = arms["h90-o"]["first_full_decisions"]["cells"]
        assert disagreement["n"] == 2 and not disagreement["admitted"]
        assert disagreement["multi_rate_gate"] == "tokens_disagree"
        assert disagreement["reason"] == "unverified_multi_rate_wake"
        assert {
            (
                c["multi_rate_gate"],
                c["reason"],
                c["admitted"],
                c["first_full_hit"],
                c["n"],
            )
            for c in arms["h90-v"]["first_full_decisions"]["cells"]
        } == {
            ("matched", "verified_multi_rate_query", True, True, 1),
            ("tokens_disagree", "unverified_multi_rate_wake", False, False, 1),
        }
        for arm, lost in (("cur-t", 1), ("h90-v", 0)):
            paired = arms[arm]["vs_original"]["requests"]["first_full_hit"]
            assert paired == dict(gained=1, lost=lost, neither=383 - lost, both=0)
    assert all(
        k not in contents
        for k in (
            *h.ids,
            "gained_ids",
            "lost_ids",
            "lectura sintética",
            "voto artificial",
        )
    )
    cli(capsys, *args, "--verify", pin, expected=pin)
    cli(capsys, *args, expected=None)
    cli(capsys, *args, "--verify", "0" * 64, expected=None)
    assert digest(h.target) == pin
    # Supplying the new hash of a tampered report must still fail recomputation.
    h.target.write_bytes(t.encode(report | {"synthetic_only": False}))
    with pytest.raises(Invalid, match="^text_modified$"):
        t.score(h.root, h.out, h.seal, h.folder.name, h.pin, digest(h.target))


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("reads_seal", "text_digest"),
        ("reads_bytes", "text_modified"),
        ("house_seal", "ea2_receipts"),
        ("receipt_bytes", "ea2_output_pins"),
        ("commit", "ea2_output_pins"),
        ("input", "ea2_output_pins"),
        ("foreign_column", "ea2_receipt_pin"),
        ("foreign_mode", "ea2_receipt_pin"),
        ("concurrency", "ea2_receipt_pin"),
        ("clip", "ep_key"),
        ("order", "ep_key"),
        ("missing", "ep_count"),
    ],
)
def test_house_rejects_changes_even_with_new_outer_pins(house, fault, reason):
    h = house
    path = h.folder / "cur-o-silent.jsonl"
    seal, pin = h.seal, h.pin
    if fault == "reads_seal":
        seal = "0" * 64
    elif fault == "reads_bytes":
        (h.out / "cur-o.jsonl").write_bytes((h.out / "cur-t.jsonl").read_bytes())
    elif fault == "house_seal":
        pin = "0" * 64
    elif fault == "receipt_bytes":
        path.write_bytes(path.read_bytes() + b"\n")
    else:
        if fault in ("input", "commit"):
            (h.folder / fault).write_text(
                "0" * (40 if fault == "commit" else 64) + "\n"
            )
        elif fault in ("foreign_column", "foreign_mode"):
            other = "cur-t-silent" if fault == "foreign_column" else "cur-o-turn_on"
            path.write_bytes((h.folder / (other + ".jsonl")).read_bytes())
        else:
            rows = [json.loads(line) for line in path.read_bytes().splitlines()]
            if fault == "order":
                rows.reverse()
            elif fault == "missing":
                rows.pop()
            elif fault == "clip":
                rows[0]["clip"] = False  # Equal to zero in Python, invalid on the wire.
            else:
                rows[0]["concurrency"] = 4.0
            path.write_bytes(b"".join(map(t.encode, rows)))
        pin = repin(h.folder)
        assert pin != h.pin
    with pytest.raises(Invalid, match=f"^{reason}$"):
        t.score(h.root, h.out, seal, h.folder.name, pin, None)
    assert not h.target.exists()


def test_cli_rejects_invalid_combinations_without_echoing_inputs(house, capsys):
    h = house
    base = [h.root, h.out]
    seal = ["--seal", h.seal]
    job = ["--house", h.folder.name, h.pin]
    for args in (
        job,
        ["--verify", "private-placeholder"],
        [*seal, "--verify", h.seal],
        ["--seal", "private-placeholder", *job],
        [*seal, "--house", "rc39eg/../private-placeholder", h.pin],
        [*seal, "--house", h.folder.name, "0" * 64],
        [*seal, *job, "--verify", "0" * 64],
    ):
        cli(capsys, *base, *args, expected=None)
    with pytest.raises(SystemExit) as exc:
        t.main([str(h.root), str(h.out), "--hous", "private-placeholder", h.pin])
    assert exc.value.code == 2
    message = capsys.readouterr()
    assert message.out == "" and message.err == "Opciones inválidas. Consultá --help.\n"
    assert not h.target.exists()


def test_cli_never_follows_directory_or_report_aliases(house, capsys):
    h = house
    alt = h.root / "ea4-link"
    alt.symlink_to(h.out, target_is_directory=True)
    with pytest.raises(Invalid, match="^text_path$"):
        t.select(h.root, alt, h.seal)
    cli(capsys, h.root, alt, "--seal", h.seal, expected=None)
    other = h.root / "rc39eg-link"
    other.symlink_to(h.folder, target_is_directory=True)
    args = [h.root, h.out, "--seal", h.seal, "--house"]
    with pytest.raises(Invalid, match="^text_house$"):
        t.score(h.root, h.out, h.seal, other.name, h.pin, None)
    cli(capsys, *args, other.name, h.pin, expected=None)
    assert not (h.root / "rc39eg-link.json").exists()
    h.target.symlink_to(h.out / "report.json")
    with pytest.raises(Invalid, match="^text_target$"):
        t.score(h.root, h.out, h.seal, h.folder.name, h.pin, h.seal)
    cli(capsys, *args, h.folder.name, h.pin, "--verify", h.seal, expected=None)
    assert digest(h.out / "report.json") == h.seal


@pytest.mark.parametrize(
    "fault,reason",
    [("size", "text_size"), ("report", "text_size"), ("source", "text_drift")],
)
def test_preflight_completes_before_creating_output(grid, monkeypatch, fault, reason):
    root, _, _, raw = grid
    folder = root / "ea4-preflight"
    if fault == "size":
        monkeypatch.setattr(t.proof, "MAX", max(map(len, raw.values())) + 1024)
        rows = [json.loads(line) for line in raw["b-h90"].splitlines()]
        rows[0]["reads"][0]["text"] += "a" * 4096
        raw["b-h90"] = b"".join(map(t.encode, rows))
    elif fault == "report":
        monkeypatch.setattr(t, "REPORT_MAX", 1)
    else:
        original = t.source()
        probe = iter([original, original | dict(git="d" * 40)])
        monkeypatch.setattr(t, "source", lambda: next(probe))
    with pytest.raises(Invalid, match=f"^{reason}$"):
        t.select(root, folder)
    assert not folder.exists()


def test_io_failure_preserves_partial_outputs_without_seal(grid, monkeypatch):
    root, _, _, raw = grid
    folder = root / "ea4-partial"
    publish = t.publish

    def interrupt(path, data):
        if path.name == "cur-t.jsonl":
            raise OSError("synthetic interruption")
        publish(path, data)

    monkeypatch.setattr(t, "publish", interrupt)
    with pytest.raises(OSError, match="synthetic interruption"):
        t.select(root, folder)
    assert list(folder.iterdir()) == [folder / "cur-o.jsonl"]
    assert (folder / "cur-o.jsonl").read_bytes() == raw["b-cur"]
    with pytest.raises(Invalid, match="^text_exists$"):
        t.select(root, folder)


@pytest.mark.parametrize(
    "fault", ["extra", "entry_removed", "foreign_dir", "late_extra"]
)
def test_reopening_requires_exact_inventory_without_consuming_extras(
    grid, monkeypatch, fault
):
    root, _, _, _ = grid
    folder = root / "ea4-inventory"
    seal = t.select(root, folder)[-1]
    extra = folder / ".other.jsonl"
    if fault == "entry_removed":
        (folder / "cur-tv.jsonl").unlink()
    elif fault == "foreign_dir":
        extra.mkdir()
    elif fault == "extra":
        extra.write_bytes(b"foreign")
    read = t.read

    def checked(path, cap):
        assert path != extra
        data = read(path, cap)
        if fault == "late_extra" and path.name == "h90-tv.jsonl":
            extra.write_bytes(b"foreign")
        return data

    monkeypatch.setattr(t, "read", checked)
    with pytest.raises(Invalid, match="^text_inventory$"):
        t.select(root, folder, seal)
    if fault in ("extra", "late_extra"):
        assert extra.read_bytes() == b"foreign"


@pytest.mark.parametrize(
    "entry,reason",
    [("extra.jsonl", "text_inventory"), ("cur-o.jsonl", "text_modified")],
)
def test_initial_publish_rechecks_siblings_before_writing_seal(
    grid, monkeypatch, entry, reason
):
    root, _, _, _ = grid
    folder = root / "ea4-interference"
    publish = t.publish

    def interfere(path, data):
        publish(path, data)
        if path.name == "h90-tv.jsonl":
            (folder / entry).write_bytes(b"foreign")

    monkeypatch.setattr(t, "publish", interfere)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        t.select(root, folder)
    assert (folder / entry).read_bytes() == b"foreign"
    assert not (folder / "report.json").exists()


@pytest.mark.parametrize(
    "entry,reason",
    [("extra.jsonl", "text_inventory"), ("cur-o.jsonl", "text_modified")],
)
def test_house_rechecks_read_inventory_at_close(house, monkeypatch, entry, reason):
    h = house
    assess = t.assess

    def drift(*args):
        result = assess(*args)
        (h.out / entry).write_bytes(b"foreign")
        return result

    monkeypatch.setattr(t, "assess", drift)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        t.score(h.root, h.out, h.seal, h.folder.name, h.pin, None)
    assert not h.target.exists()


def test_effective_reasons_remain_distinct_even_when_the_gate_and_admission_match():
    calls = [
        ("speech_continued", False, False),
        ("busy_recovery", False, False),
        ("speech_continued", False, False),
        ("verified_multi_rate_query", True, True),
        ("verified_multi_rate_query", True, False),
        (None, False, False),
        ("private_code_13", False, False),
        ("speech_continued", False, False),
    ]
    cases, evidence, receipts = {}, {}, {}
    for i, (reason, admitted, hit) in enumerate(calls):
        key = f"synthetic_key_{i}"
        cases[key] = dict(request=True, item=i // 2)
        flags = ["first_full"]
        if admitted:
            flags.append("admitted")
        if hit:
            flags.extend(["first_hit", "first_full_hit"])
        evidence[key] = dict(flags=flags)
        receipts[key, 0] = dict(
            reason=reason,
            multi_rate_gate="matched" if i < 7 else None,
            admitted=admitted,
        )
    result = dict(
        cases=evidence, requests=dict(first_full=len(calls), first_full_hit=1)
    )
    data = t.tally(cases, result, receipts)
    decisions = data["first_full_decisions"]
    assert decisions["n"] == 8 and decisions["rejected"] == 6
    assert decisions["hits"] == decisions["admitted_without_hit"] == 1
    (primary,) = (c for c in decisions["cells"] if c["multi_rate_gate"] is None)
    assert primary == dict(
        reason="speech_continued",
        multi_rate_gate=None,
        admitted=False,
        first_full_hit=False,
        n=1,
        items={"3": 1},
    )
    assert {
        (c["reason"], c["admitted"], c["first_full_hit"]): c["items"]
        for c in decisions["cells"]
        if c["multi_rate_gate"] == "matched"
    } == {
        ("speech_continued", False, False): {"0": 1, "1": 1},
        ("busy_recovery", False, False): {"0": 1},
        ("verified_multi_rate_query", True, True): {"1": 1},
        ("verified_multi_rate_query", True, False): {"2": 1},
        (None, False, False): {"2": 1},
        ("other", False, False): {"3": 1},
    }
    assert t.encode(data) == t.encode(
        t.tally(dict(reversed(cases.items())), result, receipts)
    )
    assert not any(s in t.encode(data) for s in (b"private_code", b"synthetic_key"))
    result["requests"]["first_full_hit"] = 2
    with pytest.raises(Invalid, match="^text_denominator$"):
        t.tally(cases, result, receipts)


@pytest.mark.parametrize(
    "changes,hit",
    [
        ({"admitted": 1}, False),
        ({"admitted": False}, True),
        ({"reason": ["private"]}, False),
        ({"multi_rate_gate": "private"}, False),
    ],
)
def test_invalid_decision_cannot_become_a_result(changes, hit):
    row = dict(reason=None, multi_rate_gate=None, admitted=True) | changes
    with pytest.raises(Invalid, match="^text_decision$"):
        t._decision_key(row, hit)


def test_later_admission_cannot_relabel_a_matched_rejection(house):
    h = house
    path = h.folder / "h90-o-silent.jsonl"
    rows = list(map(json.loads, path.read_bytes().splitlines()))
    a, b, _ = h.ids
    indexed = {(r["id"], r["clip"]): r for r in rows}
    indexed[a, 0].update(multi_rate_gate="matched", reason="busy_recovery")
    for slot in ((a, 1), (b, 0)):
        indexed[slot].update(
            admitted=True,
            multi_rate_gate="matched",
            reason="verified_multi_rate_query",
            path="PATH_TYPE_FAST_TIME",
            reply="Respuesta sintética incorrecta",
            playback="completed",
        )
    path.write_bytes(b"".join(map(t.encode, rows)))
    pin = repin(h.folder)
    t.score(h.root, h.out, h.seal, h.folder.name, pin, None)
    data = h.target.read_bytes()
    summary = json.loads(data)["decisions"]["silent"]["h90-o"]
    assert summary["requests"]["admitted"] == 2
    d = summary["first_full_decisions"]
    assert d["n"] == 2 and d["hits"] == 0
    assert d["rejected"] == d["admitted_without_hit"] == 1
    assert {(c["reason"], c["admitted"]) for c in d["cells"]} == {
        ("busy_recovery", False),
        ("verified_multi_rate_query", True),
    }
    assert b"Respuesta" not in data


def test_new_evaluator_cannot_take_another_commits_selection(house, monkeypatch):
    h = house
    monkeypatch.setattr(
        t.exp, "version", lambda argv: "d" * 40 if argv[1] == "rev-parse" else ""
    )
    with pytest.raises(Invalid, match="^text_modified$"):
        t.score(h.root, h.out, h.seal, h.folder.name, h.pin, None)
    assert not h.target.exists()
    assert digest(h.out / "report.json") == h.seal


def test_no_whole_first_publications_means_no_decision_cells():
    cases = {"a": dict(request=True, item=0), "b": dict(request=True, item=1)}
    result = dict(
        requests=dict(first_full=0, first_full_hit=0),
        cases={
            "a": dict(flags=["published", "first_early", "first_hit", "admitted"]),
            "b": dict(flags=[]),
        },
    )
    summary = t.tally(cases, result, {})
    assert summary["first_full_decisions"] == dict(
        n=0, rejected=0, admitted_without_hit=0, hits=0, cells=[]
    )
    assert summary["items"]["0"]["first_hit"] == 1
    assert summary["items"]["1"] == {"n": 1}
