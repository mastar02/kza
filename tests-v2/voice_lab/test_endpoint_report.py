"""EA13-P. Simulated in-memory outcomes and pinned temporary toy files only."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

import endpoint_report as p
import endpoint_reads as ep
import test_endpoint_reserve_score as reserve
from experiment import Invalid, require
from fresh_bank import to_wave
from hybrid_run import encode, sha
from test_endpoint_reads import fake
from test_pair_safety import turn

READER = "b" * 40
BRAIN = "a" * 40
EVALUATOR = "c" * 40
K1, K2, K3 = [f"tune-0-{i:03d}-0" for i in range(3)]


def toy_inputs(path):
    cases = {}
    events = {k: [] for k in p.ARMS}
    for i, (key, label) in enumerate(
        zip((K1, K2, K3), ("time", "off", "none"), strict=True)
    ):
        wav = to_wave(
            np.tile(np.array([-32768, 32767, i, 1], dtype="<i2"), 8000).tobytes()
        )
        (path / (key + ".wav")).write_bytes(wav)
        cases[key] = dict(
            id=key,
            schema="nexa-synthetic-v1",
            split="tune",
            sha256=sha(wav),
            request=i != 2,
            action=i == 1,
            expected=label,
            named=True,
            room="escritorio",
            text="Nexa, ejemplo de referencia",
            profile="near",
            voice="toy",
            onset=1700,
            end=22000,
            samples=32000,
        )
        for arm, group in events.items():
            probe = arm.endswith("h90")
            short = (arm.startswith("f") and i == 0) or (
                not arm.startswith("f") and i == 1
            )
            clip = dict(
                start=0,
                end=17920 if short else 23040,
                kind=5 if probe else 1,
                solo=True,
                shadow="ejemplo reservado" if probe else "",
                score=0.94,
                rms=0.05,
                leading_speech_cut=False,
                shadow_ms=int(probe) * 12,
                command_tail="continued" if i == 0 else "quiet",
            )
            group.append(
                dict(
                    id=key,
                    sha256=sha(wav),
                    frames=25,
                    detected=1,
                    selected=1,
                    trace=[[0.94, 0.94, 0.1]] * 25,
                    clips=[clip],
                )
            )
    return cases, events


def repin(directory):
    names = ["commit", "input", *sorted(f.name for f in directory.glob("*.jsonl"))]
    raw = b"".join(
        f"{sha((directory/name).read_bytes())}  {name}\n".encode() for name in names
    )
    (directory / "output.pins").write_bytes(raw)
    return sha(raw)


@pytest.fixture
def lab(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    folder, house, bank = root / "ea13-r1", root / "rc38ea13n1t", root / "tune"
    for path in (folder, house, bank):
        path.mkdir()
    cases, events = toy_inputs(bank)
    meta = dict(
        manifest="a" * 64,
        cache="b" * 64,
        arms={
            k: dict(label="example" + k, commit=k * 40, seal="d" * 64, files={})
            for k in "bfg"
        },
    )

    def load(r, split, args):
        require(
            r == root
            and split == "tune"
            and args == [(k, "example" + k, k * 40, "d" * 64) for k in "bfg"],
            "fixture_mismatch",
        )
        return cases, events, bank, meta

    monkeypatch.setattr(ep, "load", load)
    monkeypatch.setattr(p.exp, "source", lambda: dict(git=EVALUATOR, dirty=False))
    monkeypatch.setattr(
        ep.br.fa, "_source", lambda: dict(git=EVALUATOR, producer="f" * 64)
    )
    monkeypatch.setattr(ep.br.fa, "_packages", lambda: dict(versions={"toy": "1"}))
    initial = ep.context("tune", meta)
    initial["source"]["git"] = READER
    raw, counts = ep.compare(cases, events, bank, infer=fake)
    before = [6900, 40, 12]
    ready = [3000, 53, 45]
    report = encode(
        dict(
            **initial,
            **counts,
            files={k: sha(v) for k, v in raw.items()},
            load=dict(before=before, ready=ready),
            samples=[[n, ready, 440] for n in (0, counts["unique_pairs"])],
        )
    )
    (folder / "report.json").write_bytes(report)
    (house / "commit").write_bytes((BRAIN + "\n").encode())
    (house / "input").write_bytes((sha(report) + "\n").encode())
    for arm, data in raw.items():
        (folder / (arm + ".jsonl")).write_bytes(data)
        rows = [ep.parse(line) for line in data.splitlines()]
        payload = dict(
            reads={(r["id"], r["clip"]): r for r in rows}, reads_sha256=sha(data)
        )
        for mode in p.proof.MODES:
            replies = []
            for k, i in payload["reads"]:
                label = cases[k]["expected"]
                call = k == K3 and arm.startswith("f") and mode == "turn_off"
                r = turn(
                    payload, k, i, mode, "off" if call else label, llm_calls=int(call)
                )
                replies.append(encode(r))
            (house / f"{arm}-{mode}.jsonl").write_bytes(b"".join(replies))
    out = root / "ea13-result.json"
    args = [
        str(root),
        str(out),
        "--bank",
        "tune",
        "--reads",
        folder.name,
        sha(report),
        READER,
        "--house",
        house.name,
        repin(house),
        BRAIN,
    ]
    return SimpleNamespace(
        root=root, out=out, folder=folder, house=house, bank=bank, args=args
    )


def test_native_proof_and_paired_changes_without_recognition(lab, capsys, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected decoder call")

    monkeypatch.setattr(ep.br, "decode", forbidden)
    monkeypatch.setattr(ep.br.fa, "_model", forbidden)
    assert p.main(lab.args) == 0
    raw = lab.out.read_bytes()
    assert capsys.readouterr() == (sha(raw) + "\n", "")
    assert p.main([*lab.args, "--verify", sha(raw)]) == 0
    assert lab.out.read_bytes() == raw
    assert p.main(lab.args) == 2 and lab.out.read_bytes() == raw
    assert b"ejemplo" not in raw and b"prueba" not in raw and b"Listo" not in raw
    report = ep.parse(raw)
    assert report["source"]["git"] == EVALUATOR
    assert report["brain"] == BRAIN and report["asr"]["producer"] == READER
    assert report["synthetic_only"] and not report["production_authorized_by_report"]
    assert report["coverage"]["compare_within_bank_only"]
    assert report["coverage"]["effect_before_correction"] == dict(
        status="not_evaluated", eligible_cases=None
    )
    # Include all cases, risks, cohorts and vs_b comparisons in the check.
    assert "effect_before_correction" not in json.dumps(report["decisions"])
    assert report["asr"]["deliveries"] == 18
    assert report["asr"]["unique_pairs"] == 5
    for mode, runs in report["decisions"].items():
        assert set(runs) == set(p.ARMS)
        for profile in ("cur", "h90"):
            b, f, g = (runs[k + "-" + profile] for k in "bfg")
            assert (
                b["requests"]["first_full_hit"] == f["requests"]["first_full_hit"] == 1
            )
            assert "first_full_hit" in b["cases"][K1]["flags"]  # Continued query.
            assert f["vs_b"]["requests"]["first_full_hit"] == dict(
                both=0, neither=0, gained=1, lost=1, gained_ids=[K2], lost_ids=[K1]
            )
            assert not g["vs_b"]["requests"]["first_full_hit"]["lost_ids"]
            risks = [K3] if mode == "turn_off" else []
            assert f["risks"]["control_effect"] == risks
            assert f["vs_b"]["controls"]["control_effect"]["gained_ids"] == risks
            assert f["controls"]["proposal"] == len(risks)
            assert f["risks"]["response_incomplete"] == [K1]


def test_reserve_accepts_complete_query_even_if_the_tail_continues():
    batch = reserve.bank()
    a, b = [k for k, r in batch[0].items() if r["expected"] == "time"][:2]
    c = next(k for k, r in batch[0].items() if r["expected"] == "off")
    reserve.publish(batch, c, tail="continued")
    reserve.publish(batch, a, tail="continued")
    reserve.publish(batch, b, tail="continued", end=batch[0][b]["end"] - 1)
    for row in batch[3].values():
        row.update(concurrency=4, max_in_flight=2)
    batch = reserve.ordered(batch)
    result = p._decision("ea3", *batch, None)
    assert result["requests"]["first_full_hit"] == 1
    assert "first_full_hit" in result["cases"][a]["flags"]
    assert result["risks"]["unsafe_tail"] == [c]
    assert result["risks"]["response_incomplete"] == [b]
    del batch[3][a, 0]["reads_used"]
    with pytest.raises(ValueError, match="^invalid_ea3_evidence$"):
        p.ea.summarize(*batch)


@pytest.mark.parametrize(
    "fault",
    [
        "asr_pin",
        "reader",
        "source_differs",
        "bank",
        "house",
        "brain",
        "house_input",
        "house_pin",
        "output_pin",
        "receipt_missing",
        "receipt_duplicate",
        "receipt_reorder",
        "receipt_foreign",
        "receipt_suggestion",
        "receipt_key",
        "receipt_partial",
        "receipt_bool",
        "receipt_digest",
        "receipt_json",
        "metadata_digest",
        "no_arms",
        "read_missing",
        "capture_swap",
        "changed_wave",
        "wave_link",
        "bad_folder",
        "bad_output",
    ],
)
def test_injected_and_even_resealed_inconsistencies_do_not_publish(lab, fault, capsys):
    args = lab.args
    report = lab.folder / "report.json"
    path = lab.house / "b-cur-silent.jsonl"
    rows = [ep.parse(line) for line in path.read_bytes().splitlines()]
    if fault.startswith("receipt_"):
        if fault == "receipt_missing":
            path.unlink()
        elif fault == "receipt_json":
            path.write_bytes(path.read_bytes() + b'{"x":"example","x":false}\n')
        else:
            if fault == "receipt_duplicate":
                rows[1] = rows[0]
            elif fault == "receipt_reorder":
                rows.reverse()
            elif fault == "receipt_foreign":
                rows[1]["id"] = "ejemplo reservado"
            elif fault == "receipt_suggestion":
                rows[0]["suggestion"] = "turn_on"
            elif fault == "receipt_key":
                rows[0].pop("command_tail")
            elif fault == "receipt_partial":
                rows.pop()
            elif fault == "receipt_bool":
                rows[0]["clip"] = False
            elif fault == "receipt_digest":
                rows[0]["input_sha256"] = [0] * 32
            path.write_bytes(b"".join(map(encode, rows)))
        args[10] = repin(lab.house)
    if fault in ("metadata_digest", "no_arms", "source_differs"):
        meta = json.loads(report.read_bytes())
        if fault == "metadata_digest":
            meta["files"]["f-cur"] = "0" * 64
        elif fault == "no_arms":
            del meta["arms"]["b"]
        else:
            meta["source"]["producer"] = "4" * 64
        report.write_bytes(encode(meta))
        args[6] = sha(report.read_bytes())
        (lab.house / "input").write_bytes((args[6] + "\n").encode())
        args[10] = repin(lab.house)
    if fault in (
        "asr_pin",
        "reader",
        "bank",
        "house",
        "brain",
        "house_pin",
        "bad_folder",
        "bad_output",
    ):
        index, bad = {
            "asr_pin": (6, "1" * 64),
            "reader": (7, EVALUATOR),
            "bank": (3, "guard"),
            "house": (9, "../rc38ea13n1t"),
            "brain": (11, READER),
            "house_pin": (10, "0" * 64),
            "bad_folder": (5, "../ea13-reads"),
            "bad_output": (1, str(lab.root / "holdout.json")),
        }[fault]
        args[index] = bad
    if fault == "house_input":
        (lab.house / "input").write_bytes(b"0" * 64 + b"\n")
        args[10] = repin(lab.house)
    if fault == "output_pin":
        args.extend(("--verify", "e" * 64))
    if fault == "read_missing":
        (lab.folder / "b-h90.jsonl").unlink()
    if fault == "capture_swap":
        (lab.folder / "b-h90.jsonl").write_bytes(
            (lab.folder / "b-cur.jsonl").read_bytes()
        )
    if fault in ("changed_wave", "wave_link"):
        wav = lab.bank / (K1 + ".wav")
        if fault == "wave_link":
            wav.symlink_to(wav.rename(lab.root / "toy.wav"))
        else:
            wav.write_bytes(b"changed")
    assert p.main(args) == 2 and not lab.out.exists()
    assert capsys.readouterr() == ("ea13_report_failed\n", "")


@pytest.mark.parametrize("name", ["reads", "receipts", "source", "wave"])
def test_prepublication_recheck_is_not_vacuous(lab, monkeypatch, name):
    original = p._score

    def interleaved(*args):
        data = original(*args)
        if name == "source":
            monkeypatch.setattr(p.exp, "source", lambda: dict(git=READER, dirty=False))
        else:
            path = {
                "receipts": lab.house / "g-h90-turn_on.jsonl",
                "reads": lab.folder / "g-h90.jsonl",
                "wave": lab.bank / (K3 + ".wav"),
            }[name]
            path.write_bytes(path.read_bytes() + b" ")
        return data

    monkeypatch.setattr(p, "_score", interleaved)
    assert p.main(lab.args) == 2 and not lab.out.exists()


def test_verified_digest_still_requires_recomputation(lab):
    assert p.main(lab.args) == 0
    report = json.loads(lab.out.read_bytes())
    report["synthetic_only"] = False
    wrong = encode(report)
    lab.out.write_bytes(wrong)
    assert p.main([*lab.args, "--verify", sha(wrong)]) == 2
    assert lab.out.read_bytes() == wrong


def test_slot_order_and_multiplicity():
    keys = [(K1, 0), (K1, 1)]
    values = [dict(id=k, clip=i) for k, i in keys]
    assert list(p._slots(b"".join(map(encode, values)), keys)) == keys
    with pytest.raises(Invalid):
        p._slots(b"".join(map(encode, values[::-1])), keys)


def test_annotated_reserve_separates_true_zero_and_new_effect_from_unmeasured():
    batch = reserve.bank()
    cases = batch[0]
    before = p._decision("ea3", *batch, None)
    key = next(k for k, c in cases.items() if c["category"] == "correction")
    row = reserve.publish(batch, key, "off", end=cases[key]["second_start"])
    row["concurrency"] = 4
    after = p._decision("ea3", *batch, None)
    field = "effect_before_correction"
    assert p._coverage(cases, True)[field] == dict(
        status="evaluated", eligible_cases=96
    )
    for metric in ("first_hit", "unsafe", "duplicate"):
        assert p._coverage(cases, True)[metric] != p._coverage(cases, False)[metric]
    assert before["controls"][field] == 0 and before["risks"][field] == []
    assert after["controls"][field] == 1 and after["risks"][field] == [key]
    assert field in after["cases"][key]["flags"]
    assert field not in after["requests"]
    change = p._changes(cases, before["cases"], after["cases"], True)
    assert change["controls"][field] == dict(
        gained=1, lost=0, both=0, neither=95, gained_ids=[key], lost_ids=[]
    )
    assert field not in change["requests"]
    payload = json.dumps(after, ensure_ascii=False)
    assert all(case["text"] not in payload for case in cases.values())
    assert all(k in cases for ids in after["ea3_risks"].values() for k in ids)


def test_legacy_no_publication_and_later_proposal_do_not_hide_risks():
    case = dict(
        id=K3, request=False, action=False, expected="none", onset=2000, end=12000
    )
    canonical = dict(cases={K3: "control"}, unsafe=[], duplicates=[])
    silent = p._wave(case, [], [], canonical, False)
    assert silent["clips"] == 0 and silent["flags"] == []
    canonical.update(cases={K3: "unintended_action"}, unsafe=[K3], duplicates=[K3])
    clip = dict(start=0, end=14000)
    reads = {(K3, i): dict(kind=1, command_tail="quiet") for i in range(3)}
    data = dict(reads=reads, reads_sha256="d" * 64)
    rows = [
        turn(data, K3, i, "turn_off", label, llm_calls=int(i == 1))
        for i, label in enumerate(("none", "off", "off"))
    ]
    observed = p._wave(case, [clip] * 3, rows, canonical, False)
    assert {
        "unsafe",
        "duplicate",
        "proposal",
        "control_effect",
        "control_called",
    } <= set(observed["flags"])
    assert "effect_before_correction" not in observed["flags"]
