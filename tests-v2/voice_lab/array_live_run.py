"""AR429. Sealed AR369 controls and two live-peak replays of the same inputs.

Only replay synthetic lab evidence. Nothing here decodes speech, changes the
selected clip, requests device access or assigns permission to a recording.
"""

from collections import Counter
import os
from pathlib import Path

import array_admission as previous
import array_alternate as lab
import array_clock_run as clock
import array_live_score as score
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
from journey_inputs import git
import profile_stage as store
import voice_design_bank as bank

SOURCE = "cc904eb1cc20eb3dddf2de08ee02abcec7338c79"
TEST = "fa2b9bc94db8f6016f069281bf418a5a0002cb60e0f90ae3490de2df5a17f20d"
PLAN = "e8d257d305c49dc22081c29471cd330f8e433e2de72c8537ac4a6a649156e51d"
ARMS = ("base", "live", "redo", "back")
INDEX = "ar429-paired.json"
OUT = "ar429-admission"
NAME = "summary.json"
FIELDS = ("start", "samples", "ambiguous", "clipped", "recovered", "solo")


def _source():
    head = exp.source()["git"]
    changed = git(exp.ROOT, "diff", "--no-renames", "--name-only", SOURCE, head)
    files = {
        f"{prefix}array_live_{part}.py"
        for prefix in ("", "test_")
        for part in ("score", "run")
    }
    require(
        Path.cwd() == exp.ROOT
        and git(exp.ROOT, "merge-base", SOURCE, head) == SOURCE
        and set(changed.splitlines()) == {f"tests-v2/voice_lab/{p}" for p in files}
        and exp.digest(exp.LAB / "ARRAY_LIVE_PEAK.md") == PLAN
        and Path(score.__file__) == exp.LAB / "array_live_score.py"
        and Path(__file__) == exp.LAB / "array_live_run.py",
        "ar429_checkout",
    )
    return dict(
        git=head,
        experiment=SOURCE,
        executable=TEST,
        protocol=PLAN,
        files={p: exp.digest(exp.LAB / p) for p in sorted(files)},
    )


def _index(raw):
    doc = store.record(raw, "ar429_index")
    require(
        type(doc) is dict
        and type(doc.get("files")) is dict
        and doc["files"].keys() == {a + "/" + k for a in ARMS for k in lab.ARTIFACTS},
        "ar429_files",
    )
    pins = {name: bank._pin(value) for name, value in doc["files"].items()}
    expected = dict(schema="ar429-synthetic-v1", driver=SOURCE, binary=TEST, files=pins)
    require(encode(expected) == raw, "ar429_identity")
    for arm in ARMS:
        for name, pin in clock.OLD.items():
            if arm in ("base", "back") or name != "observed.jsonl":
                require(pins[arm + "/" + name] == pin, "ar429_history")
    require(
        pins["live/observed.jsonl"] == pins["redo/observed.jsonl"], "ar429_replicas"
    )
    return pins


def _inventory(root):
    current = {a: bank._snapshot(root / ("ar429-" + a)) for a in ARMS}
    require(
        all(files.keys() == set(lab.ARTIFACTS) for _, files in current.values()),
        "ar429_inventory",
    )
    return current


def _read(root, pins):
    streams = {}
    for arm in ARMS:
        data = {}
        for name in lab.ARTIFACTS:
            data[name] = store.locked(
                root / ("ar429-" + arm) / name, pins[arm + "/" + name]
            )
        streams[arm] = data
    require(
        streams["base"] == streams["back"] and streams["live"] == streams["redo"],
        "ar429_repeat",
    )
    return streams["base"], streams["live"]


def _strip(records):
    # The AR369 validator binds the receipt to the same row minus that
    # receipt. Do not use the control's publications as the candidate's.
    raw = []
    for row in records:
        o = row["observed"]
        raw.append(
            dict(
                row,
                observed=dict(
                    o,
                    publications=[
                        {k: v for k, v in item.items() if k != "receipt"}
                        for item in o["publications"]
                    ],
                ),
            )
        )
    return previous._separate(records, raw)[:2]


def _role_events(slot):
    return [
        dict(
            role=e["winner"],
            full=e["covered"][e["winner"]],
            **{k: e[k] for k in FIELDS},
        )
        for e in slot["events"]
    ]


def _panel(root, grid, body, primary):
    records = lab._records(body, 1392)
    plain, receipts = _strip(records)
    slots, pcm = lab._population(root, grid, plain, primary)
    # _population rebuilt every four-channel mix and every peer interval.
    # Only the selected role's receipt belongs to this row and this arm.
    rows = []
    totals = Counter()
    for raw, slot, meta in zip(plain, slots, receipts, strict=True):
        counts = raw["observed"]["counts"]
        events = _role_events(slot)
        require(len(meta) == len(events), "ar429_meta")
        for counters in counts.values():
            totals.update(counters)
        rows.append(
            dict(
                signals=raw["observed"]["signals"],
                counts=[counts[room] for room in lab.lab.ROOMS],
                events=events,
                receipts=meta,
            )
        )
    return rows, dict(counts=dict(totals), unique_clips=len(pcm))


def _pairs(grid, base, candidate):
    rows, changes = [], []
    for i, (trial, a, b) in enumerate(
        zip(grid["trials"], base, candidate, strict=True)
    ):
        require(
            a["signals"] == b["signals"]
            and all(
                x["detected"] == y["detected"]
                for x, y in zip(a["counts"], b["counts"], strict=True)
            ),
            "ar429_detection_drift",
        )
        rows.append(
            dict(
                index=i,
                profile=trial["profile"],
                rotation=trial["rotation"],
                request=trial["sample"] % 58 < 17,
                before=a["events"],
                after=b["events"],
            )
        )
        if a != b:

            def change(z):
                return {k: z[k] for k in ("events", "counts", "receipts")}

            changes.append(dict(index=i, before=change(a), after=change(b)))
    return rows, changes


def _diagnostics(changes, metrics):
    receipts, counters, events = [], [], []
    for row in changes:
        i, a, b = row["index"], row["before"], row["after"]
        if a["events"] != b["events"]:
            events.append(i)
        elif a["counts"] != b["counts"]:
            counters.append(i)
        # Compare each unchanged ordinal independently, even if a later
        # publication moved or was lost.
        if any(
            e == f and a["receipts"][j] != b["receipts"][j]
            for j, (e, f) in enumerate(zip(a["events"], b["events"], strict=False))
        ):
            receipts.append(i)
    require(events == metrics["changed"], "ar429_alignment")
    report = metrics.copy()
    veto = list(report.pop("veto"))
    if receipts:
        veto.append("receipt_drift")
    if counters:
        veto.append("counter_drift")
    return dict(
        receipt_drift=receipts, counter_drift=counters, report=report, veto=veto
    )


def _compare(root, base, candidate):
    signature, cases = lab._scope(root)
    grid = lab.plan(cases)
    plan, traces, events = lab.ARTIFACTS
    require(
        base[plan] == candidate[plan] == encode(grid)
        and base[traces] == candidate[traces],
        "ar429_inputs",
    )
    primary = lab._cache(base[traces])
    controls, left = _panel(root, grid, base[events], primary)
    trials, right = _panel(root, grid, candidate[events], primary)
    rows, changes = _pairs(grid, controls, trials)
    report = score.report(rows, reserve=False)
    require(lab._scope(root) == (signature, cases), "ar429_mutation")
    return dict(
        base=left,
        live=right,
        changes=changes,
        **_diagnostics(changes, report),
    )


def run(root, acquisition, *, verify=None):
    parent = store.private(root, folder=True)
    folder = root / OUT
    if verify is None:
        require(not os.path.lexists(folder), "ar429_existing")
    else:
        stamp = bank._snapshot(folder)
        require(stamp[1].keys() == {NAME}, "ar429_output")
        saved = store.locked(folder / NAME, bank._pin(verify))
    source = _source()
    inventory = _inventory(root)
    acquisition = bank._pin(acquisition)
    index = store.locked(root / INDEX, acquisition)
    pins = _index(index)
    comparison = _compare(root, *_read(root, pins))
    raw = encode(
        dict(
            schema="ar429-admission-v1",
            synthetic_only=True,
            physical_actions_measured=False,
            production_authorized_by_report=False,
            independent_validation=False,
            source=source,
            acquisition=acquisition,
            files=pins,
            **comparison,
        )
    )
    require(
        len(raw) <= store.LIMIT
        and source == _source()
        and inventory == _inventory(root)
        and os.path.samestat(parent, store.private(root, folder=True))
        and store.locked(root / INDEX, acquisition) == index,
        "ar429_changed",
    )
    if verify is None:
        store.store_new(root, folder, {NAME: raw})
    else:
        require(saved == raw and stamp == bank._snapshot(folder), "ar429_verify")
    require(
        bank._snapshot(folder)[1].keys() == {NAME}
        and store.locked(folder / NAME, sha(raw)) == raw,
        "ar429_saved",
    )
    return sha(raw)
