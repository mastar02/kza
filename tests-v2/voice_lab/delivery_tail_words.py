"""FT82. Separate a missing tail observation from a changed scripted reading.

Use only authenticated synthetic receipts. The original three quality fields
are held fixed in the three greedy text interventions. No alternate words are
used to change a recorded wake, age, acoustic label, secondary read or grant.
"""

import json
import logging
import os
from pathlib import Path
import sys

import delivery_echo_run as echo
import delivery_tail_run as tails
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import journey_identity as identity
import phase_effects as effects
from phase_repeat_inputs import finite, unique
import phase_trials as control
import profile_stage as stage
import whisper_guard_inputs as adapters

TARGET = control.TARGET
REFERENCE = "6c9470738c42442caf7a27c9af5e8a33719e7e3d9634d27ab9edc2b4d4c41f86"
TAIL_TARGET = "a2e5f2442ae0e95828697259a9f06ba2836fe1dad9d250df67f453336eb77ce1"
PRODUCER = "e74f2c284ed24e8281201489f7536246d8efc8ba"
TAILS = {
    "forward": "460ad469210ea8d5487f6233a8680cdfe95a97f6835d580186ea34270315b22d",
    "reverse": "c8af3f046aa1d8066336c2e4bc42892d490dbad3bd7ceea6937c96757b11da7f",
}
ARMS = ("base", "wla1", "wla2")
VIEWS = (*effects.VIEWS, *ARMS)
FILES = (control.TABLE, *(f"{order}-{view}.jsonl" for order in TAILS for view in VIEWS))
FOLDER = "ft82-words1"
INDEX = control.INDEX


def _one_probe(proof, item):
    require(
        proof["eligible"] is True
        and proof["exact"] is True
        and proof["first"] in ("quiet", "continued", "unspecified")
        and proof["first_error"] is None
        and proof["delayed_poll"] is False,
        "ft82_probe",
    )
    status = proof["first"] if proof["first"] != "unspecified" else "unknown"
    require(item["command_tail"] in ("unknown", status), "ft82_known")
    return status


def _restore(root, panel, order, pin):
    cases, _, _, items, _ = panel
    keys, batches, plan = tails._schedule(panel, order)
    raw = tails.records._stored(
        tails._folder(root, order), pin, False, names=tails._parts(batches)
    )
    idx = stage.record(raw[INDEX], "ft82_index")
    identity.source(idx["source"])
    identity.binary(idx["binary"], tails.TEST)
    paths = [
        Path(m.__file__).resolve(strict=True)
        for m in (tails, echo, tails.scoring, tails.records, tails.observations)
    ]
    require(
        len(keys) == 312
        and len(cases) == 1204
        and all(p.parent == exp.LAB for p in paths)
        and idx["source"]["git"] == idx["binary"]["git"] == PRODUCER
        and idx["binary"]["sha256"] == TAIL_TARGET
        and idx["code"] == {p.name: exp.digest(p) for p in paths}
        and all(encode(idx[k]) == encode(v) for k, v in plan.items())
        and idx["assets"] == tails.acquisition.native_assets(root),
        "ft82_source",
    )
    rebuilt = tails._measure(root, None, None, panel, keys, batches, raw)
    require(raw == {**rebuilt, INDEX: encode(idx)}, "ft82_restore")
    return _probes(rebuilt[tails.PROOFS], keys, items)


def _probes(raw, keys, items):
    # FT68 deliberately commits the ordered pair list, not an object.
    # Reject duplicate members, non-finite fields, order or byte drift.
    try:
        rows = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=unique,
            parse_float=finite,
            parse_constant=finite,
        )
    except (ValueError, RecursionError, exp.Invalid):
        raise exp.Invalid("ft82_results") from None
    require(
        type(rows) is list
        and len(rows) == len(keys) == len(set(keys))
        and all(
            type(x) is list and len(x) == 2 and type(x[0]) is str and type(x[1]) is dict
            for x in rows
        )
        and [k for k, _ in rows] == keys
        and encode(rows) == raw,
        "ft82_keys",
    )
    return {k: _one_probe(row, items[k]) for k, row in rows}


def _edits(read, direction, i):
    result = {}
    for arm in ARMS:
        text, ended = direction[arm][i]
        require(type(text) is str and type(ended) is bool, "ft82_truncation")
        # The empty string is mandatory for an unfinished greedy decoding.
        result[arm] = dict(read, text=text if ended else "")
        effects.words._read(result[arm])
    return result


def _join(grid, material):
    cases, ledger, _, items, passes = grid
    labels, layout, _, keys, columns = material
    require(
        encode(list(cases.values())) == encode(labels["ba1"])
        and len(set(keys)) == len(keys) == 3388
        and tuple(columns) == tuple(TAILS)
        and all(tuple(c) == ARMS for c in columns.values()),
        "ft82_order",
    )
    index = {k: i for i, k in enumerate(keys)}
    joined = {o: {} for o in TAILS}
    for k, entry in zip(cases, layout["ba1"], strict=True):
        loc = entry["native"]
        original = ledger[k]
        if not original:
            require(original is loc is items[k] is None, "ft82_missing")
            continue
        require(
            encode(loc)
            == encode(
                dict(
                    start=original["begin"],
                    end=original["end"],
                    key=original["key"],
                    closed=None,
                )
            ),
            "ft82_pcm",
        )
        (read,) = items[k]["reads"]
        for order in TAILS:
            group = passes[order][k]
            require(
                encode(group["native"]) == encode(read)
                and tuple(group) == effects.VIEWS[1:],
                "ft82_native",
            )
            joined[order][k] = group | _edits(read, columns[order], index[loc["key"]])
    return joined


def _load(root):
    grid = control.readings.load(root)
    keys, source, goals = effects._inventory(*grid[:4])
    anchor = control._stored(root / control.FOLDER, REFERENCE)
    origin = stage.record(anchor[INDEX], "ft82_control")
    require(
        origin["source"]["binary"] == TARGET
        and origin["readings"] == control.readings.TURBO,
        "ft82_binary",
    )
    obs = tails.observations.load(root)
    require(
        sha(
            encode(
                dict(
                    rows=[r._asdict() for r in obs],
                    report=tails.observations.report(obs),
                )
            )
        )
        == tails.OBSERVED,
        "ft82_observations",
    )
    panel = (*grid[:4], obs)
    states = {o: _restore(root, panel, o, pin) for o, pin in TAILS.items()}
    joined = _join(grid, adapters.load(root))
    require(
        len(keys) == 312
        and all(
            list(joined[o]) == keys and states[o].keys() == set(keys) for o in TAILS
        ),
        "ft82_volume",
    )
    return keys, grid, source, goals, states, joined, anchor, origin["inputs"]


def _batches(data):
    keys, (cases, _, baseline, items, _), source, _, states, joined, _, reference = data
    inputs, batches = {}, {}
    for order in TAILS:
        sequence = keys if order == "forward" else keys[::-1]
        for view in VIEWS:
            name = f"{order}-{view}.jsonl"
            payloads = {}
            for k in sequence:
                current = items[k]
                if view != "original":
                    current = dict(
                        current,
                        command_tail=states[order][k],
                        reads=[joined[order][k][view]],
                    )
                payloads[k] = echo.payload(
                    cases[k], baseline[k], current, control.MODEL
                )
            body = echo._batch(list(payloads.values()))
            if view in effects.VIEWS:
                # Restore the old label. The canonical FT78 batch checks the
                # identity of every other field before any new run starts.
                previous = []
                for k in sequence:
                    reads = payloads[k]["reads"]
                    previous.append(
                        echo.payload(
                            cases[k],
                            baseline[k],
                            dict(items[k], reads=reads),
                            control.MODEL,
                        )
                    )
                require(sha(echo._batch(previous)) == reference[name], "ft82_anchor")
            inputs[name] = sha(body)
            batches[order, view] = name, payloads, body
    return inputs, batches


def _score(data, results):
    keys, (cases, ledger, baseline, _, _), source, goals, states, joined, _, _ = data
    columns = {}
    for (order, view), scored in results.items():
        current = (
            source
            if view == "original"
            else {
                k: dict(
                    source[k],
                    command_tail=states[order][k],
                    reads=[joined[order][k][view]],
                )
                for k in keys
            }
        )
        rows = {k: scored[k] for k in keys}
        col = effects.effects._column(
            cases, baseline, current, goals, None, "original", rows
        )
        for k, bits in col.bits.items():
            bits["credited_effect"] = (
                bits["effect"]
                and rows[k]["hit"]
                and bits["coverage"]
                and not bits["risky"]
            )
            bits["unconfirmed_attempt"] = bits["attempted"] and not rows[k]["confirmed"]
        columns[order, view] = col
    across = {
        v: effects._across(columns["forward", v], columns["reverse", v]) for v in VIEWS
    }
    groups = effects.words._groups(cases, ledger, keys)
    action = {k for k, c in cases.items() if c["action"]}
    groups.update(
        action=action,
        holdout_action=groups["holdout"] & action,
        query_or_clarification=groups["request"] - action,
    )

    def group(members):
        ids = [k for k in keys if k in members]
        return dict(
            scheduled=len(members),
            delivered=len(ids),
            absent=len(members) - len(ids),
            coverage=len(members & groups["complete"]),
            added_observations={
                o: sum(states[o][k] != source[k]["command_tail"] for k in ids)
                for o in TAILS
            },
            views={v: effects._view(columns, across, v, ids) for v in VIEWS},
        )

    return dict(
        schema="synthetic-ft82-v1",
        synthetic_only=True,
        independent_validation=False,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        scripted=True,
        text_only=list(ARMS),
        greedy_scores_measured=False,
        groups={g: group(members) for g, members in groups.items()},
    )


def _files(root, binary, pin, saved):
    source, stamp = echo._target(binary, pin)
    data = _load(root)
    inputs, batches = _batches(data)
    files, scored = {}, {}
    for (order, view), (name, payloads, batch) in batches.items():
        raw = echo.execute(root, binary, stamp, batch) if saved is None else saved[name]
        if view == "original":
            require(raw == data[6][name], "ft82_replay")
        scored[order, view] = echo.evaluate(raw, data[1][0], payloads)
        files[name] = raw
    files[control.TABLE] = encode(_score(data, scored))
    require(
        len(files) == len(FILES)
        and all(0 < len(v) <= stage.LIMIT for v in files.values()),
        "ft82_size",
    )
    require(
        echo._target(binary, pin) == (source, stamp)
        and inputs == _batches(_load(root))[0]
        and echo._target(binary, pin) == (source, stamp),
        "ft82_drift",
    )
    files[INDEX] = encode(
        dict(
            schema="ft82-words-v1",
            source=source,
            synthetic_only=True,
            pilot=False,
            anchor=REFERENCE,
            probes=TAILS,
            decoder=adapters.READ,
            score=adapters.SCORE,
            n=len(data[0]),
            views=list(VIEWS),
            text_only=list(ARMS),
            model=control.MODEL,
            inputs=inputs,
            outputs={k: sha(v) for k, v in files.items()},
        )
    )
    return files


def _stored(folder, pin):
    return tails.records._stored(folder, pin, False, names=FILES)


def run(root, binary, pin, *, verify=None):
    require(
        identity.digest(pin)
        and pin == TARGET
        and (verify is None or identity.digest(verify)),
        "ft82_pins",
    )
    node = stage.private(root, folder=True)
    folder = root / FOLDER
    if verify is None:
        require(not os.path.lexists(folder), "ft82_new")
        stored = None
    else:
        stored = _stored(folder, verify)
    files = _files(root, binary, pin, stored)
    seal = sha(files[INDEX])
    require(os.path.samestat(node, stage.private(root, folder=True)), "ft82_root")
    if verify is None:
        stage.store_new(root, folder, files)
    else:
        require(verify == seal and files == stored, "ft82_replay")
    require(_stored(folder, seal) == files, "ft82_integrity")
    return seal


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("pin")
    parser.add_argument("--verify")
    args = parser.parse_args(argv)
    old = logging.root.manager.disable
    try:
        logging.disable(logging.CRITICAL)
        print(run(args.root, args.binary, args.pin, verify=args.verify))
        return 0
    except KeyboardInterrupt:
        return 130
    except exp.Invalid:
        print("ft82_invalid", file=sys.stderr)
        return 1
    except Exception:
        print("ft82_failed", file=sys.stderr)
        return 1
    finally:
        logging.disable(old)


if __name__ == "__main__":
    raise SystemExit(main())
