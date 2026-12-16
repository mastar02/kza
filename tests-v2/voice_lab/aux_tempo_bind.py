"""SV2-A. Project one substitution per unique synthetic tempo interval."""

from types import SimpleNamespace

import endpoint_reads as ep
import endpoint_report as report
import measure
import solo_nano as si3
from boundary_audit import read
from experiment import require
from hybrid_run import encode, sha
from rebind_reads import timing


def _coverage(rows, field, duration):
    wall = [r[duration] for r in rows]
    nonempty = [r["id"] for r in rows if r[field].strip()]
    return dict(
        waves_nonempty=len(set(nonempty)),
        clips_nonempty=len(nonempty),
        empty=len(rows) - len(nonempty),
        latency_ms=measure.percentiles(wall),
        maximum_ms=max(wall, default=None),
        at_budget=sum(ms >= 1800 for ms in wall),
    )


def _summary(events, rows):
    return dict(
        waves=len(events),
        unpublished=sum(not e["clips"] for e in events),
        deliveries=sum(len(e["clips"]) for e in events),
        tempo_waves=len({r["id"] for r in rows}),
        tempo_clips=len(rows),
        identical=sum(r["text"] == r["shadow"] for r in rows),
        changed=sum(r["text"] != r["shadow"] for r in rows),
        gained_nonempty=sum(
            bool(r["text"].strip()) and not r["shadow"].strip() for r in rows
        ),
        lost_nonempty=sum(
            bool(r["shadow"].strip()) and not r["text"].strip() for r in rows
        ),
        parakeet=_coverage(rows, "shadow", "shadow_ms"),
        nano=dict(
            _coverage(rows, "text", "latency_ms"),
            cpu_ms=measure.percentiles([r["cpu_ms"] for r in rows]),
        ),
    )


def _slots(events, columns):
    require(tuple(columns) == tuple(events) == ep.MODES, "sv2_arms")
    return {
        arm: report._slots(
            columns[arm], [(e["id"], i) for e in stream for i in range(len(e["clips"]))]
        )
        for arm, stream in events.items()
    }


def _measurement(signal, slot, spec, row, invoke, saved, samples, entries):
    a, b = spec["start"], spec["end"]
    pcm, pin = si3.crop(signal, SimpleNamespace(row=row, start=a, end=b), *slot)
    if invoke is not None:
        obs = invoke(pcm, pin)
        text, wall, cpu = obs["text"], obs["latency_ms"], obs["cpu_ms"]
    else:
        require(len(samples) < len(entries), "sv2_missing_time")
        _, wall, cpu = entries[len(samples)]
        text = saved["shadow"]
    require(
        type(text) is str
        and len(text.encode()) <= 16384
        and timing(wall)
        and wall > 0
        and timing(cpu)
        and sha(pcm) == pin,
        "sv2_observation",
    )
    # A stored cost can only accompany this exact slot, waveform, crop and
    # hypothesis. The report contains digests, never transcript strings.
    binding = sha(encode([slot, row["sha256"], a, b, pin, text]))
    samples.append([binding, wall, cpu])
    return dict(id=slot[0], samples=b - a, text=text, latency_ms=wall, cpu_ms=cpu)


def bind(bank, cases, events, baseline, *, invoke=None, candidate=None, entries=None):
    """The same emitter validates the stored arm bytes with the engine absent."""
    replay = invoke is None
    require(
        replay == (candidate is not None)
        and replay == (entries is not None)
        and (not replay or type(entries) is list),
        "sv2_stage",
    )
    original = _slots(events, baseline)
    saved = _slots(events, candidate) if replay else None
    changed = {arm: [] for arm in ep.MODES}
    columns = {arm: bytearray() for arm in ep.MODES}
    stats = {arm: [] for arm in ep.MODES}
    samples, observations = [], []
    for key, cur, h90 in zip(cases, events["cur"], events["h90"], strict=True):
        signal = None
        shared = {}
        case = cases[key]
        for arm, event in zip(ep.MODES, (cur, h90), strict=True):
            require(
                key == case["id"] == event["id"] and case["sha256"] == event["sha256"],
                "sv2_order",
            )
            clips = []
            for i, spec in enumerate(event["clips"]):
                slot = (key, i)
                row = original[arm][slot]
                require(
                    row["kind"] == spec["kind"] and row["shadow"] == spec["shadow"],
                    "sv2_mismatch",
                )
                if spec["kind"] == 5:
                    if signal is None:
                        signal = ep.pcm(read(bank / (key + ".wav"), 2**20), case)
                    # One immutable source per wave. Equal coordinates therefore
                    # select the same bytes, even when the ordinal differs.
                    span = (spec["start"], spec["end"])
                    if span not in shared:
                        obs = _measurement(
                            signal,
                            slot,
                            spec,
                            row,
                            invoke,
                            saved[arm][slot] if replay else None,
                            samples,
                            entries,
                        )
                        shared[span] = obs
                        observations.append(obs)
                    obs = shared[span]
                    stats[arm].append(
                        dict(obs, shadow=spec["shadow"], shadow_ms=spec["shadow_ms"])
                    )
                    spec = dict(spec, shadow=obs["text"])
                    row = dict(row, shadow=obs["text"])
                clips.append(spec)
                columns[arm].extend(encode(row))
            changed[arm].append(dict(event, clips=clips))
    result = {k: bytes(v) for k, v in columns.items()}
    require(all(len(v) <= ep.LIMIT for v in result.values()), "sv2_size")
    if replay:
        require(candidate == result and encode(samples) == encode(entries), "sv2_drift")
    # EA13 checks the whole geometry, all absent slots, reads and metadata.
    _, totals = ep.compare(cases, changed, bank, inputs=result)
    return (
        changed,
        result,
        dict(
            **totals,
            measurements=samples,
            unique_tempo=len(observations),
            interval_order_sha256=sha(encode([r[0] for r in samples])),
            unique_timing=si3.timing(observations),
            arms={k: _summary(events[k], stats[k]) for k in ep.MODES},
        ),
    )
