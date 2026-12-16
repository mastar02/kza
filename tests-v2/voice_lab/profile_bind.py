"""AC7. Bind the first Turbo reading to its original synthetic delivery."""

from dataclasses import replace
from functools import partial
from pathlib import Path

import activity_pcm as ac
import aux_tempo
import bridge_reserves
import endpoint_reads as ep
import factor_reads as fa
import q17_inputs as q
import spanish_adapter_inputs as sc
import transition_report as tr
from experiment import Invalid, require
from fresh_bank import to_wave
from hybrid_run import encode, sha
from signal_views import pcm_units

# sha(encode(streams)) from the sealed TR1 captures, before conversion to
# per-id dicts. Q17 only exposes a *combined* KS2/LQ1 schedule digest.
EVENTS = {
    "ks2": "e865cee8015568c39b407ac9861231462a8323d757a985c3ebf549cd8bf6d42d",
    "lq1": "ed7ee7ee71fe8eadad2c2cfdec5008f65c77ea902b13a958ff683c67f824f487",
    "ma1": "4fc5ec3d8cec7c4340e53d278e19fa3ed4b8c58969b5e292874789293bc9a46b",
}
PAIR = ("reads", "cpu_ms", "latency_ms", "reread_ms", "reread_padding_ms")


def _suite(suite):
    require(type(suite) is str and suite in ac.SIZES, "ac7_suite")
    require(
        q.ARMS == tr.ARMS
        and tuple(aux_tempo.FIXTURES) == tuple(q.SIZES)
        and all(type(v) is tuple and len(v) == 2 for v in aux_tempo.FIXTURES.values())
        and q._contract() == q.PIN,
        "ac7_contract",
    )


def _unpack(history):
    require(type(history) is tuple and len(history) == 3, "ac7_tuple")
    return history


def _encoded(value):
    # Only classify malformed input while serializing the supplied evidence.
    # An internal failure of Q17 or the binder must remain distinguishable.
    try:
        return encode(value)
    except (TypeError, ValueError, RecursionError):
        raise Invalid("ac7_evidence") from None


def historical(root: Path, suite: str):
    """Open exactly the TR1 fixtures behind SC2, without any inference."""
    _suite(suite)
    sc._root(root)
    if suite == "ma1":
        fixture, _ = sc._fixture()
    else:
        fixture = replace(
            aux_tempo.FIXTURES[suite][0],
            inputs=partial(bridge_reserves.historical_inputs, suite=suite),
        )
    require(fixture.bank == suite, "ac7_fixture")
    history = _unpack(tr._frozen(root, fixture))
    require(sha(_encoded(history[1])) == EVENTS[suite], "ac7_events")
    return history


def _observations(data, observations):
    # AC5 pins the entire population, even for a one-bank comparison.
    selected = ac.inventory(data)
    require(
        type(observations) is dict
        and all(type(i) is int and 0 <= i < len(data.pcm) for i in observations)
        and observations.keys() == selected.keys(),
        "ac7_indices",
    )
    for i, text in selected.items():
        profiles = observations[i]
        require(
            type(profiles) is dict and profiles.keys() == set(ac.PROFILES),
            "ac7_profiles",
        )
        for entry in profiles.values():
            require(
                type(entry) is dict and entry.keys() == {"obs", "timing"}, "ac7_cell"
            )
            try:
                fa._cell(entry["obs"], entry["timing"])
            except UnicodeEncodeError:
                raise Invalid("ac7_evidence") from None
            require(0 <= entry["obs"]["no_speech_prob"] <= 1, "ac7_probability")
        require(profiles["neutral"]["obs"]["text"] == text, "ac7_reference")


def _source(data, suite, historical_tuple):
    cases, events, columns = _unpack(historical_tuple)
    rows = [row for row in data.rows if row["suite"] == suite]
    bank = data.meta["banks"][suite]
    require(
        type(cases) is type(events) is type(columns) is dict
        and len(cases) == len(rows) == sc.SIZES[suite]
        and list(cases) == [r["id"] for r in rows]
        and sha(b"".join(map(_encoded, cases.values()))) == bank["manifest_sha256"]
        and tuple(events) == tuple(columns) == q.ARMS
        and all(type(stream) is list for stream in events.values())
        and sha(_encoded(events)) == EVENTS[suite]
        and all(type(raw) is bytes for raw in columns.values())
        and {a: sha(raw) for a, raw in columns.items()} == bank["columns_sha256"],
        "ac7_source",
    )
    events, slots = bridge_reserves.bind(cases, events, columns)
    return rows, cases, events, slots, columns


def _wave(data, row, case, events, slots):
    # Rebuild first appearances locally, then translate back to the global
    # SC2 ordinals. Keep at most one wave's temporary interval copies.
    base = row["whole"]
    require(type(base) is int and 0 <= base < len(data.pcm), "ac7_ordinal")
    wave = data.pcm[base]
    wav = to_wave(pcm_units(wave).astype("<i2").tobytes())
    require(sha(wav) == case["sha256"], "ac7_wave")
    signals = []
    actual = q._row(row["suite"], case, events.values(), slots, wave, signals, [])
    actual["whole"] += base
    for arm in q.ARMS:
        for item in actual[arm]:
            item["index"] += base
    require(
        encode(actual) == encode(row)
        and tuple(map(sha, signals)) == data.keys[base : base + len(signals)],
        "ac7_interval",
    )
    return wave


def _render(profile, case, wave, events, slots, row, observations):
    # batch shares the reading pair only within one WAV and exact interval.
    # boundary_reads.bind rebuilds each occurrence with its own clip metadata.
    def pair(arm, number, _pcm):
        index = row[arm][number]["index"]
        original = slots[arm][row["id"], number]
        prior = {k: original[k] for k in PAIR}
        first, second = original["reads"]
        entry = observations[index][profile]
        obs, timing = entry["obs"], entry["timing"]
        if profile == "neutral":
            expected = {k: first[k] for k in ("text", *fa.SCORES)}
            require(encode(obs) == encode(expected), "ac7_neutral")
            return prior
        replacement = dict(
            **obs, model_id=first["model_id"], latency_ms=timing["worker_ms"]
        )
        return dict(
            prior,
            reads=[replacement, second],
            cpu_ms=timing["cpu_ms"],
            latency_ms=timing["wall_ms"],
        )

    return ep.batch(case, wave, events, pair)


def rebind(data, suite, historical_tuple, observations) -> dict:
    """Bind one bank after checking the full AC5 inventory and its column seals.

    The caller authenticates both AC7 passes against AC5. Check neutral
    scores here for this suite only. Neutral keeps TR1 timings byte for byte.
    As in boundary_reads.decode, the adjusted columns carry first-read costs
    and keep the historical reread. Compare costs only in the AC7 inference
    report, where all three profiles were timed together.
    """
    _suite(suite)
    _observations(data, observations)
    rows, cases, events, slots, columns = _source(data, suite, historical_tuple)
    result = {p: {a: bytearray() for a in q.ARMS} for p in ac.PROFILES}
    unique = dict.fromkeys(ac.PROFILES, 0)
    for row in rows:
        key = row["id"]
        group = {a: events[a][key] for a in q.ARMS}
        wave = _wave(data, row, cases[key], group, slots)
        for profile, output in result.items():
            bindings, count = _render(
                profile, cases[key], wave, group, slots, row, observations
            )
            unique[profile] += count
            for arm, deliveries in bindings.items():
                for delivery in deliveries:
                    output[arm].extend(encode(delivery))
    cur, h90, distinct = ac.SIZES[suite]
    require(
        (len(slots["cur"]), len(slots["h90"])) == (cur, h90)
        and all(n == distinct for n in unique.values()),
        "ac7_population",
    )
    content = {
        p: {a: bytes(raw) for a, raw in outputs.items()}
        for p, outputs in result.items()
    }
    require(content["neutral"] == columns, "ac7_binding")
    return content
