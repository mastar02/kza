"""AC7-D. Compare two already scored TR1 house matrices, without file access.

The caller first authenticates each pass and runs profile_effects.summarize
on each. Only that chain proves synthetic provenance, the actual suite,
absolute slot order, profile assignments and the two launch schedules.
The suite field is a consistency check by counts. The buffered stream emits each
condition's receipts in the original clip order, even at concurrency four.
Only three top-level observations are volatile. In particular the SHA of the
input, order of POSTs and nested observations are part of the comparison.
"""

import re

import activity_pcm as ac5
import boundary_proof as proof
import measure
import paired_brain_io as io
import transition_diff as diff
import transition_score as tr
from experiment import Invalid, require
from hybrid_run import encode, sha
from ma1_score import ERRORS
from phase_repeat_inputs import parse
from profile_effects import ARMS, FILES, PROFILES

TIMES = ("decision_ms", "observation_ms")
VOLATILE = {*TIMES, "max_in_flight"}
FIELDS = io.RECEIPT | {"transition"}
# All three fixed grids enumerate zero-padded, ascending blind IDs. This
# necessary shape/order check does not authenticate their actual membership.
BLIND = re.compile(r"blind-[0-9]{1,2}-[0-9]{3}-[0-3]")


def checked(raw, initial, mode):
    """Validate one TR1 result before sealing and again before comparison."""
    require(
        type(raw) is bytes
        and len(raw) <= proof.MAX
        and raw.endswith(b"\n")
        and raw.count(b"\n") <= max(max(s[:2]) for s in ac5.SIZES.values()),
        "ac7_repeat_file",
    )
    rows = {}
    previous, ordinal = None, -1
    pin = None
    for line in raw[:-1].split(b"\n"):
        require(line, "ac7_repeat_file")
        # serde_json emits UTF-8. json.loads(bytes) also accepts UTF-16/32.
        r = parse(line.decode("utf-8"))
        diff._keys(r, FIELDS)
        key, i = r["id"], r["clip"]
        ordinal = ordinal + 1 if key == previous else 0
        require(
            type(key) is str
            and BLIND.fullmatch(key)
            and (previous is None or previous <= key)
            and type(i) is int
            and i == ordinal,
            "ac7_repeat_order",
        )
        previous = key
        current = r["input_sha256"]
        require(
            type(current) is list
            and len(current) == 32
            and all(type(b) is int and 0 <= b <= 255 for b in current)
            and (pin is None or pin == current),
            "ac7_repeat_input",
        )
        pin = current
        # be63d61d voice_lab.rs:481-545, 742-766. Instant::elapsed as
        # integer milliseconds, within the per-clip 30 s harness timeout.
        require(
            all(type(r[k]) is int for k in TIMES)
            and 0 <= r["decision_ms"] <= r["observation_ms"] <= 30_000,
            "ac7_repeat_clock",
        )
        rows[key, i] = r
    mock = (4, proof.MODES[mode])
    load = measure.mock_load(rows, mock, require_peak=True)
    _, projected = tr._project(rows, initial, mock)
    return rows, projected, pin, load


def _rows(raw, initial, mode):
    rows, _, pin, load = checked(raw, initial, mode)
    timing = {k: proof.latencies(rows.values(), k) for k in TIMES}
    timing["max_in_flight"] = load["max_in_flight"]
    semantic = b"".join(
        encode({k: v for k, v in r.items() if k not in VOLATILE}) for r in rows.values()
    )
    return tuple(rows), pin, semantic, timing


def _compare(forward, reverse):
    # Reject passing a single matrix twice accidentally. Two independently
    # obtained matrices may, of course, have exactly the same contents.
    require(forward is not reverse, "ac7_repeat_alias")
    for matrix in (forward, reverse):
        diff._keys(matrix, PROFILES)
        for files in matrix.values():
            diff._keys(files, FILES)
    profiles, digests, order = {}, {}, {}
    inputs = {a: set() for a in ARMS}
    for p in PROFILES:
        profiles[p], digests[p] = {}, {}
        for arm in ARMS:
            anchor = None
            for initial in tr.INITIALS:
                for mode in proof.MODES:
                    name = f"{initial}-{arm}-{mode}.jsonl"
                    slots, pin, left, a = _rows(forward[p][name], initial, mode)
                    _, _, right, b = _rows(reverse[p][name], initial, mode)
                    # Compare canonical bytes directly, not Python values
                    # (True == 1 == 1.0) or just a digest of the receipt.
                    require(left == right, "ac7_repeat_drift")
                    require(order.setdefault(arm, slots) == slots, "ac7_repeat_order")
                    require(anchor is None or anchor == pin, "ac7_repeat_input")
                    anchor = pin
                    digest = digests[p][name] = sha(left)
                    profiles[p][name] = dict(
                        n=len(slots), semantic_sha256=digest, forward=a, reverse=b
                    )
            # A coincident column could also result from legitimate identical
            # readings. The count includes input timings, never infer effects.
            inputs[arm].add(bytes(anchor))
        require(profiles[p].keys() == FILES, "ac7_repeat_inventory")
    # A common truncation cannot be detected by pairwise comparison alone.
    sizes = tuple(len(order[a]) for a in ARMS)
    suites = [k for k, expected in ac5.SIZES.items() if sizes == expected[:2]]
    require(len(suites) == 1, "ac7_repeat_population")
    return dict(
        schema="ac7-repeat-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        suite=suites[0],
        conditions=sum(map(len, profiles.values())),
        distinct_input_sha256={arm: len(pins) for arm, pins in inputs.items()},
        semantic_sha256=sha(encode(digests)),
        profiles=profiles,
    )


def compare(forward, reverse) -> dict:
    """Per-condition nearest-rank timings, with one common semantic fingerprint."""
    try:
        return _compare(forward, reverse)
    except ERRORS:
        raise Invalid("ac7_repeat") from None
