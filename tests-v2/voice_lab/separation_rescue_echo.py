"""SS132-E. Replay one arm's first synthetic VD86 rescues on the inert FT63 wire.

The caller authenticates the missing native publication, first recovered clip,
signals, reads and file seals. The wire binds the real VD86 alias and payload,
not the arm, direction, clip offset or verifier latency. Identical receipts
therefore require external seals. SS120's fixed age and single source are lab
conditions. FT63 'complete' refers to the scripted trial. The caller must
check geometric coverage separately before giving credit.
"""

from itertools import islice

import delivery_echo_run as echo
from experiment import Invalid, require
import fresh_detection as fresh
import fresh_matrix
import function_journey as fj
from hybrid_run import encode, sha
import measure
import separation_echo as ss
from sherpa_score import _grid
from voice_design_capture import BAD
import voice_design_mix as mix
import voice_design_outcomes as vd

# The two unavailable syntheses in the sealed SS98 VD86 grid, all four views.
_HOLES = frozenset((*range(160, 164), *range(504, 508)))
_BOUNDS = ("samples", "onset", "end", "active_onset", "active_end")
_LABELS = (
    "split",
    "voice",
    "family",
    "expected",
    "text",
    "request",
    "cohort",
    "goal",
    "seed",
)
ORDERS = echo.ORDERS


def _geometry(c, seed):
    require(all(type(c[k]) is int for k in _BOUNDS), "ss132e_marks")
    n, start, end, first, last = (c[k] for k in _BOUNDS)
    frames = (end + mix.FRAME - 1) // mix.FRAME
    require(
        start == mix.LEAD * mix.FRAME + seed % 4 * mix.BLOCK
        and start <= first < last <= end <= n
        and first % mix.BLOCK == last % mix.BLOCK == 0
        and (end - start) % mix.FRAME == 0
        and end - start <= mix.MAX_FRAMES * mix.FRAME
        and n == min(mix.LIMIT, frames + mix.TAIL) * mix.FRAME,
        "ss132e_marks",
    )
    return n, start, end, first, last


def _catalog(cases):
    sources = fresh_matrix.cases()
    require(
        type(cases) is dict
        and len(sources) * 4 == fresh.SLOTS == 1536
        and fresh.PROFILES == ("near", "far", "overlap", "music")
        and list(cases)
        == [fresh.label(i) for i in range(fresh.SLOTS) if i not in _HOLES],
        "ss132e_population",
    )
    checked = {}
    for j, source in enumerate(sources):
        marks = set()
        for p, profile in enumerate(fresh.PROFILES):
            i = 4 * j + p
            if i in _HOLES:
                continue
            k = fresh.label(i)
            c = cases[k]
            fixed = dict(
                schema="nexa-synthetic-v1",
                id=k,
                slot=i,
                source_id=source["id"],
                profile=profile,
                room="escritorio",
                **{name: source[name] for name in _LABELS},
                control=None if source["request"] else source["family"],
                initial=vd._policy(source)["initial"],
                action=bool(measure.expected_posts(source["expected"])),
                named=measure.words(source["text"])[:1] == ["nexa"],
            )
            require(
                type(c) is dict
                and c.keys() == fixed.keys() | set(_BOUNDS)
                and all(type(c[f]) is type(v) and c[f] == v for f, v in fixed.items()),
                "ss132e_labels",
            )
            marks.add(_geometry(c, source["seed"]))
            # As in VD54-L, blind is the alias namespace, not the design split.
            measure.check_case(k, dict(c, split="blind"))
            checked[k] = c.copy()
        require(len(marks) <= 1, "ss132e_profiles")
    return checked


def _named_control():
    # VD54-L has a single policy for all controls. FT63 also checks whether
    # the reference begins with the address, so bind the named class separately.
    for split in fj.SPLITS:
        for key, (_, text, label, _) in _grid(split):
            if label == "none" and text.startswith("Nexa, "):
                spec = dict(id=key, split=split, expected=label, named=True)
                return spec | fj._annotation(spec)
    raise Invalid("ss132e_control")


def _payload(c, clip, read, control):
    # FT63-J validates BA1 policy IDs inside _payload. Use a registered policy
    # only for that validation, retaining VD86 geometry, text and clip. Replace
    # the internal hash before batching. No BA1 identity reaches the double.
    policy = control if c["named"] and not c["request"] else vd._policy(c)
    require(
        all(policy[k] == c[k] for k in ("goal", "expected", "initial", "named")),
        "ss132e_policy",
    )
    payload = ss._payload({**c, **policy}, clip, read)
    del payload["key"]
    payload["key"] = sha(encode([c["id"], payload]))
    return payload


def _plan(cases, clips, passes):
    require(
        type(clips) is dict
        and clips
        and list(clips) == [k for k in cases if k in clips]
        and type(passes) is dict
        and passes.keys() == set(ORDERS)
        and all(
            type(column) is dict and list(column) == list(clips)
            for column in passes.values()
        ),
        "ss132e_alignment",
    )
    control = _named_control()
    plan = {}
    for order in ORDERS:
        sequence = list(clips) if order == "forward" else list(reversed(clips))
        batches = []
        for start in range(0, len(sequence), echo.BATCH):
            payloads = {
                k: _payload(cases[k], clips[k], passes[order][k], control)
                for k in sequence[start : start + echo.BATCH]
            }
            batches.append((payloads, echo._batch(list(payloads.values()))))
        plan[order + ".jsonl"] = batches
    return plan


def _frame(raw, n, parts=1):
    require(
        type(raw) is bytes
        and 0 < len(raw) <= parts * echo.stage.LIMIT
        and raw.endswith(b"\n")
        and b"\r" not in raw,
        "ft63_frame",
    )
    require(raw.count(b"\n") == n, "ft63_count")


def _observe(raw, cases, payloads):
    # echo.evaluate/receipts.verify require a BA1 alias a second time. Keep
    # their frame, order and hash checks, then use FT63-J's actual wire and
    # scorer with the VD54-L oracle. Never rewrite a receipt or its signature.
    _frame(raw, len(payloads))
    for (k, p), line in zip(payloads.items(), raw[:-1].split(b"\n"), strict=True):
        require(0 < len(line) <= echo.LINE and cases[k]["id"] == k, "ft63_input")
        row = echo.stage.record(line, "ft63_record")
        require(
            type(row) is dict
            and row.get("key") == p["key"]
            and row.get("input_sha256") == sha(encode(p)[:-1]),
            "ft63_row",
        )
        try:
            expected = vd._oracle(cases[k], p["initial"])
            turn = echo.receipts._wire(p, row)
            yield k, echo.receipts._score(cases[k], p, row, turn, expected)
        except (LookupError, ValueError, TypeError, AttributeError, ArithmeticError):
            raise Invalid("ft63j_malformed") from None


def evaluate(cases, clips, passes, execute, stored=None):
    """Validate both orders before execution. Stored mode never executes.

    Concatenate consecutive FT63 batches (at most 512 trials each) in
    execution order per file. Only scores are restored to canonical order.
    """
    try:
        cases = _catalog(cases)
        plan = _plan(cases, clips, passes)
    except BAD:
        raise Invalid("ss132e_inputs") from None
    require(
        callable(execute)
        if stored is None
        else type(stored) is dict and stored.keys() == plan.keys(),
        "ss132e_source",
    )
    keys = list(clips)
    files, inputs, scores = {}, {}, {}
    for order in ORDERS:
        name = order + ".jsonl"
        batches = plan[name]
        if stored is not None:
            _frame(stored[name], len(keys), len(batches))
            lines = iter(stored[name].splitlines(keepends=True))
        chunks, observed = [], {}
        for payloads, batch in batches:
            raw = (
                execute(batch)
                if stored is None
                else b"".join(islice(lines, len(payloads)))
            )
            observed.update(_observe(raw, cases, payloads))
            chunks.append(raw)
        files[name] = b"".join(chunks)
        inputs[name] = sha(b"".join(batch for _, batch in batches))
        scores[order] = {k: observed[k] for k in keys}
    return files, inputs, scores
