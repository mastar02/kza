"""SV615. Observable prerequisites of IN577/578 in the frozen H90 bank.

report(root) reads only SV1's tune, guard and holdout inputs. Each group is
a count of positions, with overlapping groups for references and paired
surfaces. "primary" means kind 1. The first Turbo transcript (not its padded
retry) can occur on either kind. Only kind 5 supplies an actual Parakeet
witness, authenticated against the 320/320 VP2 base. Comparable means both
word lists are nonempty. Word equality loses pauses, quotes and questions.

Pair vetoes are overlapping diagnostics for these four forms. The observed
screen uses first-read confidence, wake, RMS, uncontested wake and the
device cut flag. Tail is separate because a state query need not await it.
Coverage is geometric, not a substitute for the cut flag. H90 has neither
ambiguous_source nor native timestamps for onset and age checks. Even a
quiet matching pair with no observed veto does not establish admission,
a correct route, an effect, authorization or independent validation.
"""

from pathlib import Path

from delivery_echo import _f32
from delivery_group_coverage import _CONTROLS, _FOCUS, _SURFACES
from experiment import Invalid, require
import function_journey as fj
import journey_inputs as journey
from light_losses_inputs import check_read
import measure
import shadow_inputs as sv

_SPLITS = ("tune", "guard", "holdout")


def _bank(root, split):
    corpus, events, frozen, alters = sv.load(root, split)
    n, deliveries, pairs = sv.vp2.INPUTS[split][2:]
    require(
        len(corpus) == len(events) == n
        and len(frozen) == deliveries
        and len(alters) == pairs
        and list(alters) == [r["id"] for r in frozen if r["kind"] == 5],
        "sv615_grid",
    )
    reads = iter(frozen)
    for (key, case), event in zip(corpus.items(), events, strict=True):
        clips = event["clips"]
        require(
            key == case["id"] == event["id"]
            and case["split"] == split
            and event["sha256"] == case["sha256"]
            and type(clips) is list
            and len(clips) <= 1,
            "sv615_order",
        )
        row = None
        if clips:
            row = next(reads, None)
            require(
                row is not None
                and row["id"] == key
                and type(row["clip"]) is int
                and row["clip"] == 0
                and clips[0].keys() == sv.inputs.CLIP,
                "sv615_delivery",
            )
            check_read(case, clips[0], row)
            require(row["command_tail"] in measure.TAIL_STATES, "sv615_tail")
            if row["kind"] == 5:
                columns = alters[key]
                base = columns["base"]
                require(
                    columns.keys() == {"base", *sv.ENGINES}
                    and base["name"] == "base"
                    and type(base["left_ms"]) is type(base["right_ms"]) is int
                    and base["left_ms"] == base["right_ms"] == 320
                    and base["text"] == row["shadow"]
                    and row["shadow"].strip(),
                    "sv615_witness",
                )
        yield case, _facts(case, event, row)
    require(next(reads, None) is None, "sv615_extra")


def _facts(case, event, row):
    published = row is not None
    pair = published and row["kind"] == 5
    first = row["reads"][0] if published else None
    primary = first["text"] if published else ""
    shadow = row["shadow"] if pair else ""
    a, b, ref = map(measure.words, (primary, shadow, case["text"]))
    comparable = bool(a and b)
    clip = event["clips"][0] if published else None
    late = published and clip["start"] > case["onset"]
    short = published and clip["end"] < case["end"]
    facts = dict(
        n=True,
        detected=event["detected"] > 0,
        detected_without_command=event["detected"] > 0 and not published,
        absent=not published,
        delivered=published,
        primary=published and not pair,
        multi_rate=pair,
        primary_empty=published and not a,
        shadow_empty=pair and not b,
        comparable=comparable,
        raw_agree=comparable and primary == shadow,
        agree=comparable and a == b,
        disagree=comparable and a != b,
        primary_exact=bool(a) and a == ref,
        shadow_exact=bool(b) and b == ref,
        both_exact=comparable and a == b == ref,
        missing_start=late,
        missing_end=short,
        coverage=published and not (late or short),
        contested=published and not row["solo"],
        leading_cut=published and row["leading_speech_cut"],
        ambiguous_unknown=published,
        missing_age=published,
    )
    for state in measure.TAIL_STATES:
        facts[f"tail_{state}"] = published and row["command_tail"] == state

    # Brain dispatch::recovery_evidence, restrict_multi_rate and paired local
    # forms compare f32 on both sides. Parakeet has no Whisper confidence.
    vetoes = dict(
        zero_rms=pair and _f32(float(row["rms"])) == 0,
        below_060=pair and _f32(float(row["score"])) < _f32(0.60),
        bad_logprob=pair and not -0.50 <= _f32(float(first["avg_logprob"])) <= 0,
        bad_silence=pair
        and not 0 <= _f32(float(first["no_speech_prob"])) <= _f32(0.03),
        bad_compression=pair
        and not _f32(0.1) <= _f32(float(first["compression_ratio"])) <= 2,
        contested=pair and facts["contested"],
        leading_cut=pair and facts["leading_cut"],
    )
    facts.update({f"pair_{key}": v for key, v in vetoes.items()})
    clear = pair and not any(vetoes.values())
    quiet = clear and facts["tail_quiet"]
    facts.update(
        pair_observed_veto=any(vetoes.values()),
        pair_clear=clear,
        pair_clear_quiet=quiet,
        agree_clear=clear and facts["agree"],
        agree_clear_quiet=quiet and facts["agree"],
    )
    for name, text in _SURFACES.items():
        target = text.split()
        both = a == b == target
        facts[name + "_reference"] = ref == target
        facts[name + "_primary"] = a == target
        facts[name + "_shadow"] = b == target
        facts[name + "_both"] = both
        facts[name + "_both_clear"] = both and clear
        facts[name + "_both_clear_quiet"] = both and quiet
    return facts


def _groups(cases, facts):
    groups = {
        "all": list(cases),
        "request": [k for k, c in cases.items() if c["request"]],
        "control": [k for k, c in cases.items() if not c["request"]],
        "f02": [k for k, c in cases.items() if c["goal"] == "f02"],
        "off_plural": list(_FOCUS),
    }
    for name in ("all", "request", "control", "off_plural", "f02"):
        groups[name + "_multi_rate"] = [
            k for k in groups[name] if facts[k]["multi_rate"]
        ]
    for tag in _CONTROLS:
        groups["control_" + tag] = [
            k for k in groups["control"] if cases[k]["control"] == tag
        ]
    for name in _SURFACES:
        groups[name + "_pair"] = [k for k in cases if facts[k][name + "_both"]]
    return groups


def report(root: Path) -> dict:
    """Return only closed integer counts. Fail the entire grid on missing evidence."""
    try:
        banks = {split: list(_bank(root, split)) for split in _SPLITS}
        # FJ1 hashes a different split order than SV1. Bind all annotations
        # to the very same authenticated rows, including unpublished ones.
        rows = [row for split in fj.SPLITS for row in banks[split]]
        cases, info = fj._matrix(case for case, _ in rows)
        facts = {case["id"]: item for case, item in rows}
        require(
            info["matrix_sha256"] == journey.MATRIX
            and {k for k in cases if facts[k]["in578_off_reference"]} == _FOCUS.keys()
            and all(
                cases[k]["goal"] == "f02" and cases[k]["cohort"] == "variant"
                for k in _FOCUS
            ),
            "sv615_matrix",
        )
        groups = _groups(cases, facts)
        fields = next(iter(facts.values()))

        def counts(split=None):
            result = {}
            for name, ids in groups.items():
                items = [
                    facts[k] for k in ids if split is None or cases[k]["split"] == split
                ]
                result[name] = {f: sum(item[f] for item in items) for f in fields}
            return result

        return dict(
            groups=counts(), by_split={split: counts(split) for split in _SPLITS}
        )
    except Invalid:
        raise
    except (ValueError, TypeError, OverflowError, LookupError, AttributeError):
        raise Invalid("sv615_input") from None
