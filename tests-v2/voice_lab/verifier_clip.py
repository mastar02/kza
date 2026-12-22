"""WT453. Bind one authenticated WT307 row to its original FT63 replay input.

The caller checks the acquisition, complete server ledger and bounded PJ87
reading. This projection keeps an unrepresentable trace even without a replay
payload. The primary text comes from the first linked reply, never the label.
"""

from collections import defaultdict

import delivery_bank as bank
import delivery_echo as echo
from experiment import require
import function_journey as fj
from hybrid_run import encode
import journey_join as rpc
import journey_run as run
import journey_signal as signal
import prompt_pair as pj
import sherpa_score as synthetic


def _bind(case, row, joined):
    key, split = case["id"], case["split"]
    synthetic._validate_case(case, key, split, dict(synthetic._grid(split))[key])
    require(
        case["room"] == "escritorio"
        and case["cohort"] in ("reference", "variant")
        and all(case[k] == v for k, v in fj._annotation(case).items())
        and row["case"]
        == dict(
            id=key, initial=case["initial"], scene="solo", model="silent", fault="none"
        ),
        "wt453_case",
    )

    # Recheck every client index, including replies excluded from live reads.
    # Server indices are batch-wide and need not begin at zero for this row.
    attempts = rpc._trace(row, defaultdict(list))
    require(type(joined) is list and len(attempts) == len(joined), "wt453_attempts")
    previous = -1
    for attempt, link in zip(attempts, joined, strict=True):
        call = link["call"]
        require(
            attempt.reply is not None
            and rpc._uint(call)
            and call > previous
            and encode(link) == encode(dict(attempt.result(), call=call, paired=True)),
            "wt453_link",
        )
        previous = call


def extract(root, case, row, joined, baseline):
    """Return the exact command clip and trace, or None for verified absence."""
    with run._evidence():
        _bind(case, row, joined)
        # FT59-A already checks the sealed WAV, unique interval and reference
        # coverage. Its immutable f32le view owns only the delivered bytes.
        pcm = {}
        entry = bank._publication(root, case, row, baseline, pcm)
        require(
            signal.capture(case, row["audio"], set())["published_n"]
            == int(entry is not None),
            "wt453_count",
        )
        turns = pj._turns(row)
        require(
            baseline["bits"]["admitted"] is any(t["admitted"] for t in turns),
            "wt453_admission",
        )
        if entry is None:
            require(
                not turns
                and echo._item(root, case, row, joined, None, baseline, {}) is None
                and all(
                    baseline["bits"][k] is False
                    for k in ("desk", "coverage", "ambiguous")
                ),
                "wt453_absent",
            )
            return None

        require(joined, "wt453_unread")
        events = row["events"]
        key = entry["key"]
        primary = {key: {"text": events[joined[0]["finish"]]["body"]["text"]}}
        item = echo._item(root, case, row, joined, entry, baseline, primary)
        # A preceding ambient publication may share the same PCM digest.
        (pub,) = (
            e["body"]
            for e in events
            if e["event"] == "publication" and e["body"]["kind"] == entry["kind"]
        )
        return dict(entry=entry, item=item, pcm=pcm[key], shadow_ms=pub["shadow_ms"])
