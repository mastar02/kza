"""HX946. Join authenticated synthetic CPU passes for HX940, entirely in memory.

One pair per compatible PCM, without assuming text agreement or authorization.
A single hypothetical wait precedes either the maximum or the sum of the two
independent inference wall clocks. Neither concurrent execution nor end-to-end
latency is measured. An empty response takes precedence over a timeout.
"""

from experiment import Invalid, require
from hybrid_run import encode, sha
from temporal_reads_bank import Bank
import temporal_reads_cost as cost
import temporal_reads_pcm as pcm
from voice_design_capture import BAD


def _joint(n, excluded, times):
    result = dict(
        n=n,
        excluded_partial_frame=excluded,
        concurrency_measured=False,
        end_to_end_measured=False,
        stability=dict(waits_ms={}),
    )
    for d, pairs in times.items():
        result[d] = dict(nonempty=len(pairs), empty=n - len(pairs), waits_ms={})
    for wait in cost._WAITS:
        budget = (cost._BUDGET - wait) * cost._MS
        key = str(wait)
        changes = result["stability"]["waits_ms"][key] = {}
        for d in times:
            result[d]["waits_ms"][key] = {}
        for mode, combine in (("parallel", max), ("serial", sum)):
            available = {}
            for d, pairs in times.items():
                ready = {k for k, clocks in pairs.items() if combine(clocks) < budget}
                available[d] = ready
                result[d]["waits_ms"][key][mode] = dict(
                    available=len(ready), timeout=len(pairs) - len(ready)
                )
            a, b = available["forward"], available["reverse"]
            changes[mode] = dict(
                both=len(a & b),
                forward_only=len(a - b),
                reverse_only=len(b - a),
                neither=n - len(a | b),
            )
    return result


def feeds(bank, wla, nano):
    """Return first-use columns and the intact HX918 report plus paired counts.

    The caller authenticates the bank and envelopes. HX926 checks the shape of
    the representative table here. HX918 validates physical WLA traversal and
    contiguous WT453 batches before the reverse WLA pass is reordered.
    """
    require(type(bank) is Bank, "hx946_bank")
    try:
        pcm._plan(bank.rows, sha(encode(bank.rows)))
        sizes = {k: end - start for k, *_, start, end in bank.rows}
        result = cost.report(list(sizes), wla, nano)
    except BAD:
        raise Invalid("hx946_input") from None
    # HX918 already checked both directions for equal sample counts.
    require(
        all(wla["forward"][k]["samples"] == n for k, n in sizes.items()),
        "hx946_size",
    )
    columns, times = {}, {}
    for d in cost._ORDERS:
        primary = {k: wla[d][k].copy() for k in sizes}
        texts, pairs = {}, {}
        for orders, _ in nano:
            for k, row in orders[d].items():
                observed = cost._nano_row(row)
                texts[k] = observed["text"]
                if texts[k].strip() and primary[k]["text"].strip():
                    pairs[k] = primary[k]["wall_ns"], observed["wall_ns"]
        columns[d] = primary, texts
        times[d] = pairs
    resources = result["nano"]
    result["joint"] = _joint(resources["n"], resources["excluded_partial_frame"], times)
    return columns, result
