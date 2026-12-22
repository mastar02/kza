"""HF415. Count synthetic threshold crossings on original stream positions.

Comparisons run from the indicated reference to the warmed arm. A cell gain/loss
requires a change in whether the band has any crossing, while a frame
gain/loss counts even in an already exposed cell. A recovered cell crossed
in keep, missed in reset, and crossed in warm. Artificial prefix frames
are outside this input. The driver checks the sources, mel and replay.
These counts do not establish activations, transcriptions or actions.
"""

import continuity_score as base
from experiment import require
from wake_signal import GATES, f32

_ARMS = ("26", "15")
_GROUPS = (
    "requests_gap0",
    "requests_gap26",
    "controls_gap0",
    "controls_gap26",
    "tones",
)


def _inventory(cells):
    require(type(cells) is list and len(cells) == 104, "hf415_count")
    projection = []
    pairs = {}
    for c in cells:
        require(type(c) is dict and c.keys() == base._KEYS.union(_ARMS), "hf415_cell")
        projection.append({k: c[k] for k in base._KEYS})
    original = base.report(projection)
    require(original["veto"] == [], "hf415_reference")
    for c in cells:
        key = c["level"], c["hz"], c["voice"], c["gap"]
        pairs.setdefault(key, []).append(c)
    # The base report already required equal timelines within each pair.
    return [(left, right, base._timeline(left)) for left, right in pairs.values()]


def _checked(c, arm, local, settled):
    trace = c[arm]
    require(type(trace) is dict and trace.keys() == GATES.keys(), "hf415_trace")
    for head, values in trace.items():
        reset = c["reset"][head]
        require(type(values) is list and len(values) == len(local), "hf415_length")
        for i, x in enumerate(values):
            ready = reset[i] is not None if i < base._OMIT else local[i] > 0
            require((x is not None) == ready, "hf415_support")
            if ready:
                require(type(x) is float and 0 <= x <= 1 and f32(x) == x, "hf415_score")
        diff = base._differences(values, reset)
        require(all(i >= base._OMIT for i in diff), "hf415_prefix")
        stable = {
            i for i in range(base._START, len(local)) if local[i] >= base.BOUND[head]
        }
        changed = len(diff & stable)
        base._accumulate(
            settled[head],
            dict(
                measured=len(stable),
                different=changed,
                different_cells=int(bool(changed)),
            ),
        )


def _measure(group, c, arm):
    group["n"] += 1
    for name, indices in base._bands(c, len(c["keep"]["vad"])):
        band = group.setdefault(name, dict(n=0, frames=0, primary={}, probe={}))
        band["n"] += 1
        band["frames"] += len(indices)
        for head, gate in GATES.items():
            counts = {}
            crossings = {}
            for key, path in (("keep", "keep"), ("reset", "reset"), ("warm", arm)):
                scores = c[path][head]
                measured = {i for i in indices if scores[i] is not None}
                high = {i for i in measured if scores[i] >= gate}
                crossings[key] = high
                counts[key + "_measured"] = len(measured)
                counts[key] = len(high)
                counts[key + "_cells"] = int(bool(high))
            warm = crossings["warm"]
            for ref in ("keep", "reset"):
                old = crossings[ref]
                counts["lost_vs_" + ref] = len(old - warm)
                counts["gained_vs_" + ref] = len(warm - old)
                counts["lost_cells_vs_" + ref] = int(bool(old) and not warm)
                counts["gained_cells_vs_" + ref] = int(bool(warm) and not old)
            missed = bool(crossings["keep"]) and not crossings["reset"]
            counts["recoverable_cells"] = int(missed)
            counts["recovered_cells"] = int(missed and bool(warm))
            base._accumulate(band[head], counts)


def _veto(groups, twins, settled):
    reasons = []
    if groups["requests_gap0"]["first26"]["primary"]["recovered_cells"] < 3:
        reasons.append("insufficient_recovery")
    for head in GATES:
        if twins[head]["different"]:
            reasons.append("twin_" + head)
        if settled[head]["different"]:
            reasons.append("settled_" + head)
        for name, group in groups.items():
            if name.startswith("requests"):
                if group["first26"][head]["lost_vs_reset"]:
                    reasons.append(f"lost_{name}_{head}")
            if name == "tones" or name.startswith("controls"):
                if group["whole"][head]["gained_vs_reset"]:
                    reasons.append(f"new_{name}_{head}")
            if name != "tones" and group["before"][head]["gained_vs_reset"]:
                reasons.append(f"before_{name}_{head}")
    return sorted(reasons)


def _arm(pairs, arm):
    groups = {g: dict(n=0) for g in _GROUPS}
    twins = {h: {} for h in GATES}
    settled = {h: {} for h in GATES}
    for left, right, local in pairs:
        group = next(g for g in base._groups(left) if g in groups)
        for c in (left, right):
            _checked(c, arm, local, settled)
            _measure(groups[group], c, arm)
        for h in GATES:
            values = left[arm][h]
            diff = base._differences(values, right[arm][h])
            base._accumulate(
                twins[h],
                dict(
                    measured=sum(x is not None for x in values),
                    different=len(diff),
                    different_pairs=int(bool(diff)),
                ),
            )
    return dict(
        groups=groups, twins=twins, settled=settled, veto=_veto(groups, twins, settled)
    )


def report(cells):
    """Reject malformed support or a failed reference. Keep arm vetoes separate."""
    pairs = _inventory(cells)
    return dict(n=len(cells), pairs=len(pairs), arms={a: _arm(pairs, a) for a in _ARMS})
