"""HF359. Passive secondary-crossing probes on one idle FT97 wave.

Each high frame belongs to one original candidate or is absorbed by that
candidate's timer. Only an onset rejection permits a geometry comparison.
Tests never feed back into the timer, consume samples or predict publication.
"""

from collections import defaultdict, deque

import wake_onset_gate as gate


def _counts():
    return dict(
        absorbed=0,
        rejected_host=0,
        no_prior_vad=0,
        not_later=0,
        truncated=0,
        rejected=0,
        valid=0,
        overlap=0,
        dispatch_veto=0,
        isolated=0,
    )


def _probe(ticks, probes, starts, dispatch):
    # Match describe's idle state even across waits. The firing frame is
    # required to exist but its own RMS and VAD cannot qualify that firing.
    noise = deque(maxlen=125)
    last = None
    pending = defaultdict(list)
    for i, tick in enumerate(ticks):
        if i in probes:
            fire, counts = probes[i]
            first = gate._window(ticks, i, noise, last)["first_voiced"]
            if first is None:
                counts["no_prior_vad"] += 1
            else:
                # SecondaryWake::update uses the oldest retained voice only.
                due = i + min(10, max(3, 18 - (i - first)))
                if due <= fire:
                    counts["not_later"] += 1
                elif due >= len(ticks):
                    counts["truncated"] += 1
                else:
                    pending[due].append((fire, counts))
        if i in pending:
            ok = gate._window(ticks, i, noise, last)["ok"]
            for fire, counts in pending.pop(i):
                if not ok:
                    counts["rejected"] += 1
                    continue
                overlap = any(j in starts for j in range(fire + 1, i + 1))
                counts["valid"] += 1
                counts["overlap"] += int(overlap)
                counts["dispatch_veto"] += int(dispatch)
                counts["isolated"] += int(not overlap and not dispatch)

        if tick.vad < gate.BACKGROUND:
            noise.append(tick.rms)
        if tick.vad >= gate.VOICE:
            last = i


def inspect(ticks: list[gate.Tick], event: dict) -> dict:
    """Count correlated crossings on one eligible wave, in original frame order.

    at_fire is the primary contrast. during_wait excludes the due frame.
    Both include absorption by any original wait. rejected_host partitions
    into no_prior_vad, not_later, truncated, rejected and valid. Within valid,
    overlap means an original timer started in (failed fire, alternative due],
    including unfinished waits. dispatch_veto uses any original acoustic_pass
    anywhere in the wave, even later. These two retrospective flags can overlap.
    isolated requires neither flag. No timestamps or speech leave this function.
    """
    original = gate.describe(ticks, event)
    candidates = original["candidates"]
    highs = set(original["bank_crossings"])
    starts = set()
    probes = {}
    at_fire, during_wait = _counts(), _counts()
    for candidate in candidates:
        cross, due = candidate["cross"], candidate["due"]
        if due is None:
            continue
        starts.add(cross)
        for i in range(cross + 1, min(due + 1, len(ticks))):
            if i not in highs:
                continue
            counts = at_fire if i == due else during_wait
            counts["absorbed"] += 1
            if candidate["status"] == "onset_rejected":
                counts["rejected_host"] += 1
                probes[i] = (candidate["fire"], counts)

    passes = sum(c["status"] == "acoustic_pass" for c in candidates)
    if probes:
        _probe(ticks, probes, starts, passes > 0)
    return dict(
        bank_crossings=len(highs),
        candidates=len(candidates),
        onset_rejected=sum(c["status"] == "onset_rejected" for c in candidates),
        acoustic_pass=passes,
        at_fire=at_fire,
        during_wait=during_wait,
    )
