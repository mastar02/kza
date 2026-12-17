"""WN2. Exact causal CTC prefix masses for the closed synthetic vocabulary."""

import numpy as np

from experiment import require
import wake_sequence_pairs as pairs
import whisper_contrast_text as wla

TOKENS = (
    "blank",
    "name",
    "rival",
    "lead",
    "on",
    "off",
    "payment",
    "neg",
    "tail",
    "retract",
)
_BLANK, _NAME, _RIVAL, _LEAD, _ON, _OFF, _PAYMENT, _NEG, _TAIL, _RETRACT = range(
    len(TOKENS)
)
_VERBS = {
    word: direction
    for forms in wla.FORMS
    for word, direction in zip(forms[:2], (_ON, _OFF), strict=True)
}
_NEGATED = {
    "no " + word: direction
    for forms in wla.FORMS
    for word, direction in zip(forms[2:], (_ON, _OFF), strict=True)
}
_PAYMENT_FORMS = {off[1:] for _, off, _, _ in wla.FORMS}
_LEADS = tuple(lead + " Nexa" for lead in wla.LEADS)


def labels(example: wla.Example) -> tuple[int, ...]:
    """Label a complete training sentence, never an isolated clipped prefix."""
    require(
        type(example) is wla.Example
        and type(example.line) is wla.Sentence
        and type(example.voice) is int
        and 0 <= example.voice < len(wla.VOICES)
        and type(example.profile) is str
        and example.profile in wla.PROFILES,
        "wn2_example",
    )
    line = example.line
    role = line.role
    require(
        type(line.group) is int
        and 0 <= line.group < len(wla.DESTINATIONS)
        and type(role) is str
        and role in wla.ROLES + pairs.ROLES
        and type(line.label) is str
        and line.label == (role if role in ("on", "off") else "reject")
        and type(line.text) is str,
        "wn2_role",
    )
    retract = role in ("retract_on", "retract_off")
    suffix = " " + wla.DESTINATIONS[line.group] + (pairs.RET if retract else "")
    require(line.text.endswith(suffix), "wn2_tail")
    body = line.text.removesuffix(suffix)
    prefix = (_NAME,)
    if role == "bare":
        prefix = ()
    else:
        head, _, body = body.partition(", ")
        if role == "quote":
            require(head in _LEADS, "wn2_lead")
            prefix = (_LEAD, _NAME)
        elif role == "rival":
            require(head in wla.RIVALS, "wn2_rival")
            prefix = (_RIVAL,)
        else:
            require(head == "Nexa", "wn2_address")
    if role == "payment":
        require(body in _PAYMENT_FORMS, "wn2_payment")
        return _NAME, _PAYMENT, _TAIL
    if role == "negative":
        require(body in _NEGATED, "wn2_negative")
        return _NAME, _NEG, _NEGATED[body], _TAIL
    require(body in _VERBS, "wn2_verb")
    direction = _VERBS[body]
    if role in ("on", "off") or retract:
        require(TOKENS[direction] == role.removeprefix("retract_"), "wn2_direction")
    return prefix + (direction, _TAIL) + ((_RETRACT,) if retract else ())


def _automaton():
    # A still-possible path ends in either blank or its last emitted symbol.
    # The empty path can end only in blank. All other paths stay rejected.
    prefixes = [(), (_NAME,)]
    for direction in (_ON, _OFF):
        prefixes.extend([(_NAME, direction), (_NAME, direction, _TAIL)])
    states = [(prefix, last) for prefix in prefixes for last in (_BLANK,) + prefix[-1:]]
    index = {state: i for i, state in enumerate(states)}
    targets = []
    for prefix, last in states:
        for token in range(len(TOKENS)):
            emitted = () if token in (_BLANK, last) else (token,)
            targets.append(index.get((prefix + emitted, token), len(states)))
    accepted = [
        [i for i, (prefix, _) in enumerate(states) if prefix[1:2] == (direction,)]
        for direction in (_ON, _OFF)
    ]
    return np.asarray(targets, dtype=np.intp), len(states), accepted


_TARGETS, _LIVE, _ACCEPTED = _automaton()


def decode(probabilities: np.ndarray) -> np.ndarray:
    """For each nonempty prefix return P(on), P(off), P(rejected) in float64.

    Empty and name-only prefixes retain the remaining mass. No pruning,
    look-ahead or restart. Only normalize row-wise softmax rounding errors.
    """
    require(
        type(probabilities) is np.ndarray
        and probabilities.ndim == 2
        and probabilities.shape[0] > 0
        and probabilities.shape[1] == len(TOKENS)
        and probabilities.dtype in (np.dtype("float32"), np.dtype("float64")),
        "wn2_shape",
    )
    require(
        np.isfinite(probabilities).all()
        and (probabilities >= 0).all()
        and (probabilities <= 1).all(),
        "wn2_probability",
    )
    totals = probabilities.sum(axis=1, dtype=np.float64, keepdims=True)
    require((np.abs(totals - 1.0) <= 1e-6).all(), "wn2_normalization")
    history = np.empty((len(probabilities), _LIVE + 1), dtype=np.float64)
    live = np.zeros(_LIVE, dtype=np.float64)
    live[0] = 1.0
    with np.errstate(under="ignore"):
        for row, step in zip(probabilities / totals, history, strict=True):
            # Last bin is newly rejected mass, summed directly rather than
            # by subtracting two nearly equal probabilities.
            step[:] = np.bincount(_TARGETS, weights=(live[:, None] * row).ravel())
            live = step[:-1]
        on, off = (history[:, slots].sum(axis=1) for slots in _ACCEPTED)
        rejected = history[:, -1].cumsum()
        out = np.column_stack((on, off, rejected))
        totals = out.sum(axis=1)
        require((totals <= 1.0 + 1e-10).all(), "wn2_conservation")
        # At machine precision accumulated rejection can saturate at one.
        # Keep it monotone and remove only roundoff overflow on that row.
        np.minimum(out[:, 2], 1.0, out=out[:, 2])
        excess = out.sum(axis=1) > 1.0
        if excess.any():
            eps = np.finfo(np.float64).eps
            space = np.maximum(1.0 - out[excess, 2], eps / 4)
            out[excess, :2] *= (space * (1.0 - 4 * eps) / (on[excess] + off[excess]))[
                :, None
            ]
    return out
