"""WE1-S. In-memory, template-held-out probes on synthetic Turbo states."""

from __future__ import annotations

import re
from collections import defaultdict

import numpy as np
import off_contrast_bank as bank
from experiment import Invalid, require

SHAPE = (960, 5 * 1280)
ALPHA = 0.20
STD_FLOOR = 1e-6
Z_LIMIT = 5.0
TWIN = "removed_quote"
CONTROLS = {
    "negations": {"no_apagues", "no_la_apagues", "correction"},
    "quotes": {"quote", "mention"},
    "on": {"prende", "encende"},
    TWIN: {TWIN},
}
COMPARISONS = (
    ("margin", "turbo"),
    ("strict", "turbo"),
    ("margin_and_turbo", "turbo"),
    ("strict_and_turbo", "turbo"),
    ("margin", "margin_and_turbo"),
    ("strict", "strict_and_turbo"),
)


def _inputs(features, rows):
    require(
        type(features) is np.ndarray
        and features.shape == SHAPE
        and features.dtype == np.float32
        and np.isfinite(features).all(),
        "we1_features",
    )
    cases = tuple(bank.grid())
    require(type(rows) is list and len(rows) == len(cases) == SHAPE[0], "we1_size")
    seen = set()
    for i, (case, row) in enumerate(zip(cases, rows, strict=True)):
        require(
            type(row) is dict
            and row.keys() == {"id", "turbo", "wave"}
            and type(row["id"]) is str
            and row["id"] == case.key
            and type(row["turbo"]) is bool
            and type(row["wave"]) is str
            and re.fullmatch("[0-9a-f]{64}", row["wave"]),
            "we1_row",
        )
        if case.group == TWIN and not case.target:
            require(
                rows[i - 1]["wave"] == row["wave"]
                and rows[i - 1]["turbo"] == row["turbo"]
                and features[i - 1].tobytes() == features[i].tobytes(),
                "we1_twin",
            )
        else:
            # Any other reuse could bridge either a bank or a template embargo.
            require(row["wave"] not in seen, "we1_duplicate_wave")
            seen.add(row["wave"])
    require(len(seen) == 940, "we1_inventory")
    return cases, np.array([r["turbo"] for r in rows], dtype=np.bool_)


def _normalize(x, center, scale):
    """Only private float64 work arrays are modified. A zero row stays zero."""
    x -= center
    x /= scale
    np.clip(x, -Z_LIMIT, Z_LIMIT, out=x)
    norm = np.sqrt(np.einsum("ij,ij->i", x, x))[:, None]
    np.divide(x, norm, out=x, where=norm > 0)
    return x


def _design(x):
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0, ddof=0), STD_FLOOR)
    return _normalize(x, center, scale), center, scale


def _project(z, y):
    gram = z @ z.T
    gram.flat[:: len(z) + 1] += ALPHA
    dual = np.linalg.solve(gram, y)
    # Linear kernel. Associate the products once, before seeing test rows.
    weights = z.T @ dual
    require(np.isfinite(weights).all(), "we1_solution")
    return weights


def _scores(z, weights):
    # Independent row reductions also keep ties invariant to batch size.
    result = np.einsum("ij,j->i", z, weights, optimize=False)
    require(np.isfinite(result).all(), "we1_margin")
    return result


def _fold(features, cases, held):
    """Return only evaluated positions, margins and a training-only cutoff."""
    fit = np.array(
        [c.split == "fit" and c.primary and c.pair != held for c in cases],
        dtype=np.bool_,
    )
    y = np.array(
        [1.0 if c.target else -1.0 for c, take in zip(cases, fit, strict=True) if take],
        dtype=np.float64,
    )
    require(len(y) == (408 if held is None else 384) and y.sum() == 0, "we1_balance")
    train, center, scale = _design(features[fit].astype(np.float64, order="C"))
    weights = _project(train, y)
    fitted = _scores(train, weights)
    cutoff = max(0.0, float(fitted[y < 0].max()))
    # In sample, use exactly the same fitted values that set the threshold.
    indices = (
        np.flatnonzero(~fit)
        if held is None
        else np.array([i for i, c in enumerate(cases) if c.pair == held], dtype=np.intp)
    )
    require(not fit[indices].any(), "we1_overlap")
    test = _normalize(features[indices].astype(np.float64, order="C"), center, scale)
    values = _scores(test, weights)
    if held is not None:
        return indices, values, cutoff
    both = np.empty(len(cases), dtype=np.float64)
    both[fit], both[indices] = fitted, values
    return np.arange(len(cases)), both, cutoff


def _predictions(features, cases):
    _, full, cutoff = _fold(features, cases, None)
    full_gates = np.full(len(cases), cutoff, dtype=np.float64)
    # Extra templates never appear in training. Their embargo is already
    # complete in the full primary model.
    held_scores, held_gates = full.copy(), full_gates.copy()
    templates = sorted({c.pair for c in cases if c.primary})
    require(len(templates) == 17, "we1_templates")
    for template in templates:
        indices, values, gate = _fold(features, cases, template)
        require(len(indices) == 40, "we1_template_size")
        held_scores[indices] = values
        held_gates[indices] = gate
    return {
        "leave_one_template_out": (held_scores, held_gates),
        "all_fit": (full, full_gates),
    }


def _count(mask):
    return int(np.count_nonzero(mask))


def _method(decisions):
    positive, negative = decisions.T
    hits, alarms = _count(positive), _count(negative)
    return dict(
        target_only=_count(positive & ~negative),
        both=_count(positive & negative),
        control_only=_count(~positive & negative),
        neither=_count(~positive & ~negative),
        target_hits=hits,
        false_alarms=alarms,
        sensitivity_pct=round(100 * hits / len(positive), 2),
        false_alarm_pct=round(100 * alarms / len(negative), 2),
    )


def _changes(after, before):
    a, b = after.T
    x, y = before.T
    new, old = a & ~b, x & ~y
    return dict(
        pairs_gained=_count(new & ~old),
        pairs_lost=_count(old & ~new),
        target_gained=_count(a & ~x),
        target_lost=_count(x & ~a),
        contrast_added=_count(b & ~y),
        contrast_removed=_count(y & ~b),
    )


def _choices(margins, gates, turbo):
    positive, strict = margins > 0, margins > gates
    return {
        name: flags.reshape(-1, 2)
        for name, flags in (
            ("turbo", turbo),
            ("margin", positive),
            ("strict", strict),
            ("margin_and_turbo", positive & turbo),
            ("strict_and_turbo", strict & turbo),
        )
    }


def _report(cases, turbo, margins, gates):
    scores = margins.reshape(-1, 2)
    methods = _choices(margins, gates, turbo)
    pairs = cases[::2]
    twins = [i for i, c in enumerate(pairs) if c.group == TWIN]
    require(
        np.all(scores[twins, 0] == scores[twins, 1])
        and all(np.all(v[twins, 0] == v[twins, 1]) for v in methods.values()),
        "we1_twin_prediction",
    )

    def summarize_pairs(indices):
        a, b = scores[indices].T
        selected = {k: values[indices] for k, values in methods.items()}
        return dict(
            pairs=len(indices),
            ranking=dict(
                positive_higher=_count(a > b),
                ties=_count(a == b),
                negative_higher=_count(a < b),
            ),
            methods={k: _method(v) for k, v in selected.items()},
            changes={
                f"{name}_vs_{base}": _changes(selected[name], selected[base])
                for name, base in COMPARISONS
            },
        )

    def partition(split, primary):
        indices = [
            i for i, p in enumerate(pairs) if p.split == split and p.primary == primary
        ]
        result = summarize_pairs(indices)
        for field in ("group", "form", "profile"):
            groups = defaultdict(list)
            for i in indices:
                groups[getattr(pairs[i], field)].append(i)
            result["by_" + field] = {k: summarize_pairs(v) for k, v in groups.items()}
        result["controls"] = {
            name: summarize_pairs(group)
            for name, names in CONTROLS.items()
            if (group := [i for i in indices if pairs[i].group in names])
        }
        return result

    return {
        split: dict(primary=partition(split, True), extras=partition(split, False))
        for split in bank.SPEAKERS
    }


def summarize(features, rows):
    """Score exactly the registered WE1-S grid. Never return per-example data."""
    try:
        cases, turbo = _inputs(features, rows)
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            predictions = _predictions(features, cases)
        return dict(
            schema="nexa-encoded-off-score-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            settings=dict(
                rows=SHAPE[0],
                columns=SHAPE[1],
                std_floor=STD_FLOOR,
                z_limit=Z_LIMIT,
                alpha=ALPHA,
                primary_fit_pairs=204,
                held_out_fit_pairs=192,
                held_out_primary_templates=17,
            ),
            **{
                name: _report(cases, turbo, values, gates)
                for name, (values, gates) in predictions.items()
            },
        )
    except Invalid as exc:
        raise ValueError(str(exc)) from None
    except (
        TypeError,
        KeyError,
        ValueError,
        OverflowError,
        FloatingPointError,
        np.linalg.LinAlgError,
    ):
        raise ValueError("malformed_encoded_grid") from None
