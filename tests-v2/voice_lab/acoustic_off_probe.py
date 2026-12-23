"""AP955. WE1's OFF comparison on three synthetic mHuBERT views.

Only OFF supplies labels. The caller authenticates each matrix and checks
disjoint audio before handing over the unlabelled transfer rows. The veto
here covers OFF only. A margin is diagnostic and never authorizes an action.
"""

import re

import numpy as np

import encoded_off_score as we1
from experiment import Invalid, require
from hybrid_run import sha


def _matrix(x, width):
    return (
        type(x) is np.ndarray
        and x.ndim == 2
        and x.shape[1] == width
        and x.dtype == np.float32
        and x.dtype.metadata is None
        and np.isfinite(x).all()
    )


def _inputs(view, features, rows, transfer):
    widths = {"mean": 768, "thirds": 4608, "eighths": 6144}
    require(type(view) is str and view in widths, "ap955_view")
    # WE1's _inputs binds 6400 columns. Keep the same grid and exact twin
    # checks at the actual feature width without changing its global shape.
    require(_matrix(features, widths[view]), "ap955_features")
    require(_matrix(transfer, widths[view]), "ap955_transfer")
    cases = tuple(we1.bank.grid())
    require(
        type(rows) is list and len(rows) == len(features) == len(cases) == 960,
        "ap955_size",
    )
    seen = set()
    for i, (case, row) in enumerate(zip(cases, rows, strict=True)):
        require(
            type(row) is dict
            and row.keys() == {"id", "turbo", "wave"}
            and all(type(k) is str for k in row)
            and type(row["id"]) is str
            and row["id"] == case.key
            and type(row["turbo"]) is bool
            and type(row["wave"]) is str
            and re.fullmatch("[0-9a-f]{64}", row["wave"]),
            "we1_row",
        )
        if case.group == we1.TWIN and not case.target:
            require(
                rows[i - 1]["wave"] == row["wave"]
                and rows[i - 1]["turbo"] == row["turbo"]
                and features[i - 1].tobytes() == features[i].tobytes(),
                "we1_twin",
            )
        else:
            require(row["wave"] not in seen, "we1_duplicate_wave")
            seen.add(row["wave"])
    require(len(seen) == 940, "we1_inventory")
    return cases, np.array([row["turbo"] for row in rows], dtype=np.bool_)


def _apply(features, center, scale, weights):
    result = np.empty(len(features), dtype=np.float64)
    for i in range(0, len(features), 256):
        batch = features[i : i + 256].astype(np.float64, order="C")
        result[i : i + 256] = we1._scores(we1._normalize(batch, center, scale), weights)
    return result


def _predictions(features, cases, transfer):
    # Keep the all-fit coefficients just long enough to score both populations.
    # WE1._fold discards them, so use its primitives for this one fit only.
    fit = np.array([c.split == "fit" and c.primary for c in cases])
    y = np.array(
        [1.0 if c.target else -1.0 for c, take in zip(cases, fit, strict=True) if take],
        dtype=np.float64,
    )
    require(len(y) == 408 and y.sum() == 0, "we1_balance")
    z, center, scale = we1._design(features[fit].astype(np.float64, order="C"))
    weights = we1._project(z, y)
    full = np.empty(len(cases), dtype=np.float64)
    fitted = we1._scores(z, weights)
    full[fit] = fitted
    cutoff = max(0.0, float(fitted[y < 0].max()))
    full[~fit] = _apply(features[~fit], center, scale, weights)
    gates = np.full(len(cases), cutoff, dtype=np.float64)

    # Every extra template was already excluded from the full model.
    held, thresholds = full.copy(), gates.copy()
    templates = sorted({c.pair for c in cases if c.primary})
    require(len(templates) == 17, "we1_templates")
    for template in templates:
        indices, values, gate = we1._fold(features, cases, template)
        require(len(indices) == 40, "we1_template_size")
        held[indices], thresholds[indices] = values, gate
    predictions = dict(leave_one_template_out=(held, thresholds), all_fit=(full, gates))
    return predictions, _apply(transfer, center, scale, weights), cutoff


def _counts(cell):
    for values in cell["methods"].values():
        values.update(
            true_positives=values["target_hits"],
            false_negatives=cell["pairs"] - values["target_hits"],
            false_positives=values["false_alarms"],
            true_negatives=cell["pairs"] - values["false_alarms"],
            complete_pairs=values["target_only"],
        )


def _summary(cases, turbo, scores, gates):
    report = we1._report(cases, turbo, scores, gates)
    veto = {}
    for split, parts in report.items():
        # Count only the two disjoint populations, never their overlapping views.
        for cell in parts.values():
            _counts(cell)
            for field in ("by_group", "by_form", "by_profile", "controls"):
                for group in cell[field].values():
                    _counts(group)
        for method in parts["primary"]["methods"]:
            reasons = veto.setdefault(method, [])
            outcomes = [cell["methods"][method] for cell in parts.values()]
            if any(row["false_alarms"] for row in outcomes):
                reasons.append(f"{split}_false_alarm")
            if not parts["primary"]["methods"][method]["target_hits"]:
                reasons.append(f"{split}_no_detection")
    return report, veto


def evaluate(view, features, rows, transfer):
    """Return OFF aggregates, transfer margins in input order and the strict cut.

    Each OFF regime and method has separate veto reasons per split. An alarm
    on either primary or extra controls counts, including the identical twins.
    Extras cannot compensate for a detector that abstains on all primary targets.
    Only the all-fit model is used for transfer. Both thresholds use strict >.
    """
    cases, turbo = _inputs(view, features, rows, transfer)
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            predictions, margins, cutoff = _predictions(features, cases, transfer)
    except (FloatingPointError, np.linalg.LinAlgError):
        raise Invalid("ap955_fit") from None
    report = dict(
        schema="nexa-synthetic-ap955-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        independent_validation=False,
        view=view,
        settings=dict(
            rows=len(cases),
            columns=features.shape[1],
            std_floor=we1.STD_FLOOR,
            z_limit=we1.Z_LIMIT,
            alpha=we1.ALPHA,
            primary_fit_pairs=204,
            held_out_fit_pairs=192,
            held_out_primary_templates=17,
        ),
        veto={},
        score_digests={},
    )
    for name, data in predictions.items():
        report[name], report["veto"][name] = _summary(cases, turbo, *data)
        report["score_digests"][name] = {
            kind: sha(values.astype("<f8", copy=False).tobytes())
            for kind, values in zip(("scores", "gates"), data, strict=True)
        }
    return report, margins, cutoff
