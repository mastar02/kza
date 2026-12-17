"""WE2. Bind a pair of models to two fits before accessing the transfer grid."""

import math
from pathlib import Path
import numpy as np

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as stage
import wake_elastic_bank as data
from wake_elastic_fit import Model, fit

BANK_SOURCE = "db22e53732222b90df3d985e99d44ebd827ad54f"
ARMS = ("diagonal", "elastic")
FILE = "fit.json"


def _identity(root):
    scripts = (
        "adapt_name.py",
        "wake_elastic_fit.py",
        "wake_elastic_metric.py",
        "wake_elastic_training.py",
    )
    sources, _, pins, _ = data._inputs(root)
    return dict(
        source=sources,
        models=pins,
        training={n: exp.digest(exp.LAB / n) for n in scripts},
    )


def _params(model):
    return dict(
        method=model.method,
        center=model.center.tolist(),
        scale=model.scale.tolist(),
        templates=model.templates.tolist(),
        cut=model.cut,
    )


def _unpack(name, params):
    try:
        require(
            type(params) is dict
            and set(params) == {"center", "scale", "templates", "cut", "method"}
            and name in ARMS
            and params["method"] == name,
            "we2_method",
        )
        m = Model(
            *(
                np.asarray(params[k], dtype=np.float64)
                for k in ("center", "scale", "templates")
            ),
            params["cut"],
            name,
        )
        require(encode(_params(m)) == encode(params), "we2_values")
    except (ValueError, TypeError, OverflowError):
        raise exp.Invalid("we2_parameter") from None
    return m


def _distance(a, b, elastic):
    # Independent reference. Compute the entire distance plane in one
    # step, then follow a scalar path from the *opposite* corner.
    cost = np.mean(np.square(a[:, None, :] - b[None, :, :]), axis=-1, dtype=np.float64)
    if not elastic:
        return math.fsum(cost.diagonal()) / 12
    dp = np.full((13, 13), np.inf)
    dp[12, 12] = 0.0
    for i in reversed(range(12)):
        for j in reversed(range(12)):
            if abs(i - j) <= 2:
                dp[i, j] = cost[i, j] + min(
                    dp[i + 1, j + 1], dp[i + 1, j] + 0.05, dp[i, j + 1] + 0.05
                )
    return dp[0, 0] / 12


def audit(model, windows):
    checked = 0
    max_diff = 0.0
    for seq, k in windows:
        require(len(seq) >= 12 and 12 <= k <= len(seq), "we2_range")
        values = (seq[k - 12 : k].astype(np.float64) - model.center) / model.scale
        distances = [
            _distance(values, template, model.method == "elastic")
            for template in model.templates
        ]
        margin = min(distances[6:]) - min(distances[:6])
        expected = float(np.round(margin, 8))
        observed = float(model.scan(seq)[k - 12])
        delta = abs(observed - expected)
        require(
            delta <= 1.00001e-8 and (expected > model.cut) == (observed > model.cut),
            "we2_oracle",
        )
        require(
            observed == model.scan(seq[:k])[-1] == model.scan(seq[k - 12 : k])[0],
            "we2_causal",
        )
        checked += 1
        max_diff = max(delta, max_diff)
    require(checked > 0, "we2_audit")
    return dict(n=checked, max_difference=max_diff)


def _payload(models, report, inventory, identity, checks):
    require(
        set(models) == set(ARMS)
        and type(report) is dict
        and report.get("schema") == "nexa-wake-elastic-fit-v1"
        and set(checks) == set(ARMS)
        and all(
            m.method == key and report["calibration"][key]["cut"] == m.cut
            for key, m in models.items()
        ),
        "we2_fits",
    )
    return encode(
        dict(
            schema="we2-locked-models-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            independent_validation=False,
            inventory=inventory,
            bank_git=BANK_SOURCE,
            identity=identity,
            report=report,
            models={k: _params(m) for k, m in models.items()},
            checks=checks,
        )
    )


def train(root: Path, seal: str):
    spec = _identity(root)
    x, tracks = data.load(root, seal, BANK_SOURCE)
    vectors = sha(x.tobytes())
    grid = sha(encode([vars(t) for t in tracks]))
    x.flags.writeable = False

    def run():
        models, report = fit(x, tracks)
        checks = {
            name: audit(m, ((x[i], 12 + (i * 11) % 65) for i in range(0, len(x), 27)))
            for name, m in models.items()
        }
        require(
            sha(x.tobytes()) == vectors
            and sha(encode([vars(t) for t in tracks])) == grid,
            "we2_mutated",
        )
        return _payload(models, report, seal, spec, checks)

    first = run()
    require(first == run() and spec == _identity(root), "we2_fit_repeat")
    x2, t2 = data.load(root, seal, BANK_SOURCE)
    require(x2.tobytes() == x.tobytes() and t2 == tracks, "we2_fit_changed")
    stage.store_new(root, root / "we2-trained", {FILE: first})
    return sha(first)


def load(root: Path, inventory: str, training: str, git: str):
    path = root / "we2-trained"
    stage.private(path, folder=True)
    require([p.name for p in path.iterdir()] == [FILE], "we2_disk")
    raw = stage.locked(path / FILE, training)
    index = stage.record(raw, "we2_record")
    spec = _identity(root)
    spec["source"]["git"] = git
    require(
        type(index) is dict
        and set(index.get("models", {})) == set(ARMS)
        and index.get("inventory") == inventory
        and index.get("identity") == spec,
        "we2_identity",
    )
    models = {name: _unpack(name, params) for name, params in index["models"].items()}
    require(
        raw == _payload(models, index["report"], inventory, spec, index["checks"]),
        "we2_integrity",
    )
    data.load(root, inventory, BANK_SOURCE)
    return models
