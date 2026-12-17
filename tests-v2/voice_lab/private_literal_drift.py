"""WN10-E. Account for every changed gate against the frozen synthetic references."""

import os
from pathlib import Path
import resource
import signal
import sys

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import private_literal_drift_inputs as inputs
import private_literal_drift_score as score
import private_literal_run as direct
import profile_stage as store

FILE = "wn10-drift.json"


def repeat(root, ml, conflicts, reverse):
    """An independent CPU reader for each order, with a second forward pass for masses."""
    reader = ml.LiteralProbe(root / "assets" / "char")
    observations = {}
    for c in reversed(conflicts) if reverse else conflicts:
        _, _, pin, clip = c.slot
        require(
            c.before != c.after
            and c.index not in observations
            and direct.data.prior.inputs.key(clip) == pin,
            "drift_clip",
        )
        reading = reader.evaluate(clip, stop=lambda: False)
        require(
            tuple(direct._decode(ml, reading, len(clip))) == c.after
            and reader._session is not None,
            "drift_replay",
        )
        # The original reader zeroes its scratch on return. Reuse the exact
        # WN6 front end on this pinned CPU session. Never patch the worker.
        prob = direct.data.prior.front.posterior(reader._session, clip)
        try:
            token = sha(prob.tobytes())
            vote = direct._original(ml, c.slot, prob)
            masses = ml._masses(prob)
            delta = score.posterior_delta(c.prob, prob)
            require(
                tuple(vote) == c.after
                and delta["changed_cells"] > 0
                and token == sha(prob.tobytes())
                and direct.data.prior.inputs.key(clip) == pin,
                "drift_replay_changed",
            )
            observations[c.index] = (token, masses, delta)
        finally:
            prob.fill(0)
    return observations


def result(root, pin, reviews, reverse=False):
    source = inputs.source(root, pin, reviews)
    ml, runtime = direct._worker()
    truth, prior = inputs.history(root)
    key, receipt, masses, conflicts = inputs.evidence(root, pin, reviews, ml, runtime)
    a = repeat(root, ml, conflicts, reverse)
    b = repeat(root, ml, conflicts, not reverse)
    require(encode(a) == encode(b), "drift_changed_order")
    rechecked = {k: (m, d) for k, (_, m, d) in a.items()}
    report = score.reconcile(truth, prior, receipt, masses, rechecked)
    require(
        source == inputs.source(root, pin, reviews)
        and encode([truth, prior]) == encode(inputs.history(root)),
        "drift_source_changed",
    )
    return dict(
        schema="wn10-literal-drift-v1",
        synthetic_only=True,
        production_authorized=False,
        physical_actions_measured=False,
        independent_validation=False,
        causal_attribution=False,
        measured_new_matrices="discordant_only",
        compared_with_wn6_by_row=False,
        identity=dict(**source, old_ort="1.24.3", runtime=runtime, wn10_semantics=key),
        **report,
    )


def run(root, inputs_pin, reviews, verify=None):
    store.private(root, folder=True)
    out = root / FILE
    if verify is None:
        require(not os.path.lexists(out), "drift_occupied")
        prior = None
    else:
        prior = store.locked(out, inputs.uds.pin(verify))
    body = encode(result(root, inputs_pin, reviews, reverse=prior is not None))
    if prior is None:
        require(len(body) <= store.LIMIT, "drift_size")
        store.publish(out, body)
    else:
        require(body == prior, "drift_reconstruction")
    require(store.locked(out, sha(body)) == body, "drift_publication")
    return sha(body)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--inputs", required=True)
    p.add_argument("--reviews", nargs=2, required=True)
    p.add_argument("--verify")
    args = p.parse_args(argv)
    try:
        require(
            os.environ.get("CUDA_VISIBLE_DEVICES") == ""
            and os.environ.get("HF_HUB_OFFLINE") == "1",
            "drift_environment",
        )
        print(run(args.root, args.inputs, args.reviews, args.verify))
    except Exception:
        print("wn10_drift_failed", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
