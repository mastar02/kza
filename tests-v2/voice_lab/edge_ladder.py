"""LP206-S. Compare each fixed margin to S0 in one suite, reader and pass.

The caller binds both inputs to the same signals, references and reader.
Compact cells can only attest to reference counts and flags. A veto here
concerns the synthetic experiment and grants no authority.
"""

import edge_outcomes as scoring
from experiment import require


def _result(panel, missing):
    return dict(
        panel=panel,
        missing_s3=missing,
        veto=bool(missing) or (panel is not None and panel["veto"]),
    )


def report(outer, inner):
    """Compare S0/S3 with S1/S2, retaining every position including controls."""
    require(
        type(outer) is type(inner) is tuple and len(outer) == len(inner),
        "lp206_rows",
    )
    if not outer:
        return {name: _result(None, []) for name in ("s1", "s2", "s3")}

    # Validate both original pairs before projecting the two new contrasts.
    final = scoring.report(outer)
    scoring._groups(inner)
    pairs = {"s1": [], "s2": []}
    missing = {name: [] for name in pairs}
    for (i, tags, a), (j, other, b) in zip(outer, inner, strict=True):
        require(i == j and tags == other, "lp206_alignment")
        s0, s1 = a["current"], b["current"]
        s2, s3 = b["candidate"], a["candidate"]
        require(
            s0["full"] <= s1["full"] <= s2["full"] <= s3["full"],
            "lp206_coverage",
        )
        # The LP200 reports check all fixed fields against S0. The rival
        # flag is only observable on certain readings, which may exclude S0.
        rivals = {
            c["rival_to_nexa"] for c in (s0, s1, s2, s3) if c["named_without_address"]
        }
        require(len(rivals) <= 1, "lp206_reference")
        for name, cell in (("s1", s1), ("s2", s2)):
            pairs[name].append((i, tags, dict(current=s0, candidate=cell)))
            if s3["full"] and not cell["full"]:
                missing[name].append(i)

    return dict(
        s1=_result(scoring.report(tuple(pairs["s1"])), missing["s1"]),
        s2=_result(scoring.report(tuple(pairs["s2"])), missing["s2"]),
        s3=_result(final, []),
    )
