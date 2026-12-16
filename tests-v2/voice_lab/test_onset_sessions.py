"""Closed LP5 factorial design. Synthetic metadata only."""

import copy

import pytest

import onset_sessions as trial
from experiment import Invalid
from verifier_io import encode, sha


def example():
    clips = {}
    cases = {}
    rows = []
    for i in range(74):
        key = f"example-{i//2}"
        cases[key] = None
        j = i % 2
        start = 0 if not j else 1280 + (33280 if i < 4 else 0)
        raw = bytes([i % 67]) * 4 * 1280
        meta = dict(
            id=key,
            clip=j,
            start=start,
            end=start + 1280,
            paired_source=dict(pcm=sha(raw)),
            leading_speech_cut=i in (27, 29),
        )
        clips[key, j] = (meta, raw)
        rows.append(
            dict(
                meta,
                reads=[
                    dict(
                        text="ensayo",
                        avg_logprob=-0.1,
                        compression_ratio=1,
                        no_speech_prob=0,
                    )
                ],
            )
        )
    return cases, clips, rows


@pytest.mark.parametrize(
    "fault", ["original", "count", "order", "read", "geometry", "signal", "cut"]
)
def test_rows(fault):
    cases, clips, rows = example()
    if fault == "original":
        trial.verify_rows(cases, clips, rows)
        return
    if fault == "count":
        rows.pop()
    if fault == "order":
        rows.reverse()
    if fault == "read":
        rows[25]["reads"][0]["field"] = 1
    if fault == "geometry":
        rows[1]["start"] -= 33280
        clips["example-0", 1][0]["start"] -= 33280
    if fault == "signal":
        k = next(iter(clips))
        clips[k] = (clips[k][0], b"")
    if fault == "cut":
        rows[27]["leading_speech_cut"] = False
        clips["example-13", 1][0]["leading_speech_cut"] = False
    with pytest.raises(Invalid):
        trial.verify_rows(cases, clips, rows)


def test_rows_immutable_and_typed():
    _, _, rows = example()
    previous = copy.deepcopy(rows)
    mapped = trial.decisions(rows, ("quiet", "continued"))
    assert previous == rows
    assert [x["command_tail"] for x in mapped.values()] == ["quiet", "continued"] * 37
    for wrong in [("quiet",), ("bad", "quiet"), ("unknown", "continued", "quiet")]:
        with pytest.raises(Invalid):
            trial.decisions(rows, wrong)
    with pytest.raises(Invalid):
        trial.decisions(rows + rows[:1], ("quiet", "unknown"))


def test_complete_matrix_with_separate_redeliveries(monkeypatch, tmp_path):
    cases, _, rows = example()
    counts = []

    def stage(record, name, cmd, dest, env):
        assert (
            cmd[-1] == name == trial.brain.RUST
            and "--ignored" in cmd
            and "--offline" in cmd
        )
        assert env["NEXA_LAB_CONCURRENCY"] == "4" and env["NEXA_LAB_POLICY"] == "onset"
        counts.append((env["NEXA_LAB_TREATMENT"], env.get("NEXA_LAB_SUGGESTION")))
        data = encode({"fake": len(counts)})
        trial.save(dest, data)
        record["artifacts"][dest.name] = sha(data)
        record["steps"].append(name)

    def load(p, t, digest, suggestion, method, arm):
        assert (
            method == "onset" and p.is_file() and suggestion in trial.PROFILES.values()
        )
        assert sha(b"".join(map(encode, t.values()))) == digest
        return t, t if arm == "repeat" else {}

    monkeypatch.setattr(trial.exp, "stage", stage)
    monkeypatch.setattr(trial.receipts, "load", load)
    monkeypatch.setattr(trial.score, "summarize", lambda c, d, m, r: len(m) + len(r))
    result, artifacts = trial.compare(tmp_path, cases, rows, True)
    assert len(set(counts)) == 6 and len(counts) == 54
    assert len(result) == 54 and len(set(artifacts.values())) == 63
    assert all(n == (148 if k.endswith("-repeat") else 74) for k, n in result.items())
    assert trial.compare(tmp_path, cases, rows, False) == (result, artifacts)
    assert len(counts) == 54
    (tmp_path / "unknown-quiet.decisions.jsonl").write_bytes(b"replaced")
    with pytest.raises(Invalid):
        trial.compare(tmp_path, cases, rows, False)


@pytest.mark.parametrize("verify", [False, True])
def test_rejects_unsafe_destinations_without_echo(tmp_path, capsys, verify):
    out = tmp_path.resolve()
    values = [
        z
        for k in ("root", "plan", "a", "b", "reads", "output")
        for z in ("--" + k, str(out))
    ]
    if verify:
        values.extend(["--verify", "wrong"])
    assert trial.main(values) == 1 and list(out.iterdir()) == []
    assert capsys.readouterr().err == "lp5_simulation_failed\n"
