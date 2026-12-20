"""Full synthetic FT109 envelopes, including the real FT63 receipt evaluator."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

import delivery_repeat_score as lab
from experiment import Invalid
from hybrid_run import encode, sha
import test_delivery_echo as inputs
import test_delivery_echo_receipts as wire
import test_delivery_echo_tables as fixtures

campaign, archive, sealed = inputs.campaign, inputs.archive, inputs.sealed
echo = lab.echo
_PRIVATE = lab.stage.private
LEFT, RIGHT = "a" * 40, "b" * 40
BATCH = "turn_on-forward.jsonl"


def _examples(data):
    cases, _, baseline, items = data
    good, controls, examples = [], [], {}
    for model in echo.MODELS:
        for k, item in items.items():
            if item is None:
                continue
            case = cases[k]
            p = echo.payload(case, baseline[k], item, model)
            _, _, row = wire._attempt(
                {0: case}, case["goal"], case["initial"], p["kind"], model
            )
            row["command_tail"] = p["command_tail"]
            wire._seal(case, p, row)
            examples[p["key"]] = (k, row)
            if model == "turn_on":
                if not case["request"]:
                    controls.append(k)
                elif (
                    case["action"]
                    and lab.tables._projection(
                        case,
                        item,
                        baseline[k]["bits"],
                        echo.receipts.verify(case, p, row),
                    )["success"]
                ):
                    good.append(k)
    return examples, good, controls


@pytest.fixture(scope="module")
def bundle(sealed):
    data = echo.inputs.load(inputs.ROOT)
    cases, _, _, items = data
    examples, good, controls = _examples(data)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(lab.stage, "private", _PRIVATE)
        m.setattr(echo, "CASES", sha(encode(cases)))
        m.setattr(echo, "INVENTORY", sha(encode(list(items.items()))))
        m.setattr(echo.inputs, "load", lambda _: data)
        panels = {}
        for rev in ("c" * 40, LEFT, RIGHT):
            binary = sha(encode(rev))
            src = dict(git=rev, binary=binary, test=echo.TEST)
            m.setattr(echo, "_target", lambda *_, src=src: (src, 1))
            series = iter(echo.series(False))

            def fake(root, path, stamp, body, *, rev=rev, series=series):
                model, order, _ = next(series)
                rows = []
                for line in body.splitlines():
                    p = lab.stage.record(line, "fixture")
                    k, example = examples[p["key"]]
                    row = deepcopy(example)
                    if model == "turn_on" and order == "forward":
                        # Identical success totals hide one loss and one gain.
                        if (rev, k) in ((LEFT, good[0]), (RIGHT, good[1])):
                            fixtures._untouched(row)
                        if rev == RIGHT and k == controls[0]:
                            row["llm_calls"] = 3
                        if rev == RIGHT and k == controls[1]:
                            row["reason"] = inputs.PRIVATE  # wire only
                    if (
                        model == "turn_on"
                        and order == "reverse"
                        and rev == RIGHT
                        and k == good[2]
                    ):
                        fixtures._duplicate(row)
                    rows.append(encode(row))
                return b"".join(rows)

            m.setattr(echo, "execute", fake)
            files = echo._files(inputs.ROOT, None, binary, False, None)
            seal = sha(files[echo.INDEX])
            panels[rev] = ((rev, binary, seal), files)

        def forbidden(*args, **kwargs):
            pytest.fail("offline score must not enter binary code paths")

        for name in ("execute", "_files", "_target"):
            m.setattr(echo, name, forbidden)
        original, anchor = panels["c" * 40]
        m.setattr(lab, "FT63", original[2])
        left, a = panels[LEFT]
        right, b = panels[RIGHT]
        yield SimpleNamespace(
            data=data,
            anchor=anchor,
            a=a,
            b=b,
            left=left,
            right=right,
            schedule=lab._schedule(data),
        )


@pytest.fixture
def root(tmp_path, bundle):
    path = tmp_path.resolve()
    path.chmod(0o700)
    lab.stage.store_new(path, path / "ft63-echo1", bundle.anchor)
    lab.stage.store_new(path, lab.repeat.folder(path, LEFT), bundle.a)
    lab.stage.store_new(path, lab.repeat.folder(path, RIGHT), bundle.b)
    return path


def _cli(root, d):
    return [str(root), "--ft63", lab.FT63, "--left", *d.left, "--right", *d.right]


def test_cli_rebuilds_all_schedules_and_contrasts_individuals(root, bundle, capsys):
    args = _cli(root, bundle)
    assert lab.main(args) == 0
    out = root / f"ft109-score-{LEFT}-{RIGHT}"
    path = out / lab.SUMMARY
    raw = path.read_bytes()
    seal = sha(raw)
    assert capsys.readouterr() == (seal + "\n", "")
    stamp = path.stat()
    assert lab.main([*args, "--verify", seal]) == 0
    assert capsys.readouterr() == (seal + "\n", "")
    assert path.stat() == stamp
    assert lab.main(args) == 1
    assert lab.main([*args, "--verify", "0" * 64]) == 1
    assert lab.main([*args, "--ft63", lab.FT63]) == 1
    assert capsys.readouterr() == ("", "")
    assert raw == path.read_bytes() and len(raw) < lab.stage.LIMIT
    cases, ledger, *_ = bundle.data
    for secret in (
        next(iter(cases)),
        next(e["key"] for e in ledger.values() if e),
        inputs.PRIVATE,
        "Nexa",
        "escritorio",
        str(root),
    ):
        assert secret.encode() not in raw
    record = lab.stage.record(raw, "fixture")
    assert record["synthetic_only"] and not record["physical_actions_measured"]
    assert record["source"]["driver"] == lab._DRIVER
    assert record["inputs"]["left"]["index"] == bundle.left[2]
    models = record["models"]
    assert set(models) == set(echo.MODELS)
    for model, table in models.items():
        for order in echo.ORDERS:
            cells = table[order]
            all_rows = cells["all"]
            assert (all_rows["n"], all_rows["absent"], all_rows["delivered"]) == (
                1204,
                892,
                312,
            )
            assert all_rows["coverage"] + all_rows["partial"] == 312
            assert all_rows["covered_hit"]["left"] <= all_rows["coverage"]
            assert (
                all_rows["covered_hit"]["right"] <= all_rows["fields"]["hit"]["right"]
            )
            assert cells["request"]["delivered"] == 132
            assert cells["control"]["delivered"] == 180
            assert cells["off_literal"]["n"] == 6
            assert cells["by_kind"]["absent"]["delivered"] == 0
            if model != "turn_on":
                assert all_rows["different_wire"] == all_rows["different_bits"] == 0
                assert all(
                    counts["left_only"] == counts["right_only"] == 0
                    for counts in all_rows["bits"].values()
                )
    changed = models["turn_on"]
    rows = changed["forward"]["request"]
    success = rows["bits"]["success"]
    assert success["left"] == success["right"]
    assert success["left_only"] == success["right_only"] == 1
    assert rows["different_bits"] == 2
    assert rows["left_vs_ft63"] == rows["right_vs_ft63"] == 1
    controls = changed["forward"]["control"]
    assert controls["different_wire"] == 2
    assert controls["different"] == controls["different_bits"] == 1
    assert controls["bits"]["exposure"]["right_only"] == 1
    assert (
        controls["bits"]["success"]["left"] == controls["bits"]["success"]["right"] == 0
    )
    assert controls["fields"]["llm_calls"] == dict(left=0, right=3, changed=1)
    rev = changed["reverse"]["all"]
    assert (
        rev["bits"]["risky"]["right_only"]
        == rev["bits"]["duplicate"]["right_only"]
        == 1
    )
    assert changed["discordance"]["right"]["all"]["different"] == 3

    # A valid external seal for a different summary cannot suppress recomputation.
    record["models"]["silent"]["forward"]["all"]["absent"] = 0
    path.write_bytes(encode(record))
    with pytest.raises(Invalid, match="ft109c_recheck"):
        lab.run(root, lab.FT63, bundle.left, bundle.right, sha(encode(record)))


def test_endpoints_and_external_seals_are_required(root, bundle, capsys):
    left, right = bundle.left, bundle.right
    for bad in (
        ("../" + left[0], *left[1:]),
        (left[0].upper(), *left[1:]),
        (left[0], "", left[2]),
        (left[0], left[1], 1),
        left[:-1],
        right,
        (left[0], right[1], left[2]),
        (left[0], left[1], right[2]),
        (left[0], left[1], "0" * 64),
    ):
        with pytest.raises(Invalid):
            lab.run(root, lab.FT63, bad, right)
    with pytest.raises(Invalid, match="ft109c_anchor"):
        lab.run(root, "f" * 64, left, right)
    with pytest.raises(Invalid, match="ft109c_pin"):
        lab.run(root, lab.FT63, left, right, verify="A" * 64)
    # Even if both external index pins are swapped, the input directories are fixed.
    with pytest.raises(Invalid, match="ac7_seal"):
        lab.run(root, lab.FT63, (*left[:2], right[2]), (*right[:2], left[2]))
    assert lab.main([*_cli(root, bundle), "--right", *right]) == 1
    with pytest.raises(SystemExit):
        lab.main([*_cli(root, bundle), "--path", inputs.PRIVATE])
    out, err = capsys.readouterr()
    assert not out and inputs.PRIVATE not in err
    assert len(list(root.iterdir())) == 3


@pytest.mark.parametrize(
    "field,expected",
    [
        ("source", "ft109_identity"),
        ("cases", "ft109_identity"),
        ("deliveries", "ft109_identity"),
        ("schema", "ft109_identity"),
        ("extra", "ft109_identity"),
        ("inputs", "ft109c_schedule"),
        ("order", "ft109c_schedule"),
        ("pilot", "ft109_identity"),
    ],
)
def test_resealed_envelope_with_wrong_binding(bundle, field, expected):
    files = bundle.a.copy()
    manifest = lab.stage.record(files[echo.INDEX], "fixture")
    if field == "inputs":
        manifest[field][BATCH] = manifest[field]["turn_on-reverse.jsonl"]
    elif field == "source":
        manifest[field]["test"] = "other"
    else:
        manifest[field] = True if field == "pilot" else "f" * 64
    files[echo.INDEX] = encode(manifest)
    with pytest.raises(Invalid, match=expected):
        lab._rebuild(
            files,
            sha(files[echo.INDEX]),
            lab._arm(bundle.left)[1],
            bundle.data,
            bundle.schedule,
        )


@pytest.mark.parametrize(
    "mutation,expected",
    [
        ("replace", "ft63_row"),
        ("reverse", "ft63_row"),
        ("short", "ft63_count"),
        ("missing_lf", "ft63_frame"),
        ("duplicate", "ft63_row"),
        ("unknown", "fj1_fields"),
        ("pin", "ft63_row"),
        ("duplicate_key", "ft63_record"),
        ("evidence", "ft63j_evidence"),
        ("summary", "ft109c_table"),
    ],
)
def test_resealed_rows_cannot_inject_or_hide_a_change(bundle, mutation, expected):
    files = bundle.a.copy()
    lines = files[BATCH].splitlines(keepends=True)
    if mutation == "replace":
        lines = [files["turn_off-forward.jsonl"]]
    elif mutation == "reverse":
        lines.reverse()
    elif mutation == "missing_lf":
        lines[-1] = lines[-1].removesuffix(b"\n")
    elif mutation == "short":
        lines.pop()
    elif mutation == "duplicate":
        lines[1] = lines[0]
    elif mutation == "duplicate_key":
        lines[0] = b'{"key":"extra",' + lines[0][1:]
    elif mutation == "summary":
        files[echo.TABLE] = bundle.b[echo.TABLE]
    else:
        row = lab.stage.record(lines[0], "fixture")
        row.update(
            {
                "unknown": {"extra": inputs.PRIVATE},
                "pin": {"input_sha256": "a" * 64},
                "evidence": {"reads_used": True},
            }[mutation]
        )
        lines[0] = encode(row)
    files[BATCH] = b"".join(lines)
    manifest = lab.stage.record(files[echo.INDEX], "fixture")
    manifest["outputs"] = {k: sha(b) for k, b in files.items() if k != echo.INDEX}
    files[echo.INDEX] = encode(manifest)
    with pytest.raises(Invalid, match=expected):
        lab._rebuild(
            files,
            sha(files[echo.INDEX]),
            lab._arm(bundle.left)[1],
            bundle.data,
            bundle.schedule,
        )


@pytest.mark.parametrize("index", range(4))
def test_bound_inventory_includes_all_absences_and_originals(
    root, bundle, monkeypatch, index
):
    other = list(bundle.data)
    other[index] = dict(other[index])
    other[index].pop(next(k for k, v in bundle.data[-1].items() if v is None))
    monkeypatch.setattr(echo.inputs, "load", lambda _: tuple(other))
    with pytest.raises(Invalid, match="ft63_inventory"):
        lab.run(root, lab.FT63, bundle.left, bundle.right)


def test_driver_and_private_directories(root, bundle, monkeypatch):
    args = (root, lab.FT63, bundle.left, bundle.right)
    with monkeypatch.context() as m:
        m.setitem(lab._DRIVER, "delivery_echo_tables", "0" * 64)
        with pytest.raises(Invalid, match="ft109c_driver"):
            lab.run(*args)
    archive = root / "ft63-echo1"
    extra = archive / "extra"
    extra.write_bytes(b"\n")
    with pytest.raises(Invalid, match="ft63_files"):
        lab.run(*args)
    extra.unlink()
    path = archive / BATCH
    path.chmod(0o644)
    with pytest.raises(Invalid, match="ac7_private"):
        lab.run(*args)
    path.unlink()
    path.symlink_to(lab.repeat.folder(root, LEFT) / BATCH)
    with pytest.raises(Invalid, match="ac7_outside"):
        lab.run(*args)


@pytest.mark.parametrize(
    "same_bytes,reason", [(False, "ac7_seal"), (True, "ft109c_changed")]
)
def test_archives_rechecked_before_publication(
    root, bundle, monkeypatch, same_bytes, reason
):
    load = echo._load
    calls = 0

    def drift(path):
        nonlocal calls
        calls += 1
        if calls == 2:
            target = lab.repeat.folder(path, RIGHT) / BATCH
            temp = target.with_suffix(".temporary")
            temp.write_bytes(target.read_bytes() if same_bytes else b"{}\n")
            temp.chmod(0o600)
            temp.replace(target)
        return load(path)

    monkeypatch.setattr(echo, "_load", drift)
    with pytest.raises(Invalid, match=reason):
        lab.run(root, lab.FT63, bundle.left, bundle.right)
    assert calls == 2 and len(list(root.iterdir())) == 3


@pytest.mark.parametrize("source", [None, [], {}, {"git": LEFT}, {"binary": "e" * 64}])
def test_anchor_identity_is_checked_even_with_own_matching_pin(
    bundle, monkeypatch, source
):
    files = bundle.anchor.copy()
    index = lab.stage.record(files[echo.INDEX], "fixture")
    files[echo.INDEX] = encode(dict(index, source=source))
    monkeypatch.setattr(lab, "FT63", sha(files[echo.INDEX]))
    with pytest.raises(Invalid, match="ft109c_anchor"):
        lab._rebuild(files, lab.FT63, None, bundle.data, bundle.schedule)


def test_source_checks_surround_all_saved_archive_reads(root, bundle, monkeypatch):
    source, saved = lab._source, echo._saved
    seen = []

    def reader(*args):
        seen.append("read")
        return saved(*args)

    def changed():
        seen.append("source")
        info = source()
        return dict(info, reader="0" * 64) if "read" in seen else info

    monkeypatch.setattr(lab, "_source", changed)
    monkeypatch.setattr(echo, "_saved", reader)
    with pytest.raises(Invalid, match="ft109c_drift"):
        lab.run(root, lab.FT63, bundle.left, bundle.right)
    assert seen == ["source", *(["read"] * 6), "source"]
    assert len(list(root.iterdir())) == 3


def test_second_load_rechecks_content_even_when_all_ids_match(
    root, bundle, monkeypatch
):
    # Exercise both real _load calls, including their ordered FT63 inventory hash.
    data = bundle.data
    changed = dict(data[3])
    key = next(k for k, item in changed.items() if item)
    changed[key] = dict(
        changed[key], score=0.5 if changed[key]["score"] != 0.5 else 0.75
    )
    assert list(changed) == list(data[3])
    assert echo.selected(data[0], changed, False) == bundle.schedule[1]
    reads = iter([data, (*data[:3], changed)])
    monkeypatch.setattr(echo.inputs, "load", lambda _: next(reads))
    with pytest.raises(Invalid, match="ft63_inventory"):
        lab.run(root, lab.FT63, bundle.left, bundle.right)
    assert next(reads, None) is None and len(list(root.iterdir())) == 3


def test_verify_only_accepts_one_private_summary(root, bundle):
    out = root / f"ft109-score-{LEFT}-{RIGHT}"
    path = out / lab.SUMMARY
    body = b"{}\n"
    args = (root, lab.FT63, bundle.left, bundle.right, sha(body))
    with pytest.raises(Invalid, match="ac7_private"):
        lab.run(*args)
    assert not out.exists()
    out.mkdir(mode=0o700)
    with pytest.raises(Invalid, match="ft109c_files"):
        lab.run(*args)
    assert not path.exists()
    path.write_bytes(body)
    path.chmod(0o644)
    with pytest.raises(Invalid, match="ac7_private"):
        lab.run(*args)
    path.chmod(0o600)
    extra = out / "extra"
    extra.touch(mode=0o600)
    with pytest.raises(Invalid, match="ft109c_files"):
        lab.run(*args)
    extra.unlink()
    alias = root / "alias"
    alias.hardlink_to(path)
    with pytest.raises(Invalid, match="ac7_private"):
        lab.run(*args)
    path.unlink()
    path.symlink_to(alias)
    with pytest.raises(Invalid, match="ac7_outside"):
        lab.run(*args)
    assert path.is_symlink() and alias.read_bytes() == body


@pytest.mark.parametrize(
    "same_bytes,reason", [(False, "ac7_seal"), (True, "ft109c_output")]
)
def test_verify_checks_between_reads(root, bundle, monkeypatch, same_bytes, reason):
    args = (root, lab.FT63, bundle.left, bundle.right)
    seal = lab.run(*args)
    out = root / f"ft109-score-{LEFT}-{RIGHT}"
    path = out / lab.SUMMARY
    old = path.read_bytes()
    replacement = old if same_bytes else b"{}\n"
    read = lab._summary
    calls = 0

    def drift(*args):
        nonlocal calls
        calls += 1
        if calls == 2:
            tmp = root / "replacement"
            tmp.write_bytes(replacement)
            tmp.chmod(0o600)
            tmp.replace(path)
        return read(*args)

    monkeypatch.setattr(lab, "_summary", drift)
    with pytest.raises(Invalid, match=reason):
        lab.run(*args, verify=seal)
    assert calls == 2 and path.read_bytes() == replacement


@pytest.mark.parametrize(
    "error,status,message",
    [
        (Invalid(inputs.PRIVATE), 1, ""),
        (KeyboardInterrupt(inputs.PRIVATE), 130, ""),
        (RuntimeError(inputs.PRIVATE), 2, "ft109c_error\n"),
    ],
)
def test_cli_never_echoes_nested_error(
    root, bundle, monkeypatch, capsys, error, status, message
):
    def fail(**kwargs):
        raise error

    monkeypatch.setattr(lab, "run", fail)
    assert lab.main(_cli(root, bundle)) == status
    assert capsys.readouterr() == ("", message)
