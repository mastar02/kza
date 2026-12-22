"""WK356. Fixed BA15 deliveries shared between the frozen CPU readers.

Use the original WN13 checkout to reconstruct the inputs. Import the WT102
checkout first on PYTHONPATH for CT2. This driver belongs to a third tree.
The only material crossing those invocations is the signed synthetic PCM and
fixed receipts. No individual words are sent to stdout or used for routing.
"""

import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as stage

ROWS = "d18f13a701bf0d98c3303a5c4f82c29a7bc335ec10ed45ef3e0220d666e87889"
KEYS = "49483f60ebf475808ec020bbb95096247df22f43b993c7a1f96ffdb9057dc9b5"
PLAN = "e9baa501e572edc77075360466d59597a6dcb1e1b88a5afaf6af829ef5d0c1c3"
MANIFEST = "04674dbe628ad72a15fe27eaa39531c12c3d8c044247c250f218f4213718899d"
PRODUCER = "b229e85de7e5c1b53dbc813690473e583c885509"
READER = "d11eea34dd5334bccfee16bcf56c516b2b338f49"
PROTOCOL = "ea3095163a3f16059ce00b0b2f1e137a90f19e51"
STEPS = (
    ("forward", "wla1"),
    ("forward", "base"),
    ("forward", "wla2"),
    ("reverse", "wla2"),
    ("reverse", "base"),
    ("reverse", "wla1"),
)
HERE = Path(__file__).parent
DOCUMENT = "summary.json"
FOLDER = "wk356-signal"
PAGES = "wk356-read-"
STATUS = dict(
    synthetic_only=True,
    production_authorized_by_report=False,
    independent_validation=False,
    physical_actions_measured=False,
    household_audio=False,
)
_COUNT = 521


def _git(*args):
    return subprocess.check_output(
        ["git", "-C", str(HERE.parents[1]), *args], text=True, stderr=subprocess.DEVNULL
    ).strip()


def _source():
    require(
        HERE == HERE.resolve(strict=True)
        and HERE.parts[-2:] == ("tests-v2", "voice_lab")
        and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and exp.digest(HERE / "SWITCH_CONTRAST.md") == PLAN
        and _git("rev-parse", "--show-toplevel") == str(HERE.parents[1])
        and not _git("status", "--porcelain", "--untracked-files=all"),
        "wk356_source",
    )
    head = _git("rev-parse", "HEAD")
    require(
        re.fullmatch(r"[0-9a-f]{40}", head)
        and _git("merge-base", PROTOCOL, head) == PROTOCOL,
        "wk356_base",
    )
    return dict(
        driver=head,
        plan=PLAN,
        code=exp.digest(HERE / "switch_contrast_audio.py"),
        pcm=MANIFEST,
    )


def _sizes(manifest):
    rows = manifest["rows"]
    require(
        type(rows) is list
        and len(rows) == _COUNT
        and sha(encode(rows)) == ROWS
        and manifest["rows_sha256"] == ROWS
        and manifest["keys_sha256"] == KEYS
        and all(
            type(r) is list
            and len(r) == 2
            and type(r[0]) is str
            and re.fullmatch("[0-9a-f]{64}", r[0])
            and type(r[1]) is int
            and 0 < r[1] <= 112000
            and r[1] % 1280 == 0
            for r in rows
        ),
        "wk356_rows",
    )
    values = dict(rows)
    require(
        len(values) == _COUNT
        and sha(encode(list(values))) == KEYS
        and sum(values.values()) == 22158 * 1280,
        "wk356_sequence",
    )
    return values


def _check(pcm, sizes):
    require(type(pcm) is dict and list(pcm) == list(sizes), "wk356_pcm")
    for key, n in sizes.items():
        x = pcm[key]
        # The full digest and signed length bind even the sign bit of zeros.
        require(
            type(x) is np.ndarray
            and x.dtype == np.dtype("<f4")
            and x.dtype.metadata is None
            and x.flags.c_contiguous
            and not x.flags.writeable
            and x.shape == (n,)
            and sha(x) == key
            and np.isfinite(x).all()
            and x.min() >= -1
            and x.max() < 1,
            "wk356_values",
        )


def load(root):
    stage.private(root, folder=True)
    folder = root / FOLDER
    stamp = stage.private(folder, folder=True)
    raw = stage.locked(root / "wn13-inputs.json", MANIFEST)
    require(stage.locked(folder / DOCUMENT, MANIFEST) == raw, "wk356_catalog")
    doc = stage.record(raw, "wk356_doc")
    sizes = _sizes(doc["manifest"])
    require(
        {x.name for x in folder.iterdir()}
        == {DOCUMENT, *(key + ".f32" for key in sizes)},
        "wk356_files",
    )
    pcm = {
        k: np.frombuffer(stage.locked(folder / (k + ".f32"), k), dtype="<f4")
        for k in sizes
    }
    _check(pcm, sizes)
    require(
        os.path.samestat(stamp, stage.private(folder, folder=True)), "wk356_changed"
    )
    return pcm


def prepare(root, verify=False):
    import literal_delivery_inputs as original

    stage.private(root, folder=True)
    source = _source()
    out = root / FOLDER
    require(
        type(verify) is bool and (verify or not os.path.lexists(out)), "wk356_existing"
    )
    require(
        exp.source()["git"] == PRODUCER
        and original.INDEX == "wn13-inputs.json"
        and sha(encode(original.source()))
        == "4cf63d069e61f48aba5074998ae605b742874f2a78c0cc62a93c4c1ed3e5281f",
        "wk356_original",
    )
    raw = stage.locked(root / original.INDEX, MANIFEST)
    keys, waves = original.verified(root, MANIFEST)
    pcm = dict(zip(keys, waves, strict=True))
    _check(pcm, _sizes(stage.record(raw, "wk356_doc")["manifest"]))
    require(_source() == source and exp.source()["git"] == PRODUCER, "wk356_origin")
    if not verify:
        files = {k + ".f32": x.tobytes() for k, x in pcm.items()}
        stage.store_new(root, out, {DOCUMENT: raw, **files})
    restored = load(root)
    require(
        list(restored) == keys
        and all(restored[k].tobytes() == x.tobytes() for k, x in pcm.items()),
        "wk356_decoded",
    )
    return MANIFEST


def _open(out, pin):
    require(type(pin) is str and re.fullmatch("[a-f0-9]{64}", pin), "wk356_seal")
    stage.private(out, folder=True)
    require([p.name for p in out.iterdir()] == [DOCUMENT], "wk356_extras")
    return stage.locked(out / DOCUMENT, pin)


def _finish(root, out, raw, prior):
    require(type(raw) is bytes and 0 < len(raw) <= stage.LIMIT, "wk356_size")
    pin = sha(raw)
    if prior is None:
        stage.store_new(root, out, {DOCUMENT: raw})
    else:
        require(raw == prior, "wk356_repeat")
    require(_open(out, pin) == raw, "wk356_final")
    return pin


def _receipt(source, spec, pcm, order, arm, payload):
    import read_capacity as cap

    header = dict(
        schema="nexa-wk356-ct2-v1",
        **STATUS,
        source=source,
        reader=spec,
        model_sha256=spec["binaries"][arm],
        threads=4,
        compute="int8_float32",
        order=order,
        arm=arm,
    )
    return cap._receipt(header, pcm, payload)


def ct2(root, binary, order, arm, verify=None):
    import lost_replay as engine
    import read_capacity as cap

    stage.private(root, folder=True)
    require(type(order) is type(arm) is str and (order, arm) in STEPS, "wk356_ct2")
    out = root / (PAGES + order + "-" + arm)
    if verify is None:
        require(not os.path.lexists(out), "wk356_existing")
        prior = None
    else:
        prior = _open(out, verify)
    start = _source()
    before = engine._source(root, binary)
    spec = before[1]
    require(
        spec["reader"] == READER
        and engine.READER == READER
        and spec["engine"]["cpu_threads"] == 4
        and spec["engine"]["compute_type"] == "int8_float32",
        "wk356_reader",
    )
    pcm = load(root)
    sizes = {k: x.size for k, x in pcm.items()}
    payload = (
        cap._measure(root, pcm, arm, 4, order)
        if prior is None
        else stage.record(prior, "wk356_ct2_read")["payload"]
    )
    raw = _receipt(start, spec, pcm, order, arm, payload)
    _check(pcm, sizes)
    require(
        start == _source()
        and before == engine._source(root, binary)
        and list(load(root)) == list(pcm),
        "wk356_change",
    )
    return _finish(root, out, raw, prior)


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    sub = parser.add_subparsers(dest="mode", required=True)
    restore = sub.add_parser("prepare", allow_abbrev=False)
    restore.add_argument("--repeat", action="store_true")
    reader = sub.add_parser("ct2", allow_abbrev=False)
    reader.add_argument("binary", type=Path)
    reader.add_argument("order", choices=("forward", "reverse"))
    reader.add_argument("arm", choices=("base", "wla1", "wla2"))
    reader.add_argument("--verify", action="append")
    old = os.umask(0o077)
    try:
        a = parser.parse_args(argv)
        if a.mode == "prepare":
            print(prepare(a.root, a.repeat))
        else:
            require(a.verify is None or len(a.verify) == 1, "wk356_once")
            print(
                ct2(
                    a.root,
                    a.binary,
                    a.order,
                    a.arm,
                    None if a.verify is None else a.verify[0],
                )
            )
        return 0
    except (Exception, KeyboardInterrupt):
        print("WK356 acquisition failed", file=sys.stderr)
        return 2
    finally:
        os.umask(old)


if __name__ == "__main__":
    raise SystemExit(main())
