"""HF6-S synthetic test doubles. No model execution or external input."""

from collections import Counter
from itertools import permutations, product
from pathlib import Path

import numpy as np
import pytest

import peer_phase as study
import peer_phase_events as ev
import peer_voice as hf
import test_peer_phase_clock as clocks
import test_peer_phase_follow_up as follow
from experiment import Invalid
from hybrid_run import encode, sha
from phase_repeat_inputs import parse
from test_peer_voice import bank as bank

F = hf.FRAME


def test_opportunities_at_full_blocks_after_warmup_and_single_terminal():
    for frames in range(752):
        want = [n for n in range(1, frames + 1) if n > 50 and n % 25 == 0]
        for closed in (True, False):
            plan = ev.schedule(frames, closed)
            assert [n for n, phase in plan if phase == "hf5"] == want
            assert [n for n, phase in plan if phase == "early"] == [
                n for n in (25, 50) if n <= frames
            ]
            terminal = closed and frames >= 25 and frames % 25 != 0
            assert [n for n, phase in plan if phase == "closing"] == (
                [frames] if terminal else []
            )
            assert len({n for n, _ in plan}) == len(plan)
    assert ev.schedule(24) == ()
    assert ev.schedule(25) == ((25, "early"),)
    assert ev.schedule(75) == ((25, "early"), (50, "early"), (75, "hf5"))
    assert len(ev.schedule(275)) == 11
    # Two contiguous spans separated by an absence cannot combine.
    assert all(kind != "hf5" for _, kind in ev.schedule(74, False) + ev.schedule(1))
    for value in (-1, 1.25, True):
        with pytest.raises(Invalid):
            ev.schedule(value)


def test_closing_after_valid_high_only_and_worker_risk():
    def run(n, closed=True):
        return ev.classify(n, (n - 1) * F, F, lambda _: ev.Check(True), closed=closed)

    for n in (76, 80, 81, 99, 166, 274):
        t = run(n)
        assert t["hf5_no_contact"] == t["closing_gain"] == t["gained"] == 1
        assert t["dense_first_ready_frame_sum"] == n + 1
        assert t["gain_at_risk"] == (n in (76, 80))
        assert not run(n, False)["gained"]
    assert not run(275)["gained"]


def test_censored_is_not_negative_and_earlier_pos_does_not_become_hit_by_background():
    t = ev.classify(75, 0, 5 * F, lambda _: ev.Check(True))
    assert t["hf5_any_hit"] == t["hf5_positive_outside"] == t["hf5_no_contact"] == 1
    assert t["early_gain"] == 1 and not t["hf5_hit"]
    t = ev.classify(100, 0, 100 * F, lambda _: ev.Check(None))
    assert t["hf5_incomplete"] == 1 and t["hf5_unavailable"] == 2
    assert t["dense_incomplete"] == 1 and t["dense_unavailable"] == 4
    assert not t["hf5_negative"] and not t["dense_hit"]
    t = ev.classify(74, 0, 20 * F, lambda _: ev.Check(False))
    assert t["hf5_no_opportunity"] == t["dense_negative"] == 1
    assert not t["hf5_negative"]
    t = ev.classify(275, 0, 275 * F, lambda _: ev.Check(True))
    assert t["advance_frames"] == 50 and t["earlier"] == 1
    assert t["dense_opportunities"] == 11 and t["hf5_opportunities"] == 9


def test_frame_phases_and_exact_half_open_edges():
    for n in (1, 25, 75, 99, 275):
        for length in (1, F - 1, F, F + 1, 30 * F, 41 * F + 257):
            rows = list(ev.placements(n, length))
            assert [a for a, _ in rows] == [
                f * F for f in range(-43, n + 2) if f * F < n * F and f * F + length > 0
            ]
            assert all(d["phase"] == a // F % 25 for a, d in rows)
            tallies = {
                k: ev.classify(75, a, length, lambda _: ev.Check(True))
                for k, a in ev.boundaries(length).items()
            }
            assert all(t["hf5_hit"] == (k == "one_scored") for k, t in tallies.items())
            assert all(
                t["hf5_tail_only"] == (k == "only_tail") for k, t in tallies.items()
            )
    assert {p["phase"] for _, p in ev.placements(75, 1)} == set(range(25))


def test_lookup_keeps_unchanged_samples_marks_padding_and_wraps_control():
    class Seen:
        def observe(self, i, delta, pcm, padded=False):
            return i, delta, pcm, padded

    src = np.arange(hf.N * 2, dtype=np.float32)
    lookup = study._voice(Seen(), 2, src, 4567, 0.2)
    for delta in (-80000, -4567, -4566, 0, 24567, 45678, 82999, 100000):
        i, d, x, pad = lookup(delta)
        absolute = delta + 4567
        idx = np.arange(absolute - hf.N, absolute)
        good = (idx >= 0) & (idx < len(src))
        expected = np.zeros(hf.N, dtype="<i2")
        expected[good] = np.rint(src[idx[good]].astype(float) * 0.2).astype("<i2")
        assert i == 2 and d == delta and pad == (not good.all())
        np.testing.assert_array_equal(x, expected)
    signal = np.arange(hf.N, dtype="<i2")
    control = study._control(Seen(), 0, signal)
    for n in (25, 75, 76, 87, 99):
        np.testing.assert_array_equal(control(n * F)[2], np.roll(signal, -(n * F)))


class Cold:
    count = 0

    def run(self, targets, inputs):
        q = self.count % 62
        self.count += 1
        assert np.all(inputs["state"] == q)
        return np.array([[0.5 if q < 6 else 0.0]], np.float32), inputs["state"] + 1


def test_one_cold_run_per_pcm_even_when_sources_or_slots_differ():
    session = Cold()
    pool = study.Pool(session=session)
    pcm = np.zeros(hf.N, dtype="<i2")
    for index in (0, 1):
        assert pool.observe(index, 0, pcm).bit
    pcm[-1] += 1
    assert pool.observe(1, 0, pcm).bit
    assert session.count == 124
    assert pool.receipt(3)["reused"] == 1
    with pytest.raises(Invalid, match="hf6_unused"):
        study.Pool(prior=bytes(pool.scores)).receipt(3)
    for bad in (b"", bytes(study.STRIDE - 1), np.full(25, np.nan, "<f4").tobytes()):
        with pytest.raises(Invalid):
            study.Pool(prior=bad).observe(1, 0, pcm)


def _extend(root, monkeypatch):
    folder = root / "tune"
    path = folder / "manifest.jsonl"
    original = path.read_bytes()
    labels = [original]
    for line in original.splitlines():
        row = parse(line)
        key = row["id"]
        if "-001-" not in key:
            continue
        for item in ("000", "056"):
            name = key.replace("-001-", "-" + item + "-")
            (folder / (name + ".wav")).write_bytes(
                (folder / (key + ".wav")).read_bytes()
            )
            labels.append(encode(dict(row, id=name)))
    data = b"".join(labels)
    path.write_bytes(data)
    monkeypatch.setitem(hf.ep.SPLITS, "tune", 36)
    monkeypatch.setitem(hf.ep.BANKS, "tune", sha(data))
    monkeypatch.setattr(hf, "TUNE", sha(data))
    monkeypatch.setattr(
        study, "SERIES", hf._seal(pin for pin, _, _ in hf.windows(root))
    )


NATIVE = "crates/nexa-audiod/src/"
COVERAGE = "paired/incomplete/coverage.rs"
HF20_COVERAGE = "b474d3c37d69afa63bc0901a2509c0237978fe1ed65bcf05208a4630b32f485f"
FLOOR = "paired/incomplete/coverage/floor.rs"
PEER = "paired/incomplete/coverage/peer.rs"
WATCHDOG = "signal_watchdog.rs"
RING = "ring.rs"
HF135_LP = "539596fa+235a100b"
LP138 = "40a718e1"
HF144 = "3c7510a0"
LP150 = "5c234077"
HF160 = "28cc10e3"
HF168 = "d6b40578"
LP180 = "8831af4c"
LP203 = "3182fd95"
HF287 = "f9b8fcf2"
AM1 = "796074cc"
HF466 = "49891340"
AF517 = "b6a65768"
HF1057 = "6870efcf"
FOLLOW = "f9a64162"
# SHA-256 of each scoped Git inventory (63 to 98 entries), independent
# of the reader's allowlist. These certify provenance, not verifier timing.
GIT_INVENTORIES = {
    "c58e75da": "c3aaf42c8d3841ac36ee00632b66bf584a4d49a989a7ca0b105bbbb1f3cd93f4",
    "2817ca02": "e3e8c3303df47703a556bb766b6477a6c95ab76317049052a964ffdef225023d",
    "185c6e60": "4b1e7719a6bb9c1060df0be28ebf9d542f8d683fae3786d7ea17eb83c052621e",
    "48f28265": "9caf9ca9ff4cb5b2dadd054e51eac6d634679f53b0d3897ec92017f71cdadcef",
    "55ce9ca6": "4f71c0d8bcef4e5ada4556ed1cae9ccae6b42b740dea8b97a3b8a14a71fe14ad",
    "63c5fcc7": "290ebdf3d41d10677a807300051dcf64b1fe2f2544c32bd13be4ae534c99b412",
    "539596fa": "2ca12ef68a6ce083fe59118b5ba0208594197602e732d9a8b7536d35b1e7b01f",
    HF135_LP: "ea49f06d51bd59a2d109e6cb1ae439a0a86cf75c3661c567f1225e85e148f632",
    LP138: "d7b148431eb4173da1dcaa34b9fb143eb35dd572fe407ceda325e04ee84a900a",
    HF144: "1c5a2578201a2b692cea21e60c6731f5c36eb81d35cb348b45255aaf25471a53",
    LP150: "cf656b43cfb65f5b4782bae2e5de4e8b6f1b2d62e757b35f21466fbbdce2b4cd",
    HF160: "d774c48b29d1d520e3423e1defd51e3343ec075c453c52e632359532804d93ad",
    HF168: "7999b79bba43230297b5b60e90b3d11b8d7d9e074b05d3e606db41c6501e72a7",
    LP180: "5f3d4c3786c91c62a31d9d0b282b872e8f5a6bd34802962ddc912da782d0aaa5",
    LP203: "32eb7da364cb24b086959f9b1ca38b10333ebcb74895de15003dd406319e61e3",
    HF287: "ef5c322dadfc99a6e981f1e264ec96cb35f63d1a2081fd485125f7e0a857d8c4",
    AM1: "b696dbaeb15904140030e31cc0408f3d00ef823c2084999f6c19179732d8ee6b",
    AF517: "53d6b986dc10b6634cd6714b9e3e76f29bcb5db7cd841ed88f417f5a8a1e77c5",
    HF1057: "65ded8bb82d91703ff48181ff9dcf9bf1d6f0499c9bb57ff61375d800fa77152",
    FOLLOW: "bd229d411370e0abb9f5b5158a85bbb5d05e17d0d22a959c45f2ed8eb31e5f02",
    HF466: "fe335160d5ba9588ed071ef70aa829908c312574dfb5c9db8bebbc1d9d08ed4b",
}
HF84_ARBITER = "2d16295d2b0407c67b6d8f061abbad05d08fb71fa0972745cc730e2eea41def6"
VF107_RUNTIME = "846e46fc3ae6ebaa2c873e19cecde8b1cf00da200c0da4af734951a28399217d"
BEFORE_LP131 = {"runtime.rs": VF107_RUNTIME}
LP131_RUNTIME = "02af3f1237ffdc7d43b63ef97681efc829869e43299a4935ce9c4a20a33c1560"
HF144_RUNTIME = "382e3a9a354610827ea5d7c106facebea2cec127cb896deae18bd5f1c829e978"
LP150_RUNTIME = "883e87b330fa7dcd5a1eec24ac63dc280b5128801ea5b486ea3c7995f39136bb"
HF160_RUNTIME = "e4f3e5846c81e8d7aed38ef4be383ba1b23cc5994f1f0d9529f94b0b15fffc02"
HF168_RUNTIME = "27734ed873e0678eb1f6bed1d5734127da3c0423a2d926d1a6ae804fb56dfa8b"
HF168_ARBITER = "92d0ac02cceabc5868b6b346d4fc278ee1187315f1cb07d1a274c4716e5d2531"
BEFORE_HF160 = {"runtime.rs": LP150_RUNTIME}
# Git 28cc10e3 and effd9f23 agree on all five previously bound inputs.
BEFORE_HF168 = {
    "runtime.rs": HF160_RUNTIME,
    "arbiter.rs": HF84_ARBITER,
    "runtime/primary_continuity.rs": "cd0d28ba809f51d3aac6d54437bd1cc6ed24db4dc518fccb91d074e6391d4557",
    "runtime/quiet_context.rs": "f6057d56173e3aad702852a132a88b67fc0a34214893b7bf1dd561465a143edb",
    "runtime/quiet_context/tests.rs": "927d39f4ca2d5fb7a42f169cabad0e6a1b8f700d880b0c84995d8c1305b7c15d",
}
LATE = "runtime/quiet_context/tests/late_window.rs"
CONTINUITY = "runtime/primary_continuity"
CLOSING = "arbiter/tests/closing_frame"
TRIGGER = "arbiter/tests/trigger_phase"
ORIGIN = TRIGGER + "/origin"
JOINT_DIRS = (
    CONTINUITY,
    CONTINUITY + "/tests",
    CLOSING,
    TRIGGER,
    ORIGIN,
    ORIGIN + "/veto",
    ORIGIN + "/veto/supersede",
)
JOINT = (
    LATE,
    CONTINUITY + "/tests/fallback.rs",
    "arbiter/tests/replaced_voice.rs",
    CLOSING + ".rs",
    *(f"{CLOSING}/ar{revision}.rs" for revision in (17, 18, 19, 20, 24, 25, 163)),
    CLOSING + "/grid.rs",
    TRIGGER + ".rs",
    TRIGGER + "/common.rs",
    TRIGGER + "/drain.rs",
    ORIGIN + ".rs",
    ORIGIN + "/veto.rs",
    ORIGIN + "/veto/supersede.rs",
    ORIGIN + "/veto/supersede/retired.rs",
)
NEW_ROOTS = (LATE, CONTINUITY, CLOSING + "/ar163.rs", ORIGIN + ".rs", ORIGIN)
PRE_GUARD = "99f0ab1cd6f42b5abc820a27372d140839bebdbb7a73d7dfdd1364510389d4b8"
PRE_TICKET_TESTS = "35cb11b37a0331e94bc20bb7880d7b53662903ed8cbcd76174a64050ad57ca58"
QUIET_MODULES = (
    "runtime/quiet_context.rs",
    "runtime/quiet_context/tests.rs",
    "runtime/quiet_context/tests/tickets.rs",
)
RISE = "runtime/quiet_context/tests/rise.rs"
# Restore all three inputs together. Only runtime.rs differs between HF144 and LP138.
BEFORE_LP150 = {
    "runtime.rs": HF144_RUNTIME,
    "runtime/quiet_context.rs": "d5549d338d222d7b55e31c48aee25dcdf42e0a2462ffd2b390ed7c6794d950eb",
    RISE: "9520a38dc48c4e8a6ad9ef706f7b01dc85749378222bb294fd5c4765edf681e9",
}
BEFORE_HF144 = {**BEFORE_LP150, "runtime.rs": LP131_RUNTIME}
# 983da939 has the same runtime and tickets as LP138, with no rise child.
BEFORE_LP138 = {
    "runtime.rs": LP131_RUNTIME,
    "runtime/quiet_context.rs": "3139978aa0b91b60c1ee54c545b85681c92a2af47a6e7dfd084d9c4cbdcf6f15",
    "runtime/quiet_context/tests.rs": "beea501291753ce6218c3d10feebd2206d5f4f7b6c22e079705f345ae6571b3d",
}
QUIET_DIRS = ("runtime/quiet_context", "runtime/quiet_context/tests")
HANDOFF = "runtime/primary_handoff_tests.rs"
HANDOFF_DIR = "runtime/primary_handoff_tests"
HF128 = "runtime/primary_handoff_tests/hf128.rs"
# The 87 HF6 inputs first match LP180 at 28ea737f. The later room_pipeline
# fixtures are outside the scope of this source inventory.
GUARD = "prefix_guard.rs"
BEFORE_LP180 = {
    "runtime.rs": HF168_RUNTIME,
    GUARD: "112640540ad8128fd2d042825e31e54ef4fa1dcd4120dd2414e5d919d601a1d4",
    HF128: "972f8b6832df8b536840a237c5474a1ff19b0f857f4bdef959437b18fcd81640",
}
LP180_FILES = {
    "runtime.rs": "44a386249ce3fc29932d476a67948acb855ea2b68d6bd43873f2a0aac39bead0",
    GUARD: "914c901197dbcca6dc3c4e077a05d224f69e6f32c6bf3ffa4569117ed3fc77d6",
    HF128: "aca3b3824f2e0257929503d3e833bbf25327d74a0aabffe7682a85c0104d5ad3",
}
# 8831af4c and 25fca73a have the same runtime, guard and handoff as
# 3182fd95. Restore both parents and omit the two children for LP180.
BEFORE_LP203 = {
    "runtime/quiet_context.rs": "772e8b165ecbeabfe37cff8f8c1c4bbd3d94b28cf255dfc55ba546b15e276f73",
    "runtime/quiet_context/tests.rs": "26952635852aa4bb7843e297587f77647f96aef5717e5e6cb06044cf3412b34b",
}
EDGE = ("runtime/quiet_context/edge.rs", "runtime/quiet_context/tests/edge.rs")
SOFT_TEST = "runtime/quiet_context/tests/soft.rs"
REPETITION = "signal_watchdog/repetition.rs"
# Independent Git pins from 65927d22, identical in HF6 scope to 3182fd95.
BEFORE_HF287 = {
    "runtime/quiet_context.rs": "c885eb773ba2b48c02606cdff6fd9ce039ded3cd084f90a5cfb01e0164d5a242",
    "runtime/quiet_context/tests.rs": "33bfc9fa56fc3cacc681b6f754762929d8657fc930970cfa5539ff8a0d694201",
    EDGE[0]: "da00f953f567d20ed143716d8a97752eb33870d372c60f064e953a3a7daa5f74",
    REPETITION: "61fdba7cbd03a9c2a1d1bf715b0f0b2182a229574b37a5c75dd95f0cbb37db1e",
}
BEFORE_HF135 = {
    **BEFORE_LP131,
    HANDOFF: "def1d5170252a290d40c9e6b198319f217e921f2868a712f5d8b7ff2da9a9dd1",
}
# Git 55ce9ca6 through 349cb422 share all 63 inputs before VF107.
BEFORE_VF107 = {
    "runtime.rs": "994c665295fe3c69825a4237741ede872fc488651cfac12c610280f414bc3321",
}
# Git 48f28265 before a withdrawn microphone could retain its earlier voice.
BEFORE_HF84 = {
    **BEFORE_VF107,
    "arbiter.rs": "74ac53aedc5a001c68943dbeea9d057de257322fa0a2a0672fd3201de8254677",
}
# The legal one-file transitions. Every other substitution must fail.
NEIGHBOURS = {
    ("48f28265", "arbiter.rs"): (HF84_ARBITER, "55ce9ca6"),
    ("55ce9ca6", "arbiter.rs"): (BEFORE_HF84["arbiter.rs"], "48f28265"),
    ("55ce9ca6", "runtime.rs"): (VF107_RUNTIME, "63c5fcc7"),
    ("63c5fcc7", "runtime.rs"): (BEFORE_VF107["runtime.rs"], "55ce9ca6"),
    (LP138, "runtime.rs"): (HF144_RUNTIME, HF144),
    (HF144, "runtime.rs"): (LP131_RUNTIME, LP138),
    (LP150, "runtime.rs"): (HF160_RUNTIME, HF160),
    (HF160, "runtime.rs"): (LP150_RUNTIME, LP150),
}
# Git 185c6e60 after paired LP3 fixes, before HF81 binds voice to the prefix.
BEFORE_HF81 = {
    "runtime.rs": "88a9baafb3c0cd10f5cf1ff4e6483bf2e3fe436f90d26903bdc6e4d96abb4627",
    "arbiter.rs": "1b24a643d5f71130c2413dbf1cb329b2306c16893f708f3041a5515b939d7622",
}
# Git 27786c1b through 59af7a2c, before both halves of HF76 landed.
BEFORE_HF76 = {
    "arbiter.rs": BEFORE_HF81["arbiter.rs"],
    "runtime.rs": "0d483882dc8d60bf301e229420dac59169a52ae56bb8a29f94bff93c2879707e",
    "runtime/onset_debt.rs": "c9c3efe4a2857d98291692ff88393b1167fd94cc3dff5dd964696787f99ae7b8",
}
# Git 1553dd2a through 13bec681. The historical fixtures must no longer
# inherit these files from the working tree.
BEFORE_HF65 = {
    **BEFORE_HF76,
    WATCHDOG: "73288793f7481263ce6b7c89272a327d9e910531b75e95bc4d2389cd1767d84c",
    RING: "c44b23cb5e3cb35f270cf4d661905e4e3c8696cdb6be55d551705fcd3c1d9d0b",
}
# Git 2817ca02 and d0350dba. These are independent of peer_phase's constants.
HF65 = {
    **BEFORE_HF76,
    WATCHDOG: "aabeb245eb93c09060118186cef85e554928894e36f525e1094fd0d5ee0698b0",
    RING: "915f9587e26cb884897ede8f4b7820a6a87297a689e09cc020a684af048eb5f9",
}
CHANNEL = "channel_comparison.rs"
CORE = (COVERAGE, FLOOR, PEER, WATCHDOG, "hw/onnx/peer.rs")
HF5_DOCUMENTS = ("tests-v2/voice_lab/peer_voice.py", "tests-v2/voice_lab/PEER_VOICE.md")


def _historical():
    """Hashes from git show at each revision, independent of the allowlist.

    These overlays are relative to the pre-cap producer at a0f2d274.
    _references restores its earlier inputs before mutating any digest.
    """
    first = {
        COVERAGE: "941978f2c3eae251f6252af685411da61b643af24111aeba392ee7ba59ceca96",
        FLOOR: "1c3a4a5e77ed29790d93792f0db6ecbbf274c1811c9945dfddf86cebb382f728",
        PEER: "82d34f04ac358335fe1ceade0ecf59bc6d68549ccc869e1cbac0993d1ca3020b",
        WATCHDOG: "3ba32f99bc888f4ccb08a9c31432700b0a6e424894f1b83775330d0fb60c3c5f",
    }
    yield "d4f916d7", first, ()
    early = {
        **first,
        COVERAGE: "b44b4b436ee9506148f9f1db03308bf7ece6ef54b095e12dde5d39517b78c003",
        FLOOR: "758eee4265996e40ef174343d24951aecb6fda2f98edfa343417f6c3f75d431e",
        PEER: "f8df96dac502b0ace04ad3c24e425890d6194286f7814a66bb781471bc9191e8",
    }
    yield "c1f181c2", early, ()
    yield (
        "e6d39ecb",
        {
            **early,
            COVERAGE: "5e5d190a22213644f991efb79d8a17c7efebe90d08670d49b1d67654f643a926",
        },
        (),
    )
    soft = {
        **early,
        COVERAGE: "de68cfbfa6580322739239452ddc405063ac0977718d8c20fc158fab90dc4b29",
        FLOOR: "a7acba444a7ce6dcd2eadf4cbdb70957a8598e9c980fe28460d17c5286583714",
        CHANNEL: "dc28b4fed137df2fe945439d5e195f84ec0a980cf653ab252ee5e55cb1b4278e",
    }
    yield "21c7601c", soft, (CHANNEL,)
    yield (
        "c6656dab",
        {
            **soft,
            FLOOR: "633627e9e33cf7ea70206bc2e5d566d26b07980ca043b5365a4563c76d2508e1",
        },
        (CHANNEL,),
    )
    raw = (
        CHANNEL,
        "channel_comparison/s16.rs",
        "paired/incomplete/coverage/floor/raw.rs",
    )
    yield (
        "812fd75d",
        {
            **soft,
            FLOOR: "34c04d793202960c6e22f68ba1fe6aa54f37105715861d4a810aa3c7bce858c3",
            CHANNEL: "54cc870042da6f530adbb87a7c57999968939d3dbeb544f34b06a58c14b3bf05",
        },
        raw,
    )
    mixed = (*raw, "paired/incomplete/coverage/floor/mixed.rs")
    yield (
        "7a7a93a8",
        {
            **soft,
            FLOOR: "5fc67656b42c5c4c22f31ca08aa44a917a0496747107b46392eecf61b8531684",
            CHANNEL: "f866b14c2410eae46338bdb68095a19b010fb9f500aec6096cc0e1a2f748211e",
        },
        mixed,
    )
    activity = "paired/incomplete/coverage/floor/activity.rs"
    live = (*mixed, activity, "runtime.rs")
    continuous = {
        COVERAGE: "bed4bd458f2b0ecc5b63f5bef6a4ca4737aa82b8197496aa75dbcde50ee5f34e",
        FLOOR: "4d12c8bf6dc06ace60c89cef244d5ed32c1486efe434f439fa04f0ef339058bc",
        PEER: "9fee24528ac52cf8383ffb5ed7c71123f26c37da82a69eeea51415904a638620",
        WATCHDOG: "3e12674f560daa3db5b568b42aff19f63b9672e431c4d2cc838c50624646b26d",
        CHANNEL: "19b189a9049f2c0c8d8019cef3f92c466908032c8ff0d65298422d9bce952eec",
        activity: "9765128ff55f946350eb96cd8dfda6d19e78cb76561e9438c9d2b189f355443d",
        "runtime.rs": "3f2ffd18e7f1d0e157e9ddb72e13a0576458b01f639dd2a99f62d077d9b48883",
    }
    yield "1ba8b501", continuous, live
    queued = (*live, RING)
    yield (
        "1553dd2a",
        {
            **continuous,
            **BEFORE_HF65,
            "runtime.rs": "74fb8cfed3e6b9818cd55b090fe1ca52c95de30905d2a6dd454add0e1f91dd49",
        },
        queued,
    )
    reset = (
        *queued,
        "paired.rs",
        "paired/incomplete.rs",
        "runtime/reset.rs",
        "channel_comparison/reset.rs",
        "channel_comparison/other.rs",
        "channel_comparison/other/live.rs",
        "channel_comparison/other/credential.rs",
        "dsp.rs",
        "prefix_guard.rs",
        "prefix_guard/causes.rs",
    )
    without_margin = {
        "runtime.rs": "73746599bb0d31d1f302989c2d4d62cbd588ae6d0c5ac8e9d87752a03563695c",
        "dsp.rs": "ea6e2a945f55c9b186a47b581be7fc2b2e96cb436374d00a26e0934a9526cc90",
        "prefix_guard.rs": "f9516938a2f87a3b72aa1f434958939fb509f2131e0454b20993b34b1b89b663",
        "prefix_guard/causes.rs": "8d17d34138cffd12ee806795255a5d40e2ac5d8a9020b479b6d05ba1006c2512",
    }
    yield "8a5ccc40", {**without_margin, COVERAGE: HF20_COVERAGE}, reset
    yield "166c7fc6", without_margin, reset
    yield "a0f2d274", {}, (*reset, "runtime/late_prefix.rs")


# The margins build (a0f2d274, still present at a63483a7) is no longer
# identical to the working tree. Pin its old inputs independently. Some of
# these paths were only added to the HF6 inventory for the capped build.
WIRE = (
    "crates/nexa-proto/proto/nexa/v1/review_ingress.proto",
    "crates/nexa-proto/src/pair/incomplete.rs",
    "crates/nexa-proto/src/review_wire.rs",
)
CAP_ONLY = (
    "runtime/incomplete.rs",
    "paired/incomplete/levels.rs",
    "paired/transport.rs",
    *WIRE,
)
PRE_CAP = {
    **BEFORE_HF65,
    COVERAGE: "a171a0479601a9cd5318b7423da5f0bafe21066e95d2a2b7fc666e218b0e4ddc",
    CHANNEL: "2b9534ddfabc3f42f5e1591fbf8d621a0b5d73d88e2548d57192f90ef5cd70d2",
    "channel_comparison/other.rs": "6b16a249e7605009a91fe929ec8b15c93b65c6cb516c2f4c953053ca4649d176",
    "channel_comparison/s16.rs": "3b8e3251b541db51b5711a8fe834c30f4c4da435c58e469054ad35dbe682ae3a",
    "paired.rs": "186ec6cde60d1840d556d7599e7c2f5d91209aa32f019d61c57e1517afc15133",
    "paired/incomplete.rs": "f7169b8d09b563c348319a4a08c738ed61a5b506f58fe8bf1a416cfa2af3c924",
    "runtime.rs": "d292a6e7151a282f4f4f141902dd55fc991d7b07b8cfedde75bbbf3a0a396de8",
    "runtime/incomplete.rs": "15ace1d4e82873c43c71d5e25e31616da4aee1c050c5ce6a3d8518f19d5d4bbd",
    "paired/transport.rs": "1a23ed37909e01fd35b58c79b5fd1882686fd6910961b1a81af527899732e352",
    WIRE[0]: "1da875f67e17c6f067633a7d791744e26812eaf03e85cbf4d37d4865a4bdb0af",
    WIRE[1]: "1f913d94a5c534ff5f4216cc6fa939340364cc3a2f6c5a2d8d03214d5076ff79",
    WIRE[2]: "69bad4c34762b2076ada285b6d6d79861c4500abf1eee158a295b506ac9bbd54",
}
CAP_COVERAGE = "35caa7327afba234794c63a5e515212b62609602a176a0ce95d6930d4755c357"


# 090db91b, 27786c1b and 84343251 have identical protocol sources. These
# independent Git pins let the historical views run against the current tree.
ML_INPUTS = ("crates/nexa-proto/proto/nexa/v1/ml.proto", "crates/nexa-proto/build.rs")
LEGACY_PROTO = {
    WIRE[2]: "966f9df1e29847a4fa057ea697e41ef870a628b6b79f2fa463b4cddcb09e827d",
    "crates/nexa-proto/src/lib.rs": "6c3ebe0facdcf73b37c403e7dae9e8ff0f83ac5dbcbebb6dde239fa5eb1ef485",
    ML_INPUTS[0]: "f2badb1eddc069ddbdf43b01fe43210072c851a411a4d67a593dbfcddef8ee24",
    ML_INPUTS[1]: "68a9b41e9b9c53ec219ef21c9842a2a242b5207ac70727b8f4f4ac20e4522c0e",
}

# Intermediate Git revisions. e4448884 still had the draft recipe and
# 1ca9b047 already redacted Debug but lacked the Spanish validator.
DRAFT_RECIPE = {
    ML_INPUTS[0]: "9f296ad88de9d87d17a5f73ea26819ce21386d19e56096ab014d08c871533a3b",
}
REDACTION_ONLY = {
    WIRE[2]: "4cbf2a29efde7db74fc71457705e29e0a8c7259715acd24a83195bdaa7f78638",
    "crates/nexa-proto/src/lib.rs": "56c3ddf673f87e55b0d5ed928fcc609dccb66fa433f40e7d1f28919c141d7c5d",
}

# Independently read from Git. Only these five existing audiod files differ
# between 090db91b and 27786c1b. Six modules were introduced in between.
HF31 = BEFORE_HF65 | LEGACY_PROTO
HF25 = {
    **HF31,
    "runtime.rs": "08a68c9eaa54e52ce69911aa6272c831bea06d87f5d8e451fbfdd3a8a88c22b3",
    "echo.rs": "94c937dc040851f1968545150be70723500b701f52368a1d4a6895aabfa4a249",
    "endpoint.rs": "195bc95c5115c0d6a3e649c7e738eaac8c448852e555ca63555a5708ae56588b",
    "grpc.rs": "e7f702ebcfd3a933e06af2606b4aaf86c77388140b17aa965af2dd0b6d2c21a2",
    "runtime/onset_debt.rs": "2a45366efc6faad1186cc28e9f6b0cbfd6e547597e4ccd27c3009169339ec797",
}
TURN_CONTRACTS = (
    "echo.rs",
    "endpoint.rs",
    "grpc.rs",
    "runtime/onset_debt.rs",
    "runtime/prefix_time.rs",
    "ambient_guard.rs",
    "arbiter.rs",
    "arbiter/delivery.rs",
    "barge_in.rs",
    "capture_seal.rs",
    "command_tail.rs",
    "grpc/microphone_frames.rs",
    "hw/onnx/mod.rs",
    "hw/onnx/wake.rs",
    "hw/onnx/wake/private.rs",
    "output_watchdog.rs",
    "paired/incomplete/coverage/starts.rs",
    "ring/arrival.rs",
    REPETITION,
    "traits.rs",
)
TURN_WIRE = (
    "crates/nexa-proto/proto/nexa/v1/audio.proto",
    "crates/nexa-proto/proto/nexa/v1/common.proto",
    "crates/nexa-proto/src/lib.rs",
    "crates/nexa-proto/src/pair.rs",
)
NEW_MODULES = (
    "runtime/primary_continuity.rs",
    "runtime/primary_handoff_tests.rs",
    "endpoint/soft_onnx.rs",
    "endpoint/soft_onnx/candidate.rs",
    "endpoint/soft_onnx/sealed.rs",
    "endpoint/soft_onnx/tests.rs",
)

# f9b8fcf2 and b372dfde share the same 90 HF6 inputs.
AMBIENT_DIR = "paired/incomplete/coverage/ambient"
AMBIENT = (AMBIENT_DIR + ".rs", AMBIENT_DIR + "/tests.rs")
BEFORE_AM1 = {
    COVERAGE: CAP_COVERAGE,
    "runtime.rs": LP180_FILES["runtime.rs"],
    "grpc.rs": "9ec104ad660c8b07b59259286f871c9c63e45d282528cb5e158ae01788dde279",
    TURN_WIRE[0]: "bdabd185cf32be118a5002fc4ddd11669e85dbebb5feaa1deddfd99372ec13f4",
}
AM1_RUNTIME = "c6c5f2a2157f89bf9ce91cd20a1480f6433d3c7214b17aadf5f6a658bd086a38"
AM1_COVERAGE = "766f106eddc6576c98a36a66002fa7fdfb49fc9847be2646d43328651cd5356e"
HF466_RUNTIME = "4f5d97a4d925724cad6953eb633a404c11da6d47aa4653f5daf54fef7eea83fb"
HF466_ARBITER = "7e9a44baae7a5f2a8eb6f85fb69246812e5b282f39e88b20b12ec6723ad9c0f2"
BEFORE_HF466 = {"runtime.rs": AM1_RUNTIME, "arbiter.rs": HF168_ARBITER}
SOFT_PAIRS_DIR = "paired/incomplete/coverage/tests/soft_pairs"
SOFT_PARENT = SOFT_PAIRS_DIR + ".rs"
LAB_ADDED = (
    "runtime/lab_clock.rs",
    "arbiter/tests/ar426.rs",
    SOFT_PAIRS_DIR + "/attack.rs",
)
LAB_ONLY = (
    *LAB_ADDED,
    SOFT_PARENT,
    SOFT_PAIRS_DIR + "/mixed.rs",
    SOFT_PAIRS_DIR + "/timing.rs",
)
AF517_RUNTIME = "a92f31472704658a3e24c02d4180615088c7289c482ff8f008cd3b562b87c1ee"
# Independent Git inventories at 4b13bf9a and b6a65768. The set of paths
# stays fixed. An absent, swapped or independently changed file must fail.
BEFORE_AF517 = {
    "runtime.rs": HF466_RUNTIME,
    "command_tail.rs": "48bfbffea0bd319e13a7ddcea2d314750bd30eff5b178aba60e626e3f9b0b720",
    "grpc.rs": "cab7e58c16bea935a396bb595d765aeb94059041bc85ca0dc3effc5c83738dd2",
    TURN_WIRE[0]: "33f4cdb2649f6c4a71534a00ff16155c60159c5d1016a088a8cc712be31a2325",
}
HF1057_RUNTIME = clocks.AFTER["runtime.rs"]
FOLLOW_RUNTIME = follow.AFTER["runtime.rs"]
LAB_RUNTIMES = (HF466_RUNTIME, AF517_RUNTIME, HF1057_RUNTIME, FOLLOW_RUNTIME)
RETIREMENT = (LP180_FILES["runtime.rs"], AM1_RUNTIME, *LAB_RUNTIMES)


# Earlier integrations of the echo handoff (c8a6eb56), primary clock
# (f5e6fcf8, 9a611a49), and HF31 with HF30 still active (30a84a7d).
INTERMEDIATE = {
    "echo.rs": ("78bebcda6cf395d098fe1de828863c472078c4297b6adf3a2c3d7202d9be81ca",),
    "grpc.rs": ("748520187fb09a209358227e33914b59733fa0a63e4b189c1aea6d9b939f3e99",),
    "runtime/primary_continuity.rs": (
        "6c35f09bc2ebb5f62159c1a6ca25e3cbf2453a621306bb8651400c4698713085",
    ),
    "runtime.rs": (
        "5a010bdcf18d23d5791b839f3e76b7b0879c864cc89f26ae68d706984de5b12a",
        "7d73f11897f22c4f26551978505e722b51bd3341d78a9258fb059c3e8a38be2e",
        # 5d961008 and d33938a5 lack the complete verifier revocation checks.
        "ede0c72e3b67bdc1f2efc49822a5da4d6d224a4093c84664a1cba121d1971745",
        "58c4d5f9328504b1cf2310869fce139356cf7127f7d05f0d2d172cd7c17773d4",
    ),
    "endpoint.rs": (
        "fe3d08a6874b63ac42414a6f89e47dd648db5cdb582164ba28da125436ebb743",
    ),
}


def _references():
    for ref, overlay, extra in _historical():
        prior = {k: PRE_CAP[k] for k in (*CORE, *extra) if k in PRE_CAP}
        yield ref, prior | overlay, extra
        if ref == "a0f2d274":
            cap = (*extra, *CAP_ONLY)
            yield "090db91b", HF25, cap
            after_cut = (*cap, *TURN_CONTRACTS, *TURN_WIRE, *NEW_MODULES)
            yield "27786c1b", HF31, after_cut
            yield "c58e75da", BEFORE_HF65, (*after_cut, *ML_INPUTS)
            yield "2817ca02", BEFORE_HF76, (*after_cut, *ML_INPUTS)
            yield "185c6e60", BEFORE_HF81, (*after_cut, *ML_INPUTS)
            yield "48f28265", BEFORE_HF84, (*after_cut, *ML_INPUTS)
            yield "55ce9ca6", BEFORE_VF107, (*after_cut, *ML_INPUTS)
            yield "63c5fcc7", BEFORE_HF135, (*after_cut, *ML_INPUTS)
            paired = (*after_cut, *ML_INPUTS, HF128)
            yield "539596fa", BEFORE_LP131, paired
            yield HF135_LP, BEFORE_LP138, (*paired, *QUIET_MODULES)
            rise = (*paired, *QUIET_MODULES, RISE)
            yield LP138, BEFORE_HF144, rise
            yield HF144, BEFORE_LP150, rise
            yield LP150, BEFORE_HF160, rise
            yield HF160, BEFORE_HF168, rise
            yield HF168, BEFORE_LP180, (*rise, *JOINT)
            yield LP180, BEFORE_LP203, (*rise, *JOINT)
            edge = (*rise, *JOINT, *EDGE)
            yield LP203, BEFORE_HF287, edge
            soft = (*edge, SOFT_TEST)
            yield HF287, BEFORE_AM1, soft
            ambient = (*soft, *AMBIENT)
            yield AM1, BEFORE_HF466, ambient
            yield HF466, BEFORE_AF517, (*ambient, *LAB_ONLY)
            yield AF517, clocks.BEFORE, (*ambient, *LAB_ONLY)
            yield HF1057, follow.BEFORE, (*ambient, *LAB_ONLY)
            yield FOLLOW, {}, (*ambient, *LAB_ONLY, follow.MODULE)


def _key(name):
    return (
        name
        if name in (*HF5_DOCUMENTS, *WIRE, *TURN_WIRE, *ML_INPUTS)
        else NATIVE + name
    )


# Only exact historical pin sets prepopulate absences in the current tree.
# Explicit mutations stay visible, including empty or invalid pins.
_LAYOUTS = {frozenset(pins.items()): (ref, files) for ref, pins, files in _references()}


def _view(monkeypatch, overlay):
    root = study.exp.ROOT
    original = study.exp.digest
    pins = {root / _key(key): value for key, value in overlay.items()}
    monkeypatch.setattr(
        study.exp, "digest", lambda p: pins[p] if p in pins else original(p)
    )
    absent = set()
    layout = _LAYOUTS.get(frozenset(overlay.items()))
    if layout is not None:
        ref, files = layout
        if ref != FOLLOW:
            absent.add(root / _key(follow.MODULE))
        if ref not in (HF466, AF517, HF1057, FOLLOW):
            absent.update(root / _key(name) for name in (*LAB_ONLY, SOFT_PAIRS_DIR))
            if LATE in files:
                pins.setdefault(root / _key("arbiter.rs"), HF168_ARBITER)
        if ref not in (AM1, HF466, AF517, HF1057, FOLLOW):
            absent.update(root / _key(name) for name in (*AMBIENT, AMBIENT_DIR))
            for name, digest in BEFORE_AM1.items():
                if name in CORE or name in files or overlay == HF25:
                    pins.setdefault(root / _key(name), digest)
        if ref not in (LP180, LP203, HF287, AM1, HF466, AF517, HF1057, FOLLOW):
            # Exact older layouts must not inherit the new retirement rule
            # or the new HF128 assertion. Preserve earlier overrides.
            for name in (GUARD, HF128):
                if name in files:
                    pins.setdefault(root / _key(name), BEFORE_LP180[name])
        if LATE not in files:
            for name, digest in BEFORE_HF168.items():
                if name in files:
                    pins.setdefault(root / _key(name), digest)
            absent.update(root / _key(name) for name in NEW_ROOTS)
        if SOFT_TEST not in files:
            absent.add(root / _key(SOFT_TEST))
            # HF25 verifies this file even though it omits it in the report.
            if REPETITION in files or overlay == HF25:
                pins.setdefault(root / _key(REPETITION), BEFORE_HF287[REPETITION])
        if EDGE[0] not in files:
            absent.update(root / _key(name) for name in EDGE)
            for name, digest in BEFORE_LP203.items():
                if name in files:
                    pins.setdefault(root / _key(name), digest)
        if overlay == HF25:
            absent.update(root / _key(name) for name in NEW_MODULES)
        if QUIET_MODULES[0] not in files:
            absent.update(root / _key(name) for name in (*QUIET_MODULES, *QUIET_DIRS))
        if RISE not in files:
            absent.add(root / _key(RISE))
        if HF128 not in files:
            pins.setdefault(root / _key(HANDOFF), BEFORE_HF135[HANDOFF])
            absent.update(root / _key(name) for name in (HANDOFF_DIR, HF128))
        # AF517 also changed audio.proto. Preserve the earlier HF31 wire
        # for pre-AM1 layouts before filling any unchanged historical files.
        if ref not in (AF517, HF1057, FOLLOW):
            for name, digest in BEFORE_AF517.items():
                if name in files or overlay == HF25:
                    pins.setdefault(root / _key(name), digest)
        if ref not in (HF1057, FOLLOW):
            for name, digest in clocks.BEFORE.items():
                if name in files or overlay == HF25:
                    pins.setdefault(root / _key(name), digest)

    # Initial omissions belong only to exact layouts. Later edits to absent
    # apply to every overlay. Model only the module trees the binders inspect.
    folders = {
        root / _key(name)
        for name in (HANDOFF_DIR, *QUIET_DIRS, *JOINT_DIRS, AMBIENT_DIR, SOFT_PAIRS_DIR)
    }
    children, is_dir = Path.iterdir, Path.is_dir

    def linked(path):
        # Leave a route to a real link even inside an omitted directory.
        # Check links first so a directory link is never traversed here.
        return path.is_symlink() or (
            path in folders and is_dir(path) and any(linked(p) for p in children(path))
        )

    def visible(path):
        if not absent:
            return True
        if path in absent:
            return linked(path)
        parent = path.parent
        while parent in folders:
            if parent in absent:
                return linked(path)
            parent = parent.parent
        return True

    def present(check):
        return lambda path, **kwargs: visible(path) and check(path, **kwargs)

    def listing(path):
        if not visible(path):
            raise FileNotFoundError(path)
        return filter(visible, children(path))

    monkeypatch.setattr(Path, "iterdir", listing)
    for name in ("is_dir", "exists", "is_file"):
        monkeypatch.setattr(Path, name, present(getattr(Path, name)))
    return pins, absent


def _inventory(info):
    return {
        k: v for k, v in info.items() if k.startswith("crates/") or k in HF5_DOCUMENTS
    }


def _full_signature(info):
    inventory = _inventory(info)
    quiet = {_key(name) for name in QUIET_MODULES}
    runtime = inventory[_key("runtime.rs")]
    joined = runtime in (HF168_RUNTIME, *RETIREMENT)
    branch = {_key(name) for name in JOINT}
    assert inventory.keys() & branch == (branch if joined else set())
    enabled = joined or runtime in (
        LP131_RUNTIME,
        HF144_RUNTIME,
        LP150_RUNTIME,
        HF160_RUNTIME,
    )
    assert inventory.keys() & quiet == (quiet if enabled else set())
    rise = _key(RISE) in inventory
    assert not rise or enabled
    if joined or runtime in (HF144_RUNTIME, LP150_RUNTIME, HF160_RUNTIME):
        assert rise
    edge = {_key(name) for name in EDGE}
    present = inventory.keys() & edge
    if present:
        assert present == edge and runtime in RETIREMENT
    soft = _key(SOFT_TEST) in inventory
    assert not soft or present == edge
    ambient = {_key(name) for name in AMBIENT}
    assert inventory.keys() & ambient == (
        ambient if runtime in (AM1_RUNTIME, *LAB_RUNTIMES) else set()
    )
    lab = {_key(name) for name in LAB_ONLY}
    assert inventory.keys() & lab == (lab if runtime in LAB_RUNTIMES else set())
    has_prefix = _key(follow.MODULE) in inventory
    assert has_prefix == (runtime == FOLLOW_RUNTIME)
    assert len(inventory) == (
        63
        + has_prefix
        + int(_key(HF128) in inventory)
        + 3 * enabled
        + rise
        + 19 * joined
        + len(present)
        + soft
        + len(inventory.keys() & ambient)
        + len(inventory.keys() & lab)
    )
    return sha(encode(inventory))


@pytest.mark.parametrize(
    "ref,overlay,extra,target",
    [
        pytest.param(ref, overlay, extra, target, id=f"{ref}-{target}")
        for ref, overlay, extra in _references()
        for target in (*CORE, *HF5_DOCUMENTS, *extra)
    ],
)
def test_new_floor_requires_all_the_paired_s16_sources(
    monkeypatch, ref, overlay, extra, target
):
    monkeypatch.setattr(hf, "_source", dict)
    root = study.exp.ROOT
    original = study.exp.digest
    pins, _ = _view(monkeypatch, overlay)
    info = study._source()["hf6"]
    actual = _inventory(info).keys()
    expected = {_key(path) for path in (*CORE, *extra, *HF5_DOCUMENTS)}
    assert actual == expected
    assert all(info[k] == study.exp.digest(root / k) for k in expected)

    key = _key(target)
    wrong = {sha(b"unregistered")}
    code = "hf6_hf5"
    if target in extra:
        code = "hf6_channel" if extra == (CHANNEL,) else "hf6_raw"
        # Also try every other registered version of this component,
        # including the current file in the historical inventories.
        wrong.add(original(root / key))
        if "runtime/incomplete.rs" in extra:
            wrong.update(INTERMEDIATE.get(target, ()))
        if target in PRE_CAP:
            wrong.add(PRE_CAP[target])
        wrong.update(old[target] for _, old, _ in _references() if target in old)
        if target == "runtime.rs":
            wrong.add(PRE_GUARD)
        if target == QUIET_MODULES[1]:
            wrong.add(PRE_TICKET_TESTS)
        if target == CHANNEL:
            wrong.add(
                "6457b81d92a196e27ba6c5a955f607cb858fca58ec0024ed9fd02b5bffe6d875"
            )
    elif "runtime/late_prefix.rs" in extra:
        # HF20 coverage requires the entire pre-margin runtime. HF21 and
        # HF25 must likewise reject each other's paired producer.
        wrong.add(original(root / key))
        wrong.update(old[target] for _, old, _ in _references() if target in old)
    elif target == COVERAGE and "runtime/reset.rs" in extra:
        wrong.add(CAP_COVERAGE)
    wrong.discard(info[key])
    if (ref, target) in NEIGHBOURS:
        replacement, neighbour = NEIGHBOURS[ref, target]
        assert replacement in wrong
        wrong.remove(replacement)
        pins[root / key] = replacement
        swapped = study._source()["hf6"]
        assert swapped == info | {key: replacement}
        assert _full_signature(swapped) == GIT_INVENTORIES[neighbour]
    for replacement in sorted(wrong):
        pins[root / key] = replacement
        # A registered core still has to fail the downstream inventory.
        # Older coverage versions never shipped with the HF65 watchdog.
        known_core = (
            (
                target == COVERAGE
                and info[_key(WATCHDOG)] == BEFORE_HF65[WATCHDOG]
                and replacement in {HF20_COVERAGE, PRE_CAP[COVERAGE], CAP_COVERAGE}
            )
            or (
                target == COVERAGE
                and info[_key(WATCHDOG)] == HF65[WATCHDOG]
                and replacement in {CAP_COVERAGE, AM1_COVERAGE}
            )
            or (
                target == WATCHDOG
                and info[_key(COVERAGE)] == CAP_COVERAGE
                and replacement in {BEFORE_HF65[WATCHDOG], HF65[WATCHDOG]}
            )
        )
        expected_code = "hf6_raw" if known_core else code
        with pytest.raises(Invalid, match=expected_code):
            study._source()


@pytest.mark.parametrize(
    "overlay,name",
    [
        pytest.param(overlay, name, id=f"{ref}-{name}")
        for ref, overlay, extra in _references()
        if ref
        in (
            "090db91b",
            "27786c1b",
            "c58e75da",
            "2817ca02",
            "185c6e60",
            "48f28265",
            "55ce9ca6",
            "63c5fcc7",
            "539596fa",
            HF135_LP,
            LP138,
            HF144,
            LP150,
            HF160,
            HF168,
            LP180,
            LP203,
            HF287,
            AM1,
            HF466,
            AF517,
            HF1057,
            FOLLOW,
        )
        for name in (
            *CORE,
            *HF5_DOCUMENTS,
            *extra,
            *((*TURN_CONTRACTS, *TURN_WIRE) if ref == "090db91b" else ()),
            *(ML_INPUTS if ref in ("090db91b", "27786c1b") else ()),
        )
    ],
)
@pytest.mark.parametrize("file_check", ("is_file", "is_symlink"))
def test_cap_inventory_requires_regular_files(monkeypatch, overlay, name, file_check):
    monkeypatch.setattr(hf, "_source", dict)
    _view(monkeypatch, overlay)
    target = study.exp.ROOT / _key(name)
    original = getattr(Path, file_check)
    monkeypatch.setattr(
        Path,
        file_check,
        lambda p: file_check == "is_symlink" if p == target else original(p),
    )
    code = "hf6_hf5" if name in (*CORE, *HF5_DOCUMENTS) else "hf6_raw"
    with pytest.raises(Invalid, match=code):
        study._source()


@pytest.mark.parametrize(
    "name", (*TURN_CONTRACTS, *TURN_WIRE, *NEW_MODULES, *ML_INPUTS)
)
def test_original_cap_cannot_take_just_one_new_dependency(monkeypatch, name):
    monkeypatch.setattr(hf, "_source", dict)
    pins, absent = _view(monkeypatch, HF25)
    target = study.exp.ROOT / _key(name)
    if name in NEW_MODULES:
        absent.remove(target)
    elif name in HF25:
        del pins[target]  # Substitute the current Git blob.
    else:
        pins[target] = sha(b"unregistered")
    with pytest.raises(Invalid, match="hf6_raw"):
        study._source()


@pytest.mark.parametrize(
    "overlay",
    [
        HF25,
        HF31,
        BEFORE_HF76,
        BEFORE_HF81,
        BEFORE_HF84,
        BEFORE_VF107,
        BEFORE_HF135,
        BEFORE_LP131,
        BEFORE_LP138,
        BEFORE_HF144,
        BEFORE_LP150,
        BEFORE_HF160,
        BEFORE_HF168,
        BEFORE_LP180,
        BEFORE_LP203,
        BEFORE_HF287,
        BEFORE_AM1,
        BEFORE_HF466,
        BEFORE_AF517,
        clocks.BEFORE,
        follow.BEFORE,
        {},
    ],
    ids=[
        "090db91b",
        "27786c1b",
        "2817ca02",
        "185c6e60",
        "48f28265",
        "55ce9ca6",
        "63c5fcc7",
        "539596fa",
        HF135_LP,
        LP138,
        HF144,
        LP150,
        HF160,
        HF168,
        LP180,
        LP203,
        HF287,
        AM1,
        HF466,
        AF517,
        HF1057,
        FOLLOW,
    ],
)
@pytest.mark.parametrize(
    "choices",
    [
        pytest.param(flags, id="".join("B" if b else "A" for b in flags))
        for flags in product((False, True), repeat=len(LEGACY_PROTO))
    ],
)
def test_only_matching_proto_trees_belong_to_each_runtime(
    monkeypatch, overlay, choices
):
    monkeypatch.setattr(hf, "_source", dict)
    root = study.exp.ROOT
    pins, _ = _view(monkeypatch, overlay)
    # Start with a known topology, then substitute protocol files explicitly.
    if overlay == BEFORE_HF76:
        pins.update({root / _key(name): digest for name, digest in HF65.items()})
    pins.update({root / name: digest for name, digest in LEGACY_PROTO.items()})
    # The four protocol files must move together. HF25 predates RT55 and
    # HF65 requires all four changed files.
    for name, current in zip(LEGACY_PROTO, choices, strict=True):
        if current:
            del pins[root / name]
    if (not any(choices) and overlay in (HF25, HF31)) or (
        all(choices) and overlay != HF25
    ):
        assert study._source()["hf6"]
    else:
        with pytest.raises(Invalid, match="hf6_raw"):
            study._source()


@pytest.mark.parametrize(
    "overlay",
    [
        HF25,
        HF31,
        BEFORE_HF65,
        BEFORE_HF76,
        BEFORE_HF81,
        BEFORE_HF84,
        BEFORE_VF107,
        BEFORE_HF135,
        BEFORE_LP131,
        BEFORE_LP138,
        BEFORE_HF144,
        BEFORE_LP150,
        BEFORE_HF160,
        BEFORE_HF168,
        BEFORE_LP180,
        BEFORE_LP203,
        BEFORE_HF287,
        BEFORE_AM1,
        BEFORE_HF466,
        BEFORE_AF517,
        clocks.BEFORE,
        follow.BEFORE,
        {},
    ],
    ids=[
        "090db91b",
        "27786c1b",
        "c58e75da",
        "2817ca02",
        "185c6e60",
        "48f28265",
        "55ce9ca6",
        "63c5fcc7",
        "539596fa",
        HF135_LP,
        LP138,
        HF144,
        LP150,
        HF160,
        HF168,
        LP180,
        LP203,
        HF287,
        AM1,
        HF466,
        AF517,
        HF1057,
        FOLLOW,
    ],
)
@pytest.mark.parametrize(
    "partial", [DRAFT_RECIPE, REDACTION_ONLY], ids=["e4448884", "1ca9b047"]
)
def test_partial_spanish_review_is_rejected(monkeypatch, overlay, partial):
    monkeypatch.setattr(hf, "_source", dict)
    pins, _ = _view(monkeypatch, overlay)
    pins.update({study.exp.ROOT / key: value for key, value in partial.items()})
    with pytest.raises(Invalid, match="hf6_raw"):
        study._source()


@pytest.mark.parametrize(
    "overlay", [HF25, HF31, BEFORE_HF65], ids=["090db91b", "27786c1b", "c58e75da"]
)
@pytest.mark.parametrize("watchdog,ring", tuple(product((False, True), repeat=2)))
def test_shifted_recovery_is_bound_to_the_ring_and_full_rt55_tree(
    monkeypatch, overlay, watchdog, ring
):
    monkeypatch.setattr(hf, "_source", dict)
    pins, _ = _view(monkeypatch, overlay)
    for name, shifted in ((WATCHDOG, watchdog), (RING, ring)):
        if shifted:
            pins[study.exp.ROOT / _key(name)] = HF65[name]
    if not (watchdog or ring) or (watchdog and ring and overlay == BEFORE_HF65):
        info = study._source()["hf6"]
        expected = HF65 if watchdog else BEFORE_HF65
        for name in (WATCHDOG, RING):
            assert info[_key(name)] == expected[name]
        if overlay != HF25:
            for name, pin in BEFORE_HF76.items():
                assert info[_key(name)] == pin
    else:
        with pytest.raises(Invalid, match="hf6_raw"):
            study._source()


@pytest.mark.parametrize("overlay", [BEFORE_HF65, BEFORE_HF76])
@pytest.mark.parametrize("runtime,debt", tuple(product((False, True), repeat=2)))
def test_listener_handoff_and_cut_evidence_are_an_atomic_pair(
    monkeypatch, overlay, runtime, debt
):
    monkeypatch.setattr(hf, "_source", dict)
    pins, _ = _view(monkeypatch, overlay)
    if runtime:
        pins[study.exp.ROOT / _key("runtime.rs")] = BEFORE_HF81["runtime.rs"]
    if debt:
        del pins[study.exp.ROOT / _key("runtime/onset_debt.rs")]
    if not (runtime or debt) or (runtime and debt and overlay == BEFORE_HF76):
        assert study._source()["hf6"]
    else:
        with pytest.raises(Invalid, match="hf6_raw"):
            study._source()


@pytest.mark.parametrize(
    "ref,overlay",
    [
        ("c58e75da", BEFORE_HF65),
        ("2817ca02", BEFORE_HF76),
        ("185c6e60", BEFORE_HF81),
        ("48f28265", BEFORE_HF84),
    ],
)
@pytest.mark.parametrize(
    "runtime",
    (None, BEFORE_VF107["runtime.rs"], VF107_RUNTIME, *INTERMEDIATE["runtime.rs"][-2:]),
    ids=["unchanged", "55ce9ca6", "63c5fcc7", "5d961008", "d33938a5"],
)
@pytest.mark.parametrize("arbiter", [False, True])
def test_prefix_acknowledgement_requires_the_matching_arbiter(
    monkeypatch, ref, overlay, runtime, arbiter
):
    monkeypatch.setattr(hf, "_source", dict)
    pins, _ = _view(monkeypatch, overlay)
    if runtime:
        pins[study.exp.ROOT / _key("runtime.rs")] = runtime
    if arbiter:
        pins[study.exp.ROOT / _key("arbiter.rs")] = HF84_ARBITER
    expected = None
    revision = runtime or overlay["runtime.rs"]
    if not arbiter and revision == overlay["runtime.rs"]:
        expected = ref
    elif arbiter and ref in ("185c6e60", "48f28265"):
        expected = {
            BEFORE_VF107["runtime.rs"]: "55ce9ca6",
            VF107_RUNTIME: "63c5fcc7",
        }.get(revision)
    if expected is not None:
        assert _full_signature(study._source()["hf6"]) == GIT_INVENTORIES[expected]
    else:
        with pytest.raises(Invalid, match="hf6_raw"):
            study._source()


@pytest.mark.parametrize(
    "runtime,signature",
    [
        pytest.param(
            INTERMEDIATE["runtime.rs"][-2],
            "1648ea484b3aaee2248da283d12516d53f4752bb71fe315225478f0288754b2d",
            id="5d961008",
        ),
        pytest.param(
            INTERMEDIATE["runtime.rs"][-1],
            "f40ad3dbde36bd723c2bee9652bf0438e7fe5991946fc0fff9858a6e061337e8",
            id="d33938a5",
        ),
    ],
)
def test_rejected_verifier_revisions_match_their_git_trees(
    monkeypatch, runtime, signature
):
    monkeypatch.setattr(hf, "_source", dict)
    # Both unapproved Git trees differ from 63c5fcc7 only in this file.
    pins, _ = _view(monkeypatch, BEFORE_HF135)
    info = study._source()["hf6"]
    assert _full_signature(info | {_key("runtime.rs"): runtime}) == signature
    pins[study.exp.ROOT / _key("runtime.rs")] = runtime
    with pytest.raises(Invalid, match="hf6_raw"):
        study._source()


@pytest.mark.parametrize(
    "overlay",
    [
        {HANDOFF: sha(b"edited")},
        {HANDOFF: ""},
        BEFORE_LP131 | {HANDOFF: sha(b"edited")},
        BEFORE_LP131 | {HF128: sha(b"edited")},
        {QUIET_MODULES[-1]: ""},
    ],
    ids=("parent", "empty", "edited-vf-parent", "edited-vf-child", "empty-ticket"),
)
def test_explicit_override_cannot_downgrade_or_restore_a_pin(monkeypatch, overlay):
    monkeypatch.setattr(hf, "_source", dict)
    root = study.exp.ROOT
    pins, absent = _view(monkeypatch, overlay)
    assert not absent
    assert pins == {root / _key(name): value for name, value in overlay.items()}
    assert all(study.exp.digest(path) == value for path, value in pins.items())
    with pytest.raises(Invalid, match="hf6_raw"):
        study._source()


def test_repinning_the_current_handoff_keeps_the_live_tree(monkeypatch):
    monkeypatch.setattr(hf, "_source", dict)
    digest = study.exp.digest(study.exp.ROOT / _key(HANDOFF))
    _view(monkeypatch, {HANDOFF: digest})
    assert _full_signature(study._source()["hf6"]) == GIT_INVENTORIES[FOLLOW]


def test_noncanonical_view_tracks_late_absences_and_restores_source(monkeypatch):
    monkeypatch.setattr(hf, "_source", dict)
    source = study._source()["hf6"]
    overlay = {HANDOFF: source[_key(HANDOFF)]}
    assert frozenset(overlay.items()) not in _LAYOUTS
    _, absent = _view(monkeypatch, overlay)
    assert not absent
    assert study._source()["hf6"] == source

    child = study.exp.ROOT / _key(HF128)
    folder = child.parent
    absent.add(child)
    with pytest.raises(Invalid, match="hf6_raw"):
        study._source()
    assert not child.exists() and not child.is_file()
    assert child not in folder.iterdir()
    absent.remove(child)
    assert child.is_file() and child in folder.iterdir()

    absent.add(folder)
    assert not folder.exists() and not folder.is_dir()
    assert folder not in folder.parent.iterdir()
    with pytest.raises(FileNotFoundError):
        list(folder.iterdir())
    assert not child.exists() and not child.is_file()
    with pytest.raises(Invalid, match="hf6_raw"):
        study._source()
    absent.clear()
    assert study._source()["hf6"] == source


def test_hidden_quiet_context_also_hides_nested_tickets(monkeypatch):
    monkeypatch.setattr(hf, "_source", dict)
    _, absent = _view(monkeypatch, {})
    folder, tests = (study.exp.ROOT / _key(n) for n in QUIET_DIRS)
    ticket = study.exp.ROOT / _key(QUIET_MODULES[-1])
    absent.add(folder)
    assert not tests.is_dir() and not ticket.is_file()
    with pytest.raises(FileNotFoundError):
        list(tests.iterdir())
    with pytest.raises(Invalid, match="hf6_raw"):
        study._source()
    absent.clear()
    assert ticket in tests.iterdir() and ticket.is_file()


@pytest.mark.parametrize(
    "name",
    (HANDOFF_DIR, HF128, HANDOFF_DIR + "/extra.rs"),
    ids=("folder", "module", "extra"),
)
@pytest.mark.parametrize("dangling", (False, True), ids=("linked", "dangling"))
def test_pre_hf128_absence_does_not_conceal_real_links(
    monkeypatch, tmp_path, name, dangling
):
    monkeypatch.setattr(study.exp, "ROOT", tmp_path)
    base = tmp_path / NATIVE
    folder, child = base / HANDOFF_DIR, base / HF128
    folder.mkdir(parents=True)
    child.write_bytes(b"child")
    _, absent = _view(monkeypatch, BEFORE_HF135)
    assert {folder, child} <= absent
    runtime = {_key("runtime.rs"): VF107_RUNTIME}
    bound = runtime.copy()
    study._bind_handoff(base, bound)
    assert bound == runtime  # An ordinary pre-HF128 omission is allowed.
    assert not folder.exists() and not child.exists()

    path = base / name
    if path not in absent:
        path.write_bytes(b"extra")
    original = path.rename(tmp_path / "original")
    path.symlink_to(
        tmp_path / "missing" if dangling else original,
        target_is_directory=path == folder,
    )
    assert path.is_symlink() and path in path.parent.iterdir()
    assert path.exists() is not dangling
    with pytest.raises(Invalid, match="hf6_raw"):
        study._bind_handoff(base, bound)
    assert bound == runtime


@pytest.mark.parametrize(
    "overlay", ({}, {HANDOFF: sha(b"synthetic")}), ids=("live", "partial")
)
def test_view_keeps_real_links_visible_in_simulated_absences(
    monkeypatch, tmp_path, overlay
):
    monkeypatch.setattr(study.exp, "ROOT", tmp_path)
    base = tmp_path / NATIVE
    folder = base / HANDOFF_DIR
    folder.mkdir(parents=True)
    (base / HF128).write_bytes(b"child")
    _, absent = _view(monkeypatch, overlay)
    runtime = {_key("runtime.rs"): HF144_RUNTIME}
    bound = runtime.copy()
    study._bind_handoff(base, bound)
    assert bound == runtime | {_key(HF128): sha(b"child")}

    # The same valid child now sits behind a directory link.
    target = folder.rename(tmp_path / "target")
    folder.symlink_to(target, target_is_directory=True)
    absent.add(folder)
    assert folder.is_symlink() and folder.exists() and folder.is_dir()
    assert folder in folder.parent.iterdir()
    with pytest.raises(Invalid, match="hf6_raw"):
        study._bind_handoff(base, runtime)


@pytest.mark.parametrize("overlay", (BEFORE_VF107, BEFORE_HF135), ids=("hf84", "vf107"))
def test_missing_handoff_tree_rejects_linked_runtime_parent(monkeypatch, overlay):
    monkeypatch.setattr(hf, "_source", dict)
    _view(monkeypatch, overlay)
    folder = study.exp.ROOT / _key(HANDOFF_DIR)
    assert not folder.exists()
    original = Path.is_symlink
    monkeypatch.setattr(Path, "is_symlink", lambda p: p == folder.parent or original(p))
    with pytest.raises(Invalid, match="hf6_raw"):
        study._source()


@pytest.mark.parametrize("parent", ("original", "hf128"))
@pytest.mark.parametrize("child", ("absent", "c00130aa", "final"))
@pytest.mark.parametrize(
    "ref,draft_signature,without_handoff",
    [
        (
            "539596fa",
            "50ab303e388e2bf37abb72da4f22d581c4f280a271a71f4238986623e7025450",
            GIT_INVENTORIES["63c5fcc7"],
        ),
        (
            HF135_LP,
            "fdaf0ce5dd2b67b77dd5886c83013a411a0c3fefc4957e85eab7f9c205258717",
            "df9340b1a6aa80c4aaac5c8ed91276eec7de8a4f6c8233bc7e01590dffe9103c",
        ),
        (
            LP138,
            "6d2af5a88d163751a91d97b8f9c2b300f50a2d73bbc0c8e9b19b4cac92196ca3",
            "4e8759a1537e0be7de56a7ccd00017dbbd3cc9561cff09885036812436e36f8e",
        ),
        (
            HF144,
            "a9e47964140f9d4a823f4349ca1a8f197a2a49702242b0d514b2a35af93566a2",
            "e6386aa1dec37565f3775fc9697e1bce08772c2227332ae1337edd2a2c11d27d",
        ),
        (
            LP150,
            "00ff5b794ac54fd779c3eb9c69ec5b18321e7f105da94a1a390897c05192134f",
            "7ab4ef07d4eb18ed862e504af67e1f4a9228580169c4f118dcfee333469ad39e",
        ),
        (
            HF160,
            "0b8df8e0fd87190c40e521b7d03aadc78977f86aa1e89af81e26676646b46702",
            "fef05e43292527946a8d925fb8f07ca757f568311865103379edc5866a33ceff",
        ),
        (
            HF168,
            "307a3355ce603a5018f1351af64fad6ac1048443e321a65f5ff8222a30c43811",
            "30efc7e724c7273724cbf78e40b7c084939374d1762b8969bf39511b0892911d",
        ),
        (
            LP180,
            "6cbf98f83e4a934a36733cb66b672da6d3187ab91d6871ab77366555faece779",
            "4e9505e85824cc9255eb4ceaba21580238d83bab364c3620e76dd8a4274fec83",
        ),
        (
            LP203,
            "88778b8fc625e963c5fcd73d8771bcaf570401dd217b3d1bb6359b13ccf0283f",
            "3b8cde9e8eba64d3116891756a9dd642b4d6ee4bd6986f5ac78c73e40a39ae1d",
        ),
        (
            HF287,
            "395dc9b6e2fe3c6dc26158f7cd0356d362d6cb4004f3eee93eafdc82344de680",
            "12a88b44bd5c6bd75de9f5fbbe0644470902b000ecd683538d0b315d685efc22",
        ),
        (
            AM1,
            # Inventory at 796074cc, changing only the child to c00130aa
            # or restoring its parent to the last version without that child.
            "6de3e9b78ebc92db453485d34ed7f31f9bcb085889e0a28712f05fcd3740f375",
            "203b0cf95647491daa10620107e1e1b6d67df9e2fed504845a2e39162caa3a67",
        ),
        (
            HF466,
            "9ab95d940575165cc33da9370d4fa198f630583f20fcf24a71086344ffd6e8fc",
            "19874454d4dfec54bf13b1c912a88b383c4dc66f68b60d5fab076150e909bf90",
        ),
        (
            AF517,
            "0cbbc2ef132ad7f1841d1ee98dc9f405454d570b900434fe52c89499f8285fad",
            "4e12e311787c7c4f3f09ac71dfef3de20b116f06b97cd32d62234ca966b0e90d",
        ),
        (
            HF1057,
            "a12e0f1a417a3f11f78cdf8797562155c169e5faabfdf83c315f33d11f5fe75d",
            "f16c6446e07c5682f9f73693507ae4fb643f00f4827360a9297ca7eadeef2f6d",
        ),
        (
            FOLLOW,
            "2492a3ca8dd83905e6361c960a438955263346211d4dc2e39834af4392d1d976",
            "7fc2f2cb21915fb0a4e9bdfde932de3d58d65d6793bb6734b23015f8b5c7aa6d",
        ),
    ],
    ids=(
        "hf135",
        "hf135-lp",
        "lp138",
        "hf144",
        "lp150",
        "hf160",
        "hf168",
        "lp180",
        "lp203",
        "hf287",
        "am1",
        "hf466",
        "af517",
        "hf1057",
        "follow",
    ),
)
def test_handoff_parent_and_child_are_atomic(
    monkeypatch, parent, child, ref, draft_signature, without_handoff
):
    monkeypatch.setattr(hf, "_source", dict)
    root = study.exp.ROOT
    overlay = next(o for rev, o, _ in _references() if rev == ref)
    pins, absent = _view(monkeypatch, overlay)
    final = study._source()["hf6"]
    draft = "00aaaa0c1769f4d3c19e5cbdebef0ca08c4743220258b23ff8522e0834b7544e"
    assert _full_signature(final | {_key(HF128): draft}) == draft_signature
    # 235a100b alone and LP138 without HF128 cannot stand in for the pair.
    del final[_key(HF128)]
    final[_key(HANDOFF)] = BEFORE_HF135[HANDOFF]
    assert _full_signature(final) == without_handoff
    if parent == "original":
        pins[root / _key(HANDOFF)] = BEFORE_HF135[HANDOFF]
    if child == "absent":
        absent.update(root / _key(n) for n in (HANDOFF_DIR, HF128))
    if child == "c00130aa":
        pins[root / _key(HF128)] = draft
    valid = {("hf128", "final"): ref}
    if ref == "539596fa":
        valid[("original", "absent")] = "63c5fcc7"
    if expected := valid.get((parent, child)):
        assert _full_signature(study._source()["hf6"]) == GIT_INVENTORIES[expected]
    else:
        with pytest.raises(Invalid, match="hf6_raw"):
            study._source()


@pytest.mark.parametrize("mutation", ("link", "extra", "empty", "file"))
@pytest.mark.parametrize(
    "overlay",
    (
        BEFORE_LP131,
        BEFORE_LP138,
        BEFORE_HF144,
        BEFORE_LP150,
        BEFORE_HF160,
        BEFORE_HF168,
        BEFORE_LP180,
        BEFORE_LP203,
        BEFORE_HF287,
        BEFORE_AM1,
        BEFORE_HF466,
        BEFORE_AF517,
        clocks.BEFORE,
        follow.BEFORE,
        {},
    ),
    ids=(
        "hf135",
        "hf135-lp",
        "lp138",
        "hf144",
        "lp150",
        "hf160",
        "hf168",
        "lp180",
        "lp203",
        "hf287",
        "am1",
        "hf466",
        "af517",
        "hf1057",
        "follow",
    ),
)
def test_handoff_module_tree_is_closed(monkeypatch, mutation, overlay):
    monkeypatch.setattr(hf, "_source", dict)
    _view(monkeypatch, overlay)
    folder = study.exp.ROOT / _key(HANDOFF_DIR)
    if mutation in ("link", "file"):
        method = "is_symlink" if mutation == "link" else "is_dir"
        original = getattr(Path, method)
        monkeypatch.setattr(
            Path, method, lambda p: mutation == "link" if p == folder else original(p)
        )
    else:
        original = Path.iterdir
        children = (
            [*original(folder), folder / "unexpected.rs"] if mutation == "extra" else []
        )
        monkeypatch.setattr(
            Path, "iterdir", lambda p: iter(children) if p == folder else original(p)
        )
    with pytest.raises(Invalid, match="hf6_raw"):
        study._source()


@pytest.mark.parametrize(
    "overlay",
    [
        pytest.param(pins, id=ref)
        for ref, pins, files in _references()
        if HF128 not in files
    ],
)
def test_unrelated_runtimes_reject_an_orphan_handoff_test(monkeypatch, overlay):
    monkeypatch.setattr(hf, "_source", dict)
    _, absent = _view(monkeypatch, overlay)
    absent.difference_update(study.exp.ROOT / _key(n) for n in (HANDOFF_DIR, HF128))
    with pytest.raises(Invalid, match="hf6_raw"):
        study._source()


@pytest.mark.parametrize(
    "runtime,signature",
    [
        pytest.param(
            PRE_GUARD,
            "bc810db3f3ca23f10b7fd00fff858f44e61b66d576386e346ca7f59d49dfd26a",
            id="18fbdbcc",
        ),
        pytest.param(
            LP131_RUNTIME,
            "40b6e7d0465c8b52e6ce2f8115f7f1ecf1bed9b157d1c3f51f8dc791d518f587",
            id="ec7ed34a",
        ),
    ],
)
@pytest.mark.parametrize("handoff", (False, True))
def test_pre_ticket_revisions_are_not_lp131(monkeypatch, runtime, signature, handoff):
    monkeypatch.setattr(hf, "_source", dict)
    with monkeypatch.context() as view:
        _view(view, BEFORE_LP138)
        info = study._source()["hf6"]
    files = _inventory(info)
    files[_key("runtime.rs")] = runtime
    files[_key(QUIET_MODULES[1])] = PRE_TICKET_TESTS
    del files[_key(QUIET_MODULES[2])]
    root = study.exp.ROOT
    pins, absent = _view(monkeypatch, BEFORE_HF135)
    absent.difference_update(root / _key(n) for n in (*QUIET_MODULES, *QUIET_DIRS))
    if handoff:
        absent.difference_update(root / _key(n) for n in (HANDOFF_DIR, HF128))
        assert len(files) == 66 and sha(encode(files)) == (
            "d390a5d080fea1eb46bbc6c045ba494a616698dd1ca6558086df7608fc11e46c"
            if runtime == PRE_GUARD
            else "c8cf48032136c49c60060f54b1068eec0988f8f963f247676181b3e676bbb573"
        )
    else:
        del files[_key(HF128)]
        files[_key(HANDOFF)] = BEFORE_HF135[HANDOFF]
        assert len(files) == 65 and sha(encode(files)) == signature
    pins.update({root / key: digest for key, digest in files.items()})
    folder = root / _key(QUIET_DIRS[0])
    original = Path.iterdir
    monkeypatch.setattr(
        Path,
        "iterdir",
        lambda p: iter([folder / "tests.rs"]) if p == folder else original(p),
    )
    with pytest.raises(Invalid, match="hf6_raw"):
        study._source()


@pytest.mark.parametrize("handoff", (False, True))
def test_lp131_rejects_tickets_before_revocation_coverage(monkeypatch, handoff):
    monkeypatch.setattr(hf, "_source", dict)
    pins, absent = _view(monkeypatch, BEFORE_LP138)
    inventory = study._source()["hf6"]
    # Git 32cf13f8 has the same runtime and paths, but predates LP134-T.
    key = _key("runtime/quiet_context/tests/tickets.rs")
    old = "5ffd38a1c5439e5cad56438f10cdea8e4ba7a67f65fbccd6a3409a1435c758d6"
    if not handoff:
        del inventory[_key(HF128)]
        inventory[_key(HANDOFF)] = BEFORE_HF135[HANDOFF]
    assert _full_signature(inventory | {key: old}) == (
        "2befecb2614bfcf6cc84fc05142e2a3433cc7e5116774806314b1be9b3a892f6"
        if handoff
        else "ca56a95ad5fb18ab18712985152a3dad9eb44edd8df98045d5b7d815cd76dcbc"
    )
    if not handoff:
        pins[study.exp.ROOT / _key(HANDOFF)] = BEFORE_HF135[HANDOFF]
        absent.update(study.exp.ROOT / _key(n) for n in (HANDOFF_DIR, HF128))
    pins[study.exp.ROOT / key] = old
    with pytest.raises(Invalid, match="hf6_raw"):
        study._source()


# Intermediate Git trees 02ea2ed8 and 1e64b32c never completed a valid trio.
DRAFT_RISE = {
    "02ea2ed8": "834cd477c6f2c8da1c619bda98b640bd05bbcc8b4cd8199b63ffd8ef3cc46bd4",
    "1e64b32c": "9faa32be2aa6d883f19fae7f123b670af6bb98a25be910a972c8eb7fb580428a",
}


@pytest.mark.parametrize("module", ("lp134", "lp138", "lp150"))
@pytest.mark.parametrize("parent", ("lp134", "lp138"))
@pytest.mark.parametrize("rise", ("absent", *DRAFT_RISE, "lp138", "lp150"))
@pytest.mark.parametrize(
    "runtime",
    (LP131_RUNTIME, HF144_RUNTIME, LP150_RUNTIME, HF160_RUNTIME),
    ids=("lp138", "hf144", "lp150", "hf160"),
)
def test_lp138_replaces_both_parents_and_adds_the_child_atomically(
    monkeypatch, module, parent, rise, runtime
):
    # 10ae15be and 11aacb3f already have both new files but still run
    # the old primary precedence. HF160 retains both LP150 companions.
    monkeypatch.setattr(hf, "_source", dict)
    pins, absent = _view(monkeypatch, BEFORE_HF168)
    root = study.exp.ROOT
    pins[root / _key("runtime.rs")] = runtime
    if module != "lp150":
        overlay = BEFORE_LP138 if module == "lp134" else BEFORE_LP150
        pins[root / _key(QUIET_MODULES[0])] = overlay[QUIET_MODULES[0]]
    if parent == "lp134":
        pins[root / _key(QUIET_MODULES[1])] = BEFORE_LP138[QUIET_MODULES[1]]
    if rise == "absent":
        absent.add(root / _key(RISE))
    elif rise != "lp150":
        pins[root / _key(RISE)] = DRAFT_RISE.get(rise, BEFORE_LP150[RISE])
    valid = {
        (LP131_RUNTIME, "lp134", "lp134", "absent"): HF135_LP,
        (LP131_RUNTIME, "lp138", "lp138", "lp138"): LP138,
        (HF144_RUNTIME, "lp138", "lp138", "lp138"): HF144,
        (LP150_RUNTIME, "lp150", "lp138", "lp150"): LP150,
        (HF160_RUNTIME, "lp150", "lp138", "lp150"): HF160,
    }
    if ref := valid.get((runtime, module, parent, rise)):
        assert _full_signature(study._source()["hf6"]) == GIT_INVENTORIES[ref]
    else:
        with pytest.raises(Invalid, match="hf6_raw"):
            study._source()


@pytest.mark.parametrize(
    "runtime", (LP150_RUNTIME, HF160_RUNTIME), ids=("lp150", "hf160")
)
@pytest.mark.parametrize(
    "changed",
    [(RISE,), (QUIET_MODULES[0],), (RISE, QUIET_MODULES[0])],
    ids=("ceac5af7-rise", "module-only", "abe1b664-both"),
)
def test_lp153_components_do_not_belong_to_either_playback_tree(
    monkeypatch, runtime, changed
):
    # The LP153 candidate changes these two files relative to LP150.
    # Neither a partial substitution nor that complete alternative is in scope.
    alternative = {
        "runtime/quiet_context.rs": "171c9c9193007d574ba55aec5b9f65cab04a1a2e8466b39870a6056dde1fde31",
        RISE: "e8d21689ef4dc288f08b691642d527b25ec39e01ca122c6cebc8656ffa3ea0b9",
    }
    monkeypatch.setattr(hf, "_source", dict)
    pins, _ = _view(
        monkeypatch, BEFORE_HF160 if runtime == LP150_RUNTIME else BEFORE_HF168
    )
    ref = LP150 if runtime == LP150_RUNTIME else HF160
    assert _full_signature(study._source()["hf6"]) == GIT_INVENTORIES[ref]
    for name in changed:
        pins[study.exp.ROOT / _key(name)] = alternative[name]
    with pytest.raises(Invalid, match="hf6_raw"):
        study._source()


def test_intermediate_playback_runtime_cannot_stand_in_for_the_final_fix(monkeypatch):
    monkeypatch.setattr(hf, "_source", dict)
    pins, _ = _view(monkeypatch, BEFORE_HF168)
    source = study._source()["hf6"]
    # 00ae05a5 counts the coincident wake but has not yet sealed the run.
    draft = "e3506c065b7172840bd1016d98a833c11e44322858cc5531dadb183ca99b4335"
    assert sha(encode(_inventory(source) | {_key("runtime.rs"): draft})) == (
        "96346228e2f85c77df26e55ca81e49ca746ca67c3b15ea010ad3abf22c9a36d1"
    )
    pins[study.exp.ROOT / _key("runtime.rs")] = draft
    with pytest.raises(Invalid, match="hf6_raw"):
        study._source()


@pytest.fixture
def live_tree(monkeypatch, tmp_path):
    return follow.copy_tree(monkeypatch, tmp_path)


@pytest.fixture
def scoped_tree(monkeypatch, tmp_path):
    # Historical tests start at the complete AF517 producer. Restore all
    # four changed files before undoing any older changes to the runtime.
    source = clocks.copy_tree(monkeypatch, tmp_path)
    for name in clocks.BEFORE:
        clocks.restore(tmp_path, source, name)
    assert _full_signature(source) == GIT_INVENTORIES[AF517]
    assert study._source()["hf6"] == source
    return source


def test_secondary_retirement_requires_the_whole_git_trio(monkeypatch):
    monkeypatch.setattr(hf, "_source", dict)
    root = study.exp.ROOT
    assert {
        name: sha((root / _key(name)).read_bytes()) for name in LP180_FILES
    } == LP180_FILES | {"runtime.rs": FOLLOW_RUNTIME}
    # 4c61f446 has the final guard but neither the persistent horizon nor its
    # HF128 test. Cross every actual version, including that intermediate tree.
    interim = {
        "runtime.rs": "a4b1ca7ee96fefcf1c8b66fb5033d908b7b6005a3ef09a3bdd98707762d789f0",
        GUARD: LP180_FILES[GUARD],
        HF128: "95c866ab0104c7325724710b687b70d7a0cb49bae13e731e1f9904480a0c1382",
    }
    pins, _ = _view(monkeypatch, BEFORE_LP203)
    original = _inventory(study._source()["hf6"])
    for combination in product(
        *(
            dict.fromkeys(tree[k] for tree in (BEFORE_LP180, interim, LP180_FILES))
            for k in LP180_FILES
        )
    ):
        files = dict(zip(LP180_FILES, combination, strict=True))
        pins.update({root / _key(name): value for name, value in files.items()})
        if files == interim:
            assert sha(encode(original | {_key(k): v for k, v in files.items()})) == (
                "c7f0c0509240d33de4d30434ff4bb5a49468ff3610c3b8dc5a67b26928254a92"
            )
        if files in (BEFORE_LP180, LP180_FILES):
            ref = HF168 if files == BEFORE_LP180 else LP180
            assert _full_signature(study._source()["hf6"]) == GIT_INVENTORIES[ref]
        else:
            with pytest.raises(Invalid, match="^hf6_raw$"):
                study._source()


@pytest.mark.parametrize(
    "ref,overlay",
    [
        (HF160, BEFORE_HF168),
        (HF168, BEFORE_LP180),
        (LP180, BEFORE_LP203),
        (LP203, BEFORE_HF287),
        (HF287, BEFORE_AM1),
        (AM1, BEFORE_HF466),
        (HF466, BEFORE_AF517),
        (AF517, clocks.BEFORE),
        (HF1057, follow.BEFORE),
        (FOLLOW, {}),
    ],
)
def test_full_inventory_rejects_absent_or_borrowed_handoff(
    live_tree, tmp_path, monkeypatch, ref, overlay
):
    pins, _ = _view(monkeypatch, overlay)
    expected = _inventory(study._source()["hf6"])
    assert _full_signature(expected) == GIT_INVENTORIES[ref]
    module = tmp_path / _key(HF128)
    if ref in (LP180, LP203, HF287, AM1, HF466, AF517, HF1057, FOLLOW):
        module.parent.rename(tmp_path / "removed")
        del expected[_key(HF128)]
    else:
        # Reveal the physical LP180 file in an otherwise historical tree.
        del pins[module]
        expected[_key(HF128)] = LP180_FILES[HF128]

    # A missing directory is legal before HF128. Check that the full
    # inventory reaches the seal with exactly this one change.
    checked = []

    def observe(raw):
        checked.append(sha(raw))
        return checked[-1]

    monkeypatch.setattr(study, "sha", observe)
    with pytest.raises(Invalid, match="^hf6_raw$"):
        study._source()
    assert checked[-1] == sha(encode(expected)) != GIT_INVENTORIES[ref]


@pytest.mark.parametrize(
    "ref,overlay",
    [
        (HF168, BEFORE_LP180),
        (LP180, BEFORE_LP203),
        (LP203, BEFORE_HF287),
        (HF287, BEFORE_AM1),
        (AM1, BEFORE_HF466),
        (HF466, BEFORE_AF517),
        (AF517, clocks.BEFORE),
        (HF1057, follow.BEFORE),
        (FOLLOW, {}),
    ],
)
def test_joint_branches_require_the_matching_runtime_and_arbiter(
    monkeypatch, ref, overlay
):
    monkeypatch.setattr(hf, "_source", dict)
    with monkeypatch.context() as view:
        _view(view, overlay)
        live = study._source()["hf6"]
    assert _full_signature(live) == GIT_INVENTORIES[ref]
    assert live[_key("arbiter.rs")] == (
        HF466_ARBITER if ref in (HF466, AF517, HF1057, FOLLOW) else HF168_ARBITER
    )
    base = study.exp.ROOT / NATIVE
    before_quiet = []
    bind_quiet = study._bind_quiet

    def observe(base, baseline):
        before_quiet.append({name: baseline[_key(name)] for name in LP180_FILES})
        bind_quiet(base, baseline)

    monkeypatch.setattr(study, "_bind_quiet", observe)
    # Cross the five shared files independently, with and without the new
    # branches. Exactly the two original combinations are admissible.
    for joined in (False, True):
        with monkeypatch.context() as view:
            pins, _ = _view(view, overlay if joined else BEFORE_HF168)
            for choices in product((False, True), repeat=len(BEFORE_HF168)):
                for (name, old), use_new in zip(
                    BEFORE_HF168.items(), choices, strict=True
                ):
                    pins[study.exp.ROOT / _key(name)] = (
                        live[_key(name)] if use_new else old
                    )
                runtime = pins[base / "runtime.rs"]
                # The raw ring must follow the selected runtime to reach
                # the arbiter test. Its independent swaps are covered on disk.
                if ref in (HF1057, FOLLOW):
                    clock = (
                        clocks.AFTER
                        if runtime in (HF1057_RUNTIME, FOLLOW_RUNTIME)
                        else clocks.BEFORE
                    )
                    for name, digest in clock.items():
                        if name != "runtime.rs":
                            pins[base / name] = digest
                # Pair the guard and handoff with the selected runtime,
                # independently of the directory layout under test.
                trio = LP180_FILES if runtime in RETIREMENT else BEFORE_LP180
                for companion in (GUARD, HF128):
                    pins[base / companion] = trio[companion]
                if all(flag == joined for flag in choices):
                    expected = ref if joined else HF160
                    assert (
                        _full_signature(study._source()["hf6"])
                        == GIT_INVENTORIES[expected]
                    )
                else:
                    with pytest.raises(Invalid, match="^hf6_raw$"):
                        study._source()
                assert before_quiet == [trio | {"runtime.rs": runtime}]
                before_quiet.clear()
                if all(flag != joined for flag in choices):
                    # The late window check stops _source before the joint
                    # branches. Exercise the latter independently as well.
                    with pytest.raises(Invalid, match="^hf6_raw$"):
                        study._bind_joint(base, {_key("runtime.rs"): runtime})


@pytest.mark.parametrize("name", NEW_ROOTS)
def test_hf160_cannot_inherit_an_orphan_joint_branch(monkeypatch, name):
    monkeypatch.setattr(hf, "_source", dict)
    _, absent = _view(monkeypatch, BEFORE_HF168)
    absent.remove(study.exp.ROOT / _key(name))
    with pytest.raises(Invalid, match="hf6_raw"):
        study._source()


def test_hf168_rejects_missing_linked_dangling_or_edited_leaves(scoped_tree, tmp_path):
    # Exercise the actual directory listings and pin checks for all 19 files,
    # including late_window (quiet_context) and the three arbiter test parents.
    for name in JOINT:
        path = tmp_path / _key(name)
        saved = path.rename(tmp_path / "saved")
        with pytest.raises(Invalid, match="^hf6_raw$"):
            study._source()
        for target in (saved, tmp_path / "absent"):
            path.symlink_to(target)
            assert path.is_symlink() and path.exists() == (target == saved)
            with pytest.raises(Invalid, match="^hf6_raw$"):
                study._source()
            path.unlink()
        path.write_bytes(saved.read_bytes() + b"\n")
        with pytest.raises(Invalid, match="^hf6_raw$"):
            study._source()
        saved.replace(path)
        assert study._source()["hf6"] == scoped_tree


@pytest.mark.parametrize(
    "ref,overlay,name",
    [
        *((HF160, BEFORE_HF168, name) for name in NEW_ROOTS),
        *((LP180, BEFORE_LP203, name) for name in EDGE),
        (LP203, BEFORE_HF287, SOFT_TEST),
        *((HF287, BEFORE_AM1, name) for name in (*AMBIENT, AMBIENT_DIR)),
    ],
)
def test_absent_branches_reject_even_dangling_links(
    scoped_tree, tmp_path, monkeypatch, ref, overlay, name
):
    path = tmp_path / _key(name)
    directory = path.is_dir()
    saved = path.rename(tmp_path / "saved")
    _view(monkeypatch, overlay)
    prior = study._source()["hf6"]
    assert _full_signature(prior) == GIT_INVENTORIES[ref]
    for target in (saved, tmp_path / "absent"):
        path.symlink_to(target, target_is_directory=directory)
        # Prove that the simulated omission doesn't swallow the actual link.
        assert path.is_symlink() and path in path.parent.iterdir()
        assert path.exists() == (target == saved)
        with pytest.raises(Invalid, match="^hf6_raw$"):
            study._source()
        path.unlink()
        assert study._source()["hf6"] == prior


@pytest.mark.parametrize(
    "ref,overlay",
    [
        (HF160, BEFORE_HF168),
        (HF168, BEFORE_LP180),
        (LP180, BEFORE_LP203),
        (LP203, BEFORE_HF287),
        (HF287, BEFORE_AM1),
        (AM1, BEFORE_HF466),
        (HF466, BEFORE_AF517),
        (AF517, clocks.BEFORE),
        (HF1057, follow.BEFORE),
        (FOLLOW, {}),
    ],
)
def test_joint_ancestors_cannot_redirect_source_reads(
    live_tree, tmp_path, monkeypatch, ref, overlay
):
    _view(monkeypatch, overlay)
    before = study._source()["hf6"]
    assert _full_signature(before) == GIT_INVENTORIES[ref]
    base = tmp_path / NATIVE
    digest = study.exp.digest
    reads = []

    def observe(path):
        reads.append(path)
        return digest(path)

    def observe_hf5():
        # Record the runner path that HF5 would digest, without opening it.
        reads.append(base.parent / "tests/voice_lab.rs")
        return {}

    monkeypatch.setattr(study.exp, "digest", observe)
    monkeypatch.setattr(hf, "_source", observe_hf5)
    common = (
        "runtime",
        "signal_watchdog",
        HANDOFF_DIR,
        *QUIET_DIRS,
        "arbiter",
        "arbiter/tests",
        CLOSING,
        TRIGGER,
    )
    branches = (
        common
        if ref == HF160
        else (*common, *(n for n in JOINT_DIRS if n not in common))
    )
    for folder in (
        base.parent.parent,
        base.parent,
        base,
        *(base / n for n in branches),
    ):
        saved = folder.rename(tmp_path / "saved")
        for target in (saved, tmp_path / "absent"):
            folder.symlink_to(target, target_is_directory=True)
            reads.clear()
            with pytest.raises(Invalid, match="^hf6_raw$"):
                study._source()
            assert not any(path.is_relative_to(folder) for path in reads), folder
            if folder == base / "runtime":
                # Exercise both guards independently of the earlier rejection.
                for bind in (study._bind_handoff, study._bind_quiet):
                    with pytest.raises(Invalid, match="^hf6_raw$"):
                        bind(base, before.copy())
            folder.unlink()
        saved.rename(folder)
        assert study._source()["hf6"] == before


@pytest.mark.parametrize(
    "ref,overlay",
    [
        (LP180, BEFORE_LP203),
        (LP203, BEFORE_HF287),
        (HF287, BEFORE_AM1),
        (AM1, BEFORE_HF466),
        (HF466, BEFORE_AF517),
        (AF517, clocks.BEFORE),
        (HF1057, follow.BEFORE),
        (FOLLOW, {}),
    ],
)
def test_room_pipeline_fixtures_are_outside_the_hf6_inventory(
    live_tree, tmp_path, monkeypatch, ref, overlay
):
    _view(monkeypatch, overlay)
    before = study._source()["hf6"]
    assert _full_signature(before) == GIT_INVENTORIES[ref]
    tests = tmp_path / "crates/nexa-audiod/tests/room_pipeline/channels"
    (tests / "quiet_context").mkdir(parents=True)
    (tests / "quiet_context.rs").write_bytes(b"mod after_delivery;")
    (tests / "quiet_context/after_delivery.rs").write_bytes(b"// synthetic")
    (tests / "quiet_context/edge.rs").write_bytes(b"// synthetic")
    assert study._source()["hf6"] == before


def test_joint_allows_unrelated_arbiter_test_siblings(scoped_tree, tmp_path):
    # Only the selected test parents and their branches belong to this pin.
    tests = tmp_path / _key("arbiter/tests")
    (tests / "arrival.rs").write_bytes(b"mod multipeer;")
    (tests / "arrival").mkdir()
    (tests / "arrival/multipeer.rs").touch()
    assert study._source()["hf6"] == scoped_tree


def test_joint_scope_closes_each_directory_and_rejects_inversions(
    scoped_tree, tmp_path
):
    saved = tmp_path / "saved"
    for name in JOINT_DIRS:
        folder = tmp_path / _key(name)
        extra = folder / "extra.rs"
        extra.touch()
        with pytest.raises(Invalid, match="hf6_raw"):
            study._source()
        extra.unlink()
        folder.rename(saved)
        folder.symlink_to(saved, target_is_directory=True)
        with pytest.raises(Invalid, match="hf6_raw"):
            study._source()
        folder.unlink()
        saved.rename(folder)
    for left, right in (
        ("runtime.rs", "arbiter.rs"),
        (LATE, CONTINUITY + "/tests/fallback.rs"),
        (CLOSING + ".rs", TRIGGER + ".rs"),
        (CLOSING + "/ar163.rs", ORIGIN + "/veto/supersede/retired.rs"),
    ):
        first, second = (tmp_path / _key(name) for name in (left, right))
        first.rename(saved)
        second.rename(first)
        saved.rename(second)
        with pytest.raises(Invalid, match="hf6_raw"):
            study._source()
        first.rename(saved)
        second.rename(first)
        saved.rename(second)
    assert study._source()["hf6"] == scoped_tree


# Undo only the hunks changed in AF517, bottom to top. Both complete
# inventories are checked independently, without Git or a digest stub.
_RECEIPT_HUNKS = {
    "runtime.rs": (
        (3615, 12, b""),
        (2702, 15, b"        tails.frame(speech, rms, speaking);\n"),
    ),
    "grpc.rs": ((1186, 11, b""),),
    TURN_WIRE[0]: ((363, 6, b""), (27, 9, b"")),
    "command_tail.rs": (
        (361, 1, b""),
        (317, 1, b""),
        (
            300,
            16,
            b"            room.entries\n                .retain_mut(|entry| entry.observe(now, voiced, rms == 0.0));\n",
        ),
        (296, 1, b""),
        (282, 12, b""),
        (263, 1, b""),
        (142, 41, b""),
        (31, 1, b""),
    ),
}


def _before_receipt(name, raw):
    lines = raw.splitlines(keepends=True)
    for start, count, previous in _RECEIPT_HUNKS[name]:
        lines[start - 1 : start - 1 + count] = [previous]
    restored = b"".join(lines)
    assert sha(restored) == BEFORE_AF517[name]
    return restored


def _before_lab(name, raw):
    # Reverse only additions in 63e27058..49891340, bottom up.
    hunks = {
        "runtime.rs": (
            (2733, 15),
            (2730, 2),
            (2329, 2),
            (639, 9),
            (622, 2),
            (583, 2),
            (58, 2),
            (39, 2),
        ),
        "arbiter.rs": ((1890, 1), (1495, 4), (1121, 14), (817, 2)),
        SOFT_PARENT: ((10, 1),),
    }
    lines = raw.splitlines(keepends=True)
    for first, count in hunks[name]:
        del lines[first - 1 : first - 1 + count]
    previous = b"".join(lines)
    pins = BEFORE_HF466 | {
        SOFT_PARENT: "f349e1181831d6fb4f9b66f5351b83aff952c84c029a0875a6eb9206f20f1d0c"
    }
    assert sha(previous) == pins[name]
    return previous


def _before_ambient_runtime(raw):
    # Restore only the AM1 hunks before replaying the older physical trees.
    assert sha(raw) == AM1_RUNTIME
    lines = raw.splitlines(keepends=True)
    for first, count, original in (
        (
            3643,
            9,
            b"            match service.publish_for_demand(Some(generation), utterance, None, None) {\n",
        ),
        (3614, 3, b""),
        (3612, 1, b""),
        (3599, 7, b""),
        (3565, 7, b""),
        (
            3549,
            15,
            b"        let Some(kind) = kind else { continue };\n"
            b"        let voiced = (0.5..=1.0).contains(&speech) && rms >= noise.floor() * 1.8;\n",
        ),
        (2713, 1, b"                permit.finish_observation(\n"),
        (2705, 6, b""),
        (2494, 1, b""),
        (2425, 1, b""),
        (2366, 1, b""),
        (1086, 15, b""),
    ):
        lines[first - 1 : first - 1 + count] = [original]
    previous = b"".join(lines)
    assert sha(previous) == LP180_FILES["runtime.rs"]
    return previous


def _before_receipt_horizon(raw):
    # Invert git diff -U0 d6b40578 8831af4c -- runtime.rs on the copy only.
    # Pin both ends so the line offsets apply to exactly one source blob.
    assert sha(raw) == LP180_FILES["runtime.rs"]
    lines = raw.splitlines(keepends=True)
    for first, count, original in (
        (
            5233,
            6,
            b"            let tail = delivered.consume_before(25, &mut history, &mut guard);\n",
        ),
        (
            5199,
            6,
            b"            delivered.consume_before(100, &mut history, &mut guard);\n",
        ),
        (5147, 36, b""),
        (3208, 1, b""),
        (
            3143,
            8,
            b"            let disputed =\n"
            b"                delivered.consume_before(ambient_clock.frame, &mut preroll, &mut prefix_guard);\n",
        ),
        (2749, 1, b"                && delivered.0.load(Ordering::Acquire) == 0\n"),
        (2346, 1, b""),
        (2269, 1, b"        guard.retire_secondary(newer)\n"),
        (
            2267,
            1,
            b"        let newer =\n"
            b"            usize::try_from(frame.saturating_sub(through).saturating_sub(1)).unwrap_or(usize::MAX);\n",
        ),
        (2262, 1, b"            return PrefixGuard::default();\n"),
        (2260, 1, b""),
        (2257, 2, b"    ) -> PrefixGuard {\n"),
        (2244, 8, b""),
        (2226, 17, b""),
    ):
        lines[first - 1 : first - 1 + count] = [original]
    previous = b"".join(lines)
    assert sha(previous) == HF168_RUNTIME
    return previous


def test_lp138_rejects_changed_missing_extra_or_linked_files_on_disk(
    monkeypatch, tmp_path, scoped_tree
):
    runtime = tmp_path / _key("runtime.rs")
    latest = runtime.read_bytes()
    current = _before_receipt_horizon(
        _before_ambient_runtime(
            _before_lab("runtime.rs", _before_receipt("runtime.rs", latest))
        )
    )
    runtime.write_bytes(current)
    with pytest.raises(Invalid, match="^hf6_raw$"):
        study._source()
    with monkeypatch.context() as history:
        pins, _ = _view(history, BEFORE_LP180)
        del pins[runtime]
        assert _full_signature(study._source()["hf6"]) == GIT_INVENTORIES[HF168]

    # Invert the two independent API changes, checking the byte identity
    # of both Git parents of d6b40578 and their common HF160 runtime.
    def without_arbitration(raw):
        return (
            raw.replace(
                b"decision, reserve, source, rival_cut", b"decision, reserve, source"
            )
            .replace(
                b"claim.finish_recording(final_rms, frame_time.with_prefix_cut(cut),",
                b"claim.finish_capture(final_rms, frame_time,",
            )
            .replace(
                b"frame_time\n                    .with_preroll(prefix_at)\n                    .with_prefix_cut(recording.clipped_prefix()),",
                b"frame_time.with_preroll(prefix_at),",
            )
        )

    start = current.index(b"                        // A discarded microphone")
    stop = current.index(b"                        service.record_wake", start)
    lp_only = without_arbitration(current[:start] + current[stop:])
    assert (
        sha(lp_only)
        == "9612e87b6e5bf32c4b30dc02ef27c1ccb570f6a48879f8103954adba9a104da1"
    )

    def without_late_context(raw):
        return (
            raw.replace(
                b"matches!(kept, WAKE_PREROLL_FRAMES | WAKE_HISTORY_FRAMES)",
                b"kept == WAKE_PREROLL_FRAMES",
            )
            .replace(
                b"history.prepare_for(\n                        kept,",
                b"history.prepare(",
            )
            .replace(
                b"(prefix_guard, disputed),",
                b"prefix_guard,\n                        disputed,",
            )
        )

    ar_only = without_late_context(current)
    assert (
        sha(ar_only)
        == "3aec88618f4dc703c1193b8724b9ee666a143c2b0bafec6185e808dac4147808"
    )
    previous = without_late_context(lp_only)
    assert sha(previous) == HF160_RUNTIME
    for partial in (lp_only, ar_only, previous):
        runtime.write_bytes(partial)
        with pytest.raises(Invalid, match="hf6_raw"):
            study._source()
    with monkeypatch.context() as history:
        pins, _ = _view(history, BEFORE_HF168)
        del pins[runtime]
        assert _full_signature(study._source()["hf6"]) == GIT_INVENTORIES[HF160]
        _check_playback_ancestors(history, runtime, previous)

    runtime.write_bytes(latest + b"\n")
    with pytest.raises(Invalid, match="hf6_raw"):
        study._source()
    runtime.write_bytes(latest)
    rise = tmp_path / _key(RISE)
    saved = tmp_path / "saved.rs"
    rise.rename(saved)
    with pytest.raises(Invalid, match="hf6_raw"):
        study._source()
    rise.symlink_to(saved)
    with pytest.raises(Invalid, match="hf6_raw"):
        study._source()
    rise.unlink()
    rise.write_bytes(saved.read_bytes() + b"\n")
    with pytest.raises(Invalid, match="hf6_raw"):
        study._source()
    saved.replace(rise)
    assert study._source()["hf6"] == scoped_tree
    (rise.parent / "extra.rs").touch()
    with pytest.raises(Invalid, match="hf6_raw"):
        study._source()


def _check_playback_ancestors(monkeypatch, runtime, current):
    assert sha(current) == HF160_RUNTIME

    # Undo the three playback hunks in the physical copy, including its tests.
    # Check the original LP150 bytes before replaying its own predecessor.
    def replace_hunk(raw, start, stop, before=b""):
        first = raw.index(start)
        return raw[:first] + before + raw[raw.index(stop, first) :]

    lp150 = replace_hunk(
        current,
        b"        self.join_pause(self.consecutive);",
        b"            self.paused.append(&mut self.frames);",
        b"        if self.stopped_at.is_some() && self.paused.len() + self.consecutive == 4 {\n",
    )
    lp150 = replace_hunk(
        lp150,
        b"            if current.is_none() {\n                if wake {",
        b"            }\n        } else {\n            interrupted.track(None, false, now);",
        b"            if current.is_none() && !wake {\n"
        b"                interrupted.observe(frame, origin, rms, evidence);\n",
    )
    lp150 = replace_hunk(
        lp150,
        b"    fn coincident_wake_needs_three_voices",
        b"    fn interruption_audio_cannot_outlive_its_sample_clock",
    )
    assert sha(lp150) == LP150_RUNTIME
    runtime.write_bytes(lp150)
    assert _full_signature(study._source()["hf6"]) == GIT_INVENTORIES[LP150]
    # Reverse the exact LP150 edit. HF144's runtime alone with the new
    # module and rise test is the unapproved intermediate tree 11aacb3f.
    earlier = lp150.replace(
        b"            // A pending secondary score owns no samples or claim. A\n"
        b"            // primary crossing cancels that timer below, before prepare.\n"
        b"            // Only a provisional recording, a submission or an actual\n"
        b"            // delivery can compete for this audio. Keep all three fences.\n",
        b"",
    ).replace(
        b"                && standby.is_none()\n"
        b"                && delivered.0.load",
        b"                && standby.is_none()\n"
        b"                && secondary.pending.is_none()\n"
        b"                && delivered.0.load",
    )
    assert sha(earlier) == HF144_RUNTIME
    runtime.write_bytes(earlier)
    with pytest.raises(Invalid, match="hf6_raw"):
        study._source()
    # Pin the two historical companions, but read both runtimes from disk.
    with monkeypatch.context() as history:
        pins, _ = _view(history, BEFORE_LP150)
        del pins[runtime]
        assert _full_signature(study._source()["hf6"]) == GIT_INVENTORIES[HF144]
        old = earlier.replace(
            b"The daemon and the matching journey opt in explicitly.",
            b"The experiment is opt-in. The daemon does not enable it.",
        )
        assert sha(old) == LP131_RUNTIME
        runtime.write_bytes(old)
        assert _full_signature(study._source()["hf6"]) == GIT_INVENTORIES[LP138]


def _permutation_view(patch, overlay):
    """Only synthetic pins vary within one exhaustive permutation matrix."""
    from functools import cache

    # Cache the disk digest *under* _view, never its mutable pin lookup.
    patch.setattr(study.exp, "digest", cache(study.exp.digest))
    pins, _ = _view(patch, overlay)
    for name in ("exists", "is_file", "is_dir", "is_symlink"):
        patch.setattr(Path, name, cache(getattr(Path, name)))

    listing = Path.iterdir

    @cache
    def children(path):
        return tuple(listing(path))

    patch.setattr(Path, "iterdir", lambda path: iter(children(path)))
    return pins


@pytest.mark.parametrize(
    "overlay",
    (
        BEFORE_LP138,
        BEFORE_HF144,
        BEFORE_LP150,
        BEFORE_HF160,
        BEFORE_HF168,
        BEFORE_LP180,
        BEFORE_LP203,
        BEFORE_HF287,
        BEFORE_AM1,
        BEFORE_HF466,
        BEFORE_AF517,
        clocks.BEFORE,
        follow.BEFORE,
        {},
    ),
    ids=(
        "lp134",
        "lp138",
        "hf144",
        "lp150",
        "hf160",
        "hf168",
        "lp180",
        "lp203",
        "hf287",
        "am1",
        "hf466",
        "af517",
        "hf1057",
        "follow",
    ),
)
def test_lp131_rejects_permuted_modules(monkeypatch, overlay):
    from math import factorial

    monkeypatch.setattr(hf, "_source", dict)
    ref, files = _LAYOUTS[frozenset(overlay.items())]
    modules = QUIET_MODULES if overlay == BEFORE_LP138 else (*QUIET_MODULES, RISE)
    modules = (*modules, *(name for name in (LATE, *EDGE) if name in files))
    paths = tuple(study.exp.ROOT / _key(name) for name in modules)

    def uncached():
        with monkeypatch.context() as direct:
            _view(direct, overlay)
            return study._source()["hf6"]

    original = uncached()
    assert _full_signature(original) == GIT_INVENTORIES[ref]
    with monkeypatch.context() as view:
        pins = _permutation_view(view, overlay)
        digests = tuple(map(study.exp.digest, paths))
        assert len(set(digests)) == len(paths)
        assert study._source()["hf6"] == original
        # Keep the seven-module permutations and swap the new leaf with each
        # companion separately, avoiding a factorial increase for each new leaf.
        if SOFT_TEST in files:
            soft = study.exp.ROOT / _key(SOFT_TEST)
            for path, pin in zip(paths, digests, strict=True):
                with monkeypatch.context() as patch:
                    patch.setitem(pins, path, study.exp.digest(soft))
                    patch.setitem(pins, soft, pin)
                    with pytest.raises(Invalid, match="^hf6_raw$"):
                        study._source()
        rejected = 0
        for order in permutations(digests):
            if order != digests:
                pins.update(zip(paths, order, strict=True))
                with pytest.raises(Invalid, match="^hf6_raw$"):
                    study._source()
                rejected += 1
        assert rejected == factorial(len(paths)) - 1
        pins.update(zip(paths, digests, strict=True))
        assert study._source()["hf6"] == original
    assert uncached() == original


@pytest.mark.parametrize("name", QUIET_DIRS)
@pytest.mark.parametrize("mutation", ("extra", "link", "missing"))
@pytest.mark.parametrize(
    "overlay",
    (
        BEFORE_LP138,
        BEFORE_HF144,
        BEFORE_LP150,
        BEFORE_HF160,
        BEFORE_HF168,
        BEFORE_LP180,
        BEFORE_LP203,
        BEFORE_HF287,
        BEFORE_AM1,
        BEFORE_HF466,
        BEFORE_AF517,
        clocks.BEFORE,
        follow.BEFORE,
        {},
    ),
    ids=(
        "lp134",
        "lp138",
        "hf144",
        "lp150",
        "hf160",
        "hf168",
        "lp180",
        "lp203",
        "hf287",
        "am1",
        "hf466",
        "af517",
        "hf1057",
        "follow",
    ),
)
def test_lp131_requires_closed_module_tree(monkeypatch, name, mutation, overlay):
    monkeypatch.setattr(hf, "_source", dict)
    _view(monkeypatch, overlay)
    folder = study.exp.ROOT / _key(name)
    if mutation == "extra":
        original = Path.iterdir
        monkeypatch.setattr(
            Path,
            "iterdir",
            lambda p: iter([*original(p), p / "extra.rs"])
            if p == folder
            else original(p),
        )
    else:
        method = "is_symlink" if mutation == "link" else "is_dir"
        original = getattr(Path, method)
        monkeypatch.setattr(
            Path, method, lambda p: mutation == "link" if p == folder else original(p)
        )
    with pytest.raises(Invalid, match="hf6_raw"):
        study._source()


@pytest.mark.parametrize("name", (QUIET_MODULES[0], QUIET_DIRS[0]))
@pytest.mark.parametrize(
    "ref,overlay",
    [
        (ref, overlay)
        for ref, overlay, files in _references()
        if QUIET_MODULES[0] not in files
    ],
)
def test_earlier_trees_cannot_retain_lp131_sources(monkeypatch, name, ref, overlay):
    monkeypatch.setattr(hf, "_source", dict)
    _, absent = _view(monkeypatch, overlay)
    absent.remove(study.exp.ROOT / _key(name))
    with pytest.raises(Invalid, match="hf6_raw"):
        study._source()


def test_cap_and_margin_match_independent_git_inventories(monkeypatch):
    monkeypatch.setattr(hf, "_source", dict)
    for ref, signature in (
        (
            "a0f2d274",
            "dc5c25e1ac0c14f77d78f9e4a11f30a093953044cdc5a3eb5c1c49dce43ebacf",
        ),
        (
            "090db91b",
            "088e6b19db77b158441a41444d0d6645ed1053910374a5d7c74fcb32236b9e23",
        ),
        (
            "27786c1b",
            "fa162b3ed5d7f40e80449641cc183d286e5f2755c6911e4ed06ac8f6474537f0",
        ),
        *GIT_INVENTORIES.items(),
    ):
        overlay, extra = next(
            (pins, paths) for name, pins, paths in _references() if name == ref
        )
        with monkeypatch.context() as view:
            _view(view, overlay)
            info = study._source()["hf6"]
        inventory = {
            _key(name): info[_key(name)] for name in (*CORE, *extra, *HF5_DOCUMENTS)
        }
        assert sha(encode(inventory)) == signature


@pytest.mark.parametrize(
    "current,earlier",
    [
        ("63c5fcc7", "55ce9ca6"),
        ("539596fa", "63c5fcc7"),
        (HF135_LP, "539596fa"),
        (LP138, HF135_LP),
        (HF144, LP138),
        (LP150, HF144),
        (HF160, LP150),
        (HF168, HF160),
        (LP180, HF168),
        (LP203, LP180),
        (HF287, LP203),
        (AM1, HF287),
        (HF466, AM1),
        (AF517, HF466),
        (HF1057, AF517),
        (FOLLOW, HF1057),
    ],
)
def test_cli_with_doubles_reuse_and_verified_without_engine(
    request, monkeypatch, capsys, current, earlier
):
    root = request.getfixturevalue("bank")
    _extend(root, monkeypatch)
    views = {ref: overlay for ref, overlay, _ in _references()}
    _view(monkeypatch, views[current])
    prior_overlay = views[earlier]
    calls = Counter()

    def synthetic(_, pcm):
        calls[sha(pcm.tobytes())] += 1
        values = np.zeros(25, dtype="<f4")
        if np.max(pcm) > 100:
            values[:3] = 0.5
        return values

    monkeypatch.setattr(hf, "_engine", lambda _: (object(), study.ORT))
    monkeypatch.setattr(hf, "peaks", synthetic)
    out = root / "hf6-phase-fixture"
    args = [str(root), str(out)]
    assert study.main(args) == 0
    seal = capsys.readouterr().out.strip()
    body = (out / "report.json").read_bytes()
    report = parse(body)
    assert seal == sha(body) and b"private-marker" not in body
    assert set(calls.values()) == {1} and len(calls) == report["cost"]["unique_windows"]
    assert report["cost"]["calls"] == 62 * len(calls)
    assert report["spoken"]["total"]["events"] == 72 * sum(n + 12 for n in ev.LENGTHS)
    target = report["whole_requests"]
    assert target["total"] == report["spoken"]["by_cohort"]["whole_requests_75"]
    assert target["total"]["events"] == 24 * sum(n - 12 for n in ev.LENGTHS if n >= 75)
    assert set(target["by_content"]) == {"on", "off"}
    assert report["boundaries"]["total"]["events"] == 4 * 72
    assert report["controls"]["total"]["events"] == 40 * len(ev.LENGTHS)
    assert "new_speech_free_exposure" in report["blockers"]
    for n in ev.LENGTHS:
        summary = report["spoken"]["by_n"][str(n)]
        m = summary["events"]
        assert summary["hf5"]["opportunities"] == m * max(n // 25 - 2, 0)
        assert summary["dense"]["opportunities"] == m * (
            n // 25 + int(n >= 25 and n % 25 != 0)
        )
        assert summary["lost"] == 0
    # Produce a second receipt with the same synthetic input and peaks.
    # Only the inputs changed in the respective Git revision may differ.
    previous = root / "hf6-phase-previous"
    prior_args = [str(root), str(previous)]
    with monkeypatch.context() as prior:
        _view(prior, prior_overlay)
        assert study.main(prior_args) == 0
        prior_seal = capsys.readouterr().out.strip()
    prior_body = (previous / "report.json").read_bytes()
    assert seal != prior_seal == sha(prior_body)
    assert (previous / "peaks.f32le").read_bytes() == (out / "peaks.f32le").read_bytes()
    inventory = report["source"]["hf6"]
    assert _full_signature(inventory) == GIT_INVENTORIES[current]
    if current == HF135_LP:
        for name in QUIET_MODULES:
            del inventory[_key(name)]
    if current == FOLLOW:
        del inventory[_key(follow.MODULE)]
        inventory[_key("runtime.rs")] = HF1057_RUNTIME
    elif current == HF1057:
        inventory.update({_key(name): pin for name, pin in clocks.BEFORE.items()})
    elif current == AF517:
        inventory.update({_key(name): pin for name, pin in BEFORE_AF517.items()})
    elif current == HF466:
        for name in LAB_ONLY:
            del inventory[_key(name)]
        inventory.update({_key(name): pin for name, pin in BEFORE_HF466.items()})
    elif current == AM1:
        for name in AMBIENT:
            del inventory[_key(name)]
        inventory.update({_key(name): pin for name, pin in BEFORE_AM1.items()})
    elif current == HF287:
        del inventory[_key(SOFT_TEST)]
        inventory.update({_key(name): pin for name, pin in BEFORE_HF287.items()})
    elif current == LP203:
        for name in EDGE:
            del inventory[_key(name)]
        inventory.update({_key(name): pin for name, pin in BEFORE_LP203.items()})
    elif current == LP180:
        inventory.update({_key(name): pin for name, pin in BEFORE_LP180.items()})
    elif current == HF168:
        for name in JOINT:
            del inventory[_key(name)]
        inventory.update({_key(name): pin for name, pin in BEFORE_HF168.items()})
    elif current == LP138:
        del inventory[_key(RISE)]
        inventory.update({_key(name): pin for name, pin in BEFORE_LP138.items()})
    elif current == LP150:
        inventory.update({_key(name): pin for name, pin in BEFORE_LP150.items()})
    elif current == "539596fa":
        del inventory[_key(HF128)]
        inventory[_key(HANDOFF)] = BEFORE_HF135[HANDOFF]
    else:
        inventory[_key("runtime.rs")] = prior_overlay["runtime.rs"]
    assert _full_signature(inventory) == GIT_INVENTORIES[earlier]
    assert prior_body == encode(report)

    monkeypatch.setattr(hf, "_engine", lambda *_: pytest.fail("unexpected model load"))
    monkeypatch.setattr(hf, "peaks", lambda *_: pytest.fail("unexpected inference"))
    verify = [*args, "--verify", seal]
    prior_verify = [*prior_args, "--verify", prior_seal]
    assert study.main(verify) == 0
    assert capsys.readouterr().out == seal + "\n"
    assert study.main(prior_verify) == 2
    assert capsys.readouterr().out == "HF6-S rejected hf6_replay\n"
    with monkeypatch.context() as prior:
        _view(prior, prior_overlay)
        assert study.main(prior_verify) == 0
        assert capsys.readouterr().out == prior_seal + "\n"
        assert study.main(verify) == 2
        assert capsys.readouterr().out == "HF6-S rejected hf6_replay\n"
    # Even identical inputs, peaks and Git labels cannot transfer a report
    # to any prior inventory, even with the same Spanish wire.
    revisions = list(views)
    for ref in revisions[revisions.index("090db91b") : revisions.index(earlier)]:
        overlay = views[ref]
        with monkeypatch.context() as prior:
            _view(prior, overlay)
            with pytest.raises(Invalid, match="hf6_replay"):
                study.run(root, out, seal)
    assert study.main(args) == 2
    assert study.main([*args, "--verify", "a" * 64]) == 2
    assert study.main([*args, "--verify", ""]) == 2
    extra = out / "extra"
    extra.write_bytes(b"foreign")
    with pytest.raises(Invalid, match="hf6_output"):
        study.run(root, out, seal)
    extra.unlink()
    path = out / "peaks.f32le"
    original = path.read_bytes()
    path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    assert study.main([*args, "--verify", seal]) == 2
    path.write_bytes(original)
    (root / "tune/tune-1-000-0.wav").write_bytes(b"invalid")
    with pytest.raises(Invalid, match="ep_wav"):
        study.run(root, out, seal)


def test_cli_phase_windows_and_weights_match_scalar_and_event_oracles():
    # Exactly representable half-integers straddle both clipping boundaries.
    # An uneven final block also exercises windows spanning two blocks.
    values = [-65539, -65535, -3, -1, 0, 1, 3, 65533, 65535, 65539]
    src = np.resize(np.array(values, dtype="<f4") / 131072.0, hf.N + 3)
    gain, onset = 65536.0, 1600
    expected = np.array(
        [max(-32768, min(32767, round(float(x) * gain))) for x in src], "<i2"
    )

    class Window:
        def observe(self, index, delta, pcm, padded=False):
            assert pcm.dtype == np.dtype("<i2") and pcm.shape == (hf.N,)
            return index, delta, pcm, padded

    lookup = study._voice(Window(), 3, src, onset, gain)
    n, end = hf.N, len(src)
    for stop in (-1, 0, 1, n - 1, n, n + 1, end, end + 1, end + n - 1, end + n):
        index, delta, pcm, pad = lookup(stop - onset)
        assert (index, delta, pad) == (3, stop - onset, not n <= stop <= end)
        window = np.zeros(n, "<i2")
        a, b = max(0, stop - n), min(stop, end)
        if a < b:
            window[a + n - stop : b + n - stop] = expected[a:b]
        assert pcm.tobytes() == window.tobytes()
    wrap = study._control(Window(), 4, expected[:n])
    for shift in (-n - 1, -1, 0, 1, n, n + 1):
        assert (
            wrap(shift)[2].tobytes() == expected[(np.arange(n) + shift) % n].tobytes()
        )

    # A single nonzero sample must still get its own cold verification.
    pool = study.Pool(prior=bytes(2 * study.STRIDE))
    pins = []
    for i, last in enumerate((0, -1, 0)):
        window = np.zeros(n, "<i2")
        window[-1] = last
        pins.append(sha(window.tobytes()))
        assert pool.observe(0, i, window, True).silent is (last == 0)
    assert list(pool.entries) == pins[:2]
    assert pool.receipt(3)["reused"] == 1

    direct, grouped = ev.Table(), study._Strata()
    observations = (ev.Check(True), ev.Check(False, True, True), ev.Check(None))
    for voice in (0, 1, 1):
        for length in ev.LENGTHS:
            for start, axes in ev.placements(length, end):
                tally = ev.classify(length, start, end, lambda d: observations[d % 3])
                direct.add(tally, voice=voice, n=length, **axes)
                grouped.add(tally, voice=voice, n=length, **axes)
    assert encode(grouped.report()) == encode(direct.report())


def _pool_state(pool):
    return tuple(pool.entries.items()), bytes(pool.scores), pool.trace.digest()


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("last", [0, -1])
def test_s16_pool_rejects_malformed_windows_without_touching_any_index(replay, last):
    session = Cold()
    pool = (
        study.Pool(prior=bytes(study.STRIDE)) if replay else study.Pool(session=session)
    )
    pcm = np.zeros(hf.N, "<i2")
    pcm[-1] = last
    pcm.flags.writeable = False
    pool.observe(0, -1, pcm)
    before = _pool_state(pool), session.count
    # Each alias has the exact bytes of an existing entry. A cache hit
    # must still check the layout, even when cold inference is bypassed.
    aliases = (
        pcm.reshape(1, hf.N),
        pcm.reshape(-1, 2),
        pcm.view("<u2"),
        pcm.view(">i2"),
        pcm.view("<f2"),
        pcm.view("<i4"),
    )
    assert all(alias.tobytes() == pcm.tobytes() for alias in aliases)
    for bad in (*aliases, pcm[:-1], np.zeros(hf.N + 1, "<i2"), memoryview(pcm), None):
        with pytest.raises(Invalid, match="^hf6_s16$"):
            pool.observe(1, 9, bad, padded=True)
        assert (_pool_state(pool), session.count) == before
        with pytest.raises(Invalid, match="^hf6_s16$"):
            study._control(pool, 2, bad)(0)
        assert (_pool_state(pool), session.count) == before
    assert pool.observe(1, 9, pcm, padded=True).silent is (last == 0)
    assert pool.receipt(2)["reused"] == 1


def test_s16_pool_lookup_binds_each_position_independently_of_padding():
    from hashlib import sha256

    # Construct the wire and its expected digest independently of the HF6
    # encoding helpers, including signed offsets and little-endian S16 rails.
    quiet = bytes(2 * hf.N)
    voice = b"\x00\x80" + quiet[2:-2] + b"\xff\x7f"
    scores = bytes(hf.FRAMES * 4) + b"\x00\x00\x00\x3f" * 3 + bytes(4 * (hf.FRAMES - 3))
    pool = study.Pool(prior=scores)
    events = [
        (5, -33_000, quiet, True),
        (8, 129, voice, False),
        (5, -32_000, quiet, False),
        (8, 0, voice, True),
        (10, 129, voice, False),
        (11, 0, quiet, True),
    ]
    trace = sha256()
    for wave, delta, raw, padded in events:
        pcm = np.frombuffer(raw, dtype="<i2")
        observed = pool.observe(wave, delta, pcm, padded)
        assert observed == ev.Check(raw == voice, padded, raw == quiet)
        trace.update(wave.to_bytes(4, "little"))
        trace.update(delta.to_bytes(8, "little", signed=True))
        trace.update(sha256(raw).digest())
    order = "".join(sha256(raw).hexdigest() + "\n" for raw in (quiet, voice))
    assert pool.receipt(len(events)) == dict(
        unique_windows=2,
        calls=2 * (hf.N // hf.BLOCK),
        reused=4,
        windows_in_both_runs=6,
        pcm_order=sha256(order.encode("ascii")).hexdigest(),
        lookup=trace.hexdigest(),
        peaks=sha256(scores).hexdigest(),
    )


@pytest.mark.parametrize(
    "second,reason",
    [
        (bytes(study.STRIDE - 1), "hf6_missing"),
        (bytes(study.STRIDE - 4) + b"\0\0\xc0\x7f", "hf6_scores"),
    ],
    ids=("short", "nan"),
)
def test_s16_invalid_second_prior_cannot_extend_the_lookup(second, reason):
    pool = study.Pool(prior=bytes(study.STRIDE) + second)
    pcm = np.zeros(hf.N, "<i2")
    pool.observe(1, 0, pcm)
    pool.observe(2, -1, pcm, padded=True)
    before = _pool_state(pool)
    pcm[-1] = 1
    with pytest.raises(Invalid, match=f"^{reason}$"):
        pool.observe(3, 1, pcm)
    assert _pool_state(pool) == before


@pytest.mark.parametrize("extra", [1, study.STRIDE])
def test_s16_reuse_does_not_consume_excess_prior(extra):
    pool = study.Pool(prior=bytes(study.STRIDE + extra))
    pcm = np.zeros(hf.N, "<i2")
    pool.observe(1, -10, pcm, padded=True)
    pool.observe(1, 0, pcm)
    before = _pool_state(pool)
    with pytest.raises(Invalid, match="^hf6_unused$"):
        pool.receipt(2)
    assert _pool_state(pool) == before


@pytest.mark.parametrize("ref", ["d4f916d7", HF160, AM1, AF517, HF1057])
def test_historical_producers_reject_a_stray_follow_up(monkeypatch, tmp_path, ref):
    current = follow.copy_tree(monkeypatch, tmp_path)
    module = tmp_path / _key(follow.MODULE)
    overlay = next(pins for code, pins, _ in _references() if code == ref)
    with monkeypatch.context() as view:
        _, absent = _view(view, overlay)
        before = study._source()["hf6"]
        assert _key(follow.MODULE) not in before
        absent.remove(module)
        with pytest.raises(Invalid, match="^hf6_raw$"):
            study._source()
        real = module.rename(tmp_path / "retained")
        for target in (tmp_path / "missing", real):
            module.symlink_to(target)
            with pytest.raises(Invalid, match="^hf6_raw$"):
                study._source()
            module.unlink()
        assert study._source()["hf6"] == before
        real.replace(module)
    assert study._source()["hf6"] == current
