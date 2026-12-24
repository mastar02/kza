"""HF6-S. Synthetic phase contrast with cold per-window HF5 state."""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import cache
import hashlib
from pathlib import Path
import re
import struct

import numpy as np

import experiment as exp
import peer_phase_events as ev
import peer_voice as hf
import speaker_reads as ks
from boundary_audit import read
from experiment import require
from fresh_bank import publish
from hybrid_run import encode, sha
from phase_repeat_inputs import parse

PROTOCOL = "674d25f805acbad30628b5e169ef3cbcbdbe77de74e8bdafcecc21bc7a5baf45"
SERIES = "628493071efafbbd670e42ab670f533aac3f65bb7fadd6ef5bebb10f386ab100"
# The native producer gained the two early windows after the clock study.
# Pin complete trees. The third tree adds only a cfg(test) module in coverage.
BASES = {
    "3e01a9008032380f48d8d0ba5b0b7836642ead42fd99009b05d641180f3e2fdf",  # d4f916d7
    "daf6b4178ea79a2902b476ce0282f9175d30816a161c886583271129b6bdc689",  # c1f181c2
    "456a5e8a76eda9b5edaa07812ed06ec219286cf93397e3c2d8b23ba52df9029f",  # e6d39ecb
}
# 21c7601c. HF9 counts soft pairs without changing the phase or feeding
# the VAD. In this version the native floor comparison was factored out,
# so pin its implementation too, as a single inseparable pair of hashes.
SOFT_BASE = "f8503a22d862d7a63005a9c36b518c3e827e81965667d127a77da9ffa29b1a86"
# c6656dab. HF10 reuses the same reader for a disjoint band. This replay
# measures the HF6 inputs only. It cannot measure contention between bands.
SOFT_VOICE_BASE = "b75d380e9bd5c710fe01c18adaeeeebe00d64d4b709a99a156c874251aa959c8"
SOFT_CHANNEL = "dc28b4fed137df2fe945439d5e195f84ec0a980cf653ab252ee5e55cb1b4278e"
# 812fd75d. A second measurement on the same S16 input must not change
# HF6 selection. Pin its counter, the raw reader and their shared writer.
RAW_BASE = "0097fe71f6b72cf379787c7a3f518dcd043755b4a2e0ad143cdddc0bf072219f"
RAW_FILES = {
    "channel_comparison.rs": "54cc870042da6f530adbb87a7c57999968939d3dbeb544f34b06a58c14b3bf05",
    "channel_comparison/s16.rs": "3b8e3251b541db51b5711a8fe834c30f4c4da435c58e469054ad35dbe682ae3a",
    "paired/incomplete/coverage/floor/raw.rs": "9633e35d3b3406610a9d14335c258a3a772cac1404f656ef85dae4f1e77acd35",
}
# 7a7a93a8. HF16 reads only unspent suffixes across band boundaries.
# Replaying HF6 cannot validate concurrent use of this additional reader.
MIXED_BASE = "f2e990e9799b05a6b4e783ecc0977c2203143aaa105006e98055e24b8bbc9334"
MIXED_FILES = {
    **RAW_FILES,
    "channel_comparison.rs": "f866b14c2410eae46338bdb68095a19b010fb9f500aec6096cc0e1a2f748211e",
    "paired/incomplete/coverage/floor/mixed.rs": "0fdb76b822c26f7520b635d583eedb28dc8b66d07487bcf8b47e492363040340",
}
# 1ba8b501. The warm live VAD is attached in the capture loop. Pin both
# the exact source of the observation and its 25-frame classification.
LIVE_BASE = "a08e5fda093555cc66e19757122a933a5b2a8fd78d796ffff3c68224a2bc892a"
LIVE_FILES = {
    **MIXED_FILES,
    "channel_comparison.rs": "19b189a9049f2c0c8d8019cef3f92c466908032c8ff0d65298422d9bce952eec",
    "paired/incomplete/coverage/floor/activity.rs": "9765128ff55f946350eb96cd8dfda6d19e78cb76561e9438c9d2b189f355443d",
    "runtime.rs": "3f2ffd18e7f1d0e157e9ddb72e13a0576458b01f639dd2a99f62d077d9b48883",
}
# 1553dd2a. HW17 may inspect a filled queue without consuming its PCM.
# Bind both the read cursor and the point where recovery uses its witness.
QUEUE_BASE = "c3ed2787663ffd773b39c8b767e551542398a43bdc3a66ce5beec119f2f07a7e"
QUEUE_FILES = {
    **LIVE_FILES,
    "runtime.rs": "74fb8cfed3e6b9818cd55b090fe1ca52c95de30905d2a6dd454add0e1f91dd49",
    "ring.rs": "c44b23cb5e3cb35f270cf4d661905e4e3c8696cdb6be55d551705fcd3c1d9d0b",
}
# 8a5ccc40. HF20 compares a second reset on the same homogeneous interval.
# Bind the pre-roll, S16 reassembly, grant and both sides of the encrypted
# ring together. The synthetic HF6 schedule cannot measure worker pressure.
RESET_BASE = "53389083282a18f1a47cb89fea23c071b8a71f08e2cbe9f49ee7a2e60f4884eb"
# 166c7fc6. HF21 counts permission checks against the grant deadline.
RECHECK_BASE = "d9287948e4b98618faeeeb080b08daf0330a2297dd16cebe6f0402d2f349a194"
RESET_FILES = {
    **QUEUE_FILES,
    "paired.rs": "186ec6cde60d1840d556d7599e7c2f5d91209aa32f019d61c57e1517afc15133",
    "paired/incomplete.rs": "f7169b8d09b563c348319a4a08c738ed61a5b506f58fe8bf1a416cfa2af3c924",
    "channel_comparison.rs": "2b9534ddfabc3f42f5e1591fbf8d621a0b5d73d88e2548d57192f90ef5cd70d2",
    "channel_comparison/reset.rs": "d5acb94332fc5fb2bf6c785a76052e8f310bb48635fb96e41e53fccc2573f1c7",
    "channel_comparison/other.rs": "6b16a249e7605009a91fe929ec8b15c93b65c6cb516c2f4c953053ca4649d176",
    "channel_comparison/other/live.rs": "4c1b8d2fce9fd5490f4c4af3442a229dca519d1d5b399f8b6b36f4dffe8e4152",
    "channel_comparison/other/credential.rs": "f1e2a93989fe539ebf5a703780ed8b9e9ae0fb0f200bc41bb21f3bdb9ad0cf2c",
    "paired/incomplete/coverage/floor/activity.rs": "46a5b85e8f5504240fb6a1752616136139a4d89694746fb66b45ef13c8a0ab14",
    "runtime.rs": "73746599bb0d31d1f302989c2d4d62cbd588ae6d0c5ac8e9d87752a03563695c",
    "runtime/reset.rs": "4bd7002a55e20fa0dbaad87fbe52b9c732fd6413380167ea386b8736aae9eb1a",
    "dsp.rs": "ea6e2a945f55c9b186a47b581be7fc2b2e96cb436374d00a26e0934a9526cc90",
    "prefix_guard.rs": "f9516938a2f87a3b72aa1f434958939fb509f2131e0454b20993b34b1b89b663",
    "prefix_guard/causes.rs": "8d17d34138cffd12ee806795255a5d40e2ac5d8a9020b479b6d05ba1006c2512",
}
# a0f2d274 keeps the HF21 core. Bind its new runtime to the same release
# of the prefix veto, the noise estimate and the lab-only margin reader.
# HF6 cannot evaluate the margin itself or microphone selection.
MARGIN_FILES = {
    **RESET_FILES,
    "runtime.rs": "d292a6e7151a282f4f4f141902dd55fc991d7b07b8cfedde75bbbf3a0a396de8",
    "runtime/late_prefix.rs": "d225daff91838bfd692d52d6800f734d95714de1c6e1021f0dbdd4b82fac9920",
    "dsp.rs": "3eed5daaa2961b88cd0045acacd591de0c73c26d8838ae3ea4a9c267761540ab",
    "prefix_guard.rs": "112640540ad8128fd2d042825e31e54ef4fa1dcd4120dd2414e5d919d601a1d4",
    "prefix_guard/causes.rs": "5c13e632ca4bb1dcdc9c9a577a11fd55fb25089455e443d657532478b67c10c2",
}
# 090db91b. HF25 binds the exact half-frame measurement to a private
# grant. Its cap-only trailer and the new watch checks must belong to
# the same producer. HF6 still evaluates synthetic HF5 windows only.
CAPPED_BASE = "c5b470b1bfc1d9b9546266524ae1fd4696c5f9ba6c85646a26a7fd4e6583078a"
CAPPED_FILES = {
    **MARGIN_FILES,
    "channel_comparison.rs": "327b2b154a8debf0afee843a6625003c35b721d6308d91e02898e333d33997dd",
    "channel_comparison/other.rs": "8f53752034835f75c603025f81c311fd72b94ceb37091d43029980376d8b2bd1",
    "channel_comparison/s16.rs": "a9d6c920f142919c6424f8f038608377b866060d154aee9635d9fb5e93aa1e4d",
    "paired.rs": "8a7beba7c81d15017e4466285b4295cf5515dfd024aa7597d22d8bdf14020d35",
    "paired/incomplete.rs": "0fe8250952dbb228444e1a37b79469a4c22734ba022302addfbf4a7b5f7f73f7",
    "paired/incomplete/levels.rs": "9d5943264bd661d48650a484658e3336eeca372777b16e6941b3d4993ede446e",
    "paired/transport.rs": "1d6d14a9545b9b985732ba3925bb45de0a327de180dc0822a9ba7cbcee2e8d3e",
    "runtime.rs": "08a68c9eaa54e52ce69911aa6272c831bea06d87f5d8e451fbfdd3a8a88c22b3",
    "runtime/incomplete.rs": "64c49863a5d29a44f1e66585d6d91bc585c05b81d394a98b8004054b9f8bfbc4",
}
CAPPED_WIRE = {
    "crates/nexa-proto/proto/nexa/v1/review_ingress.proto": "7082c64a5fe0cf130d1d04b783b7954fd6b8513b14c9dda3c463ee560c415078",
    "crates/nexa-proto/src/pair/incomplete.rs": "17f6d240c40bf8184a3c64e6b06631c78464b6695314aa25ff96e097a6ce9cd4",
    "crates/nexa-proto/src/review_wire.rs": "966f9df1e29847a4fa057ea697e41ef870a628b6b79f2fa463b4cddcb09e827d",
}
# 090db91b and 27786c1b share the HF25 floor and review wire. A different
# echo tail or continuation after a cut can change admission. HF6 compares
# cold windows *conditional on admitted pairs*, never live availability.
# Seal each whole inventory, including the contracts of the turn boundary.
AFTER_CUT_RUNTIME = "0d483882dc8d60bf301e229420dac59169a52ae56bb8a29f94bff93c2879707e"
CAPPED_INVENTORY = "562b1f6f25ec0cca00fd946844baa3d615da16dd5a6ecd2c99bc4e8a018b1dab"
AFTER_CUT_INVENTORY = "fa162b3ed5d7f40e80449641cc183d286e5f2755c6911e4ed06ac8f6474537f0"
# c58e75da adds an opt-in private diagnostic and redacted Debug impls.
# Its HF31 producer and review ingress are unchanged. Bind ml.proto and
# the generator on all three trees, even when absent from legacy reports.
CAPPED_ML = {
    "crates/nexa-proto/proto/nexa/v1/ml.proto": "f2badb1eddc069ddbdf43b01fe43210072c851a411a4d67a593dbfcddef8ee24",
    "crates/nexa-proto/build.rs": "68a9b41e9b9c53ec219ef21c9842a2a242b5207ac70727b8f4f4ac20e4522c0e",
}
RT55_WIRE = {
    **CAPPED_WIRE,
    "crates/nexa-proto/src/review_wire.rs": "25b2dfe2bdaace319d54d3e3a184563d1135c2519afd3a93655b7cf7fc3c9007",
}
RT55_INVENTORY = "c3aaf42c8d3841ac36ee00632b66bf584a4d49a989a7ca0b105bbbb1f3cd93f4"
# 2817ca02. The core pins the shifted recovery watchdog. Its matching ring
# reader is valid only with the post-cut runtime and the complete RT55 wire.
# Cold HF6 windows cannot exercise live recovery or producer timing.
HF65_BASE = "6655a51b95e8f588c46fb545cf3f01e6a8d0cf96ab6995528390bef7ed022e14"
HF65_FILES = {
    **CAPPED_FILES,
    "runtime.rs": AFTER_CUT_RUNTIME,
    "ring.rs": "915f9587e26cb884897ede8f4b7820a6a87297a689e09cc020a684af048eb5f9",
}
HF65_INVENTORY = "e3e8c3303df47703a556bb766b6477a6c95ab76317049052a964ffdef225023d"
# 185c6e60. Require both LP3 changes together, not either intermediate
# branch. These cold windows cannot observe listener turnover or arbitration.
HF76_RUNTIME = "88a9baafb3c0cd10f5cf1ff4e6483bf2e3fe436f90d26903bdc6e4d96abb4627"
HF76_INVENTORY = "4b1e7719a6bb9c1060df0be28ebf9d542f8d683fae3786d7ea17eb83c052621e"
# 48f28265. The prefix measurement and the new arbitration logic enter
# together. Do not admit partial builds of either historical change.
HF81_RUNTIME = "994c665295fe3c69825a4237741ede872fc488651cfac12c610280f414bc3321"
HF81_INVENTORY = "9caf9ca9ff4cb5b2dadd054e51eac6d634679f53b0d3897ec92017f71cdadcef"
# 55ce9ca6 keeps runtime.rs, but accounts for a retired peer's prefix.
# Match entire inventories, never a cross product of individual files.
HF84_INVENTORY = "4f71c0d8bcef4e5ada4556ed1cae9ccae6b42b740dea8b97a3b8a14a71fe14ad"
# 63c5fcc7. VF107 binds the final verifier deadline and capture epoch checks
# to HF84. The synthetic HF6 windows do not exercise verifier scheduling.
VF107_RUNTIME = "846e46fc3ae6ebaa2c873e19cecde8b1cf00da200c0da4af734951a28399217d"
VF107_INVENTORY = "290ebdf3d41d10677a807300051dcf64b1fe2f2544c32bd13be4ae534c99b412"
# 539596fa changes only primary_handoff_tests and its new HF128 child in
# HF6's scope. This binds these inputs, not unrelated tests or the checkout.
HF135_INVENTORY = "2ca12ef68a6ce083fe59118b5ba0208594197602e732d9a8b7536d35b1e7b01f"
# Combine 539596fa and 235a100b. LP131 with the old handoff tests, including
# the interim tree before LP134, is not an accepted standalone inventory.
LP131_RUNTIME = "02af3f1237ffdc7d43b63ef97681efc829869e43299a4935ce9c4a20a33c1560"
HF135_LP_INVENTORY = "ea49f06d51bd59a2d109e6cb1ae439a0a86cf75c3661c567f1225e85e148f632"
# 40a718e1. LP138 changes quiet_context, its test parent and the new
# rise tests together. HF6 binds their bytes without exercising the opt-in.
LP138_INVENTORY = "d7b148431eb4173da1dcaa34b9fb143eb35dd572fe407ceda325e04ee84a900a"
# 3c7510a0 changes only a runtime comment within this inventory. Bind the
# new bytes to the complete LP138 tree. These pins do not attest startup
# configuration in main.rs, journey wiring, or deployment.
HF144_RUNTIME = "382e3a9a354610827ea5d7c106facebea2cec127cb896deae18bd5f1c829e978"
HF144_INVENTORY = "1c5a2578201a2b692cea21e60c6731f5c36eb81d35cb348b45255aaf25471a53"
# 5c234077. Bind primary precedence to the corresponding quiet_context
# and rise tests. The cold phase study does not measure live arbitration.
LP150_RUNTIME = "883e87b330fa7dcd5a1eec24ac63dc280b5128801ea5b486ea3c7995f39136bb"
LP150_INVENTORY = "cf656b43cfb65f5b4782bae2e5de4e8b6f1b2d62e757b35f21466fbbdce2b4cd"
# 28cc10e3. Bind the sealed interruption run to the LP150 companions.
# HF6 does not run the playback or frozen-level room_pipeline fixtures.
HF160_RUNTIME = "e4f3e5846c81e8d7aed38ef4be383ba1b23cc5994f1f0d9529f94b0b15fffc02"
HF160_INVENTORY = "d774c48b29d1d520e3423e1defd51e3343ec075c453c52e632359532804d93ad"
# d6b40578. The new claim API and late prefix evidence must travel together.
# Pin their test branches as provenance. HF6 itself exercises neither path.
HF168_RUNTIME = "27734ed873e0678eb1f6bed1d5734127da3c0423a2d926d1a6ae804fb56dfa8b"
HF168_INVENTORY = "7999b79bba43230297b5b60e90b3d11b8d7d9e074b05d3e606db41c6501e72a7"
# 8831af4c. Bind the secondary receipt horizon to its guard and handoff
# test as one inventory. HF6 does not exercise the room_pipeline fixtures.
LP180_RUNTIME = "44a386249ce3fc29932d476a67948acb855ea2b68d6bd43873f2a0aac39bead0"
LP180_GUARD = "914c901197dbcca6dc3c4e077a05d224f69e6f32c6bf3ffa4569117ed3fc77d6"
LP180_HANDOFF = "aca3b3824f2e0257929503d3e833bbf25327d74a0aabffe7682a85c0104d5ad3"
LP180_INVENTORY = "5f3d4c3786c91c62a31d9d0b282b872e8f5a6bd34802962ddc912da782d0aaa5"
# 3182fd95 retains runtime.rs. Only the full onset module and its exact
# tests, including both parent files, distinguish this tree from LP180.
LP203_INVENTORY = "32eb7da364cb24b086959f9b1ca38b10333ebcb74895de15003dd406319e61e3"
# f9b8fcf2. Bind LP285's soft onset and tests to the exact HF281-C
# repetition detector. HF6 neither runs these paths nor binds room_pipeline.
HF287_INVENTORY = "ef5c322dadfc99a6e981f1e264ec96cb35f63d1a2081fd485125f7e0a857d8c4"
# 796074cc. AM1 changes the coverage core, runtime, gRPC and audio wire
# together. Its meter and tests must also be present. HF6 replays cold
# peer windows and cannot measure the ambient route or verify a grant.
AM1_BASE = "b3b2881d450ac7a1aa0336a727f3cb7252681796ac8ec94e327c3ceb6942bad7"
AM1_RUNTIME = "c6c5f2a2157f89bf9ce91cd20a1480f6433d3c7214b17aadf5f6a658bd086a38"
AM1_INVENTORY = "b696dbaeb15904140030e31cc0408f3d00ef823c2084999f6c19179732d8ee6b"
# 49891340. Bind the lab clock, arbiter experiment and soft-pair tests
# together. HF6 does not execute these optional paths.
HF466_RUNTIME = "4f5d97a4d925724cad6953eb633a404c11da6d47aa4653f5daf54fef7eea83fb"
HF466_INVENTORY = "fe335160d5ba9588ed071ef70aa829908c312574dfb5c9db8bebbc1d9d08ed4b"
# b6a65768 adds the rejection receipt. Runtime, tail, service and wire
# change as one unit. HF6 binds their bytes, without sending a receipt.
AF517_RUNTIME = "a92f31472704658a3e24c02d4180615088c7289c482ff8f008cd3b562b87c1ee"
AF517_INVENTORY = "53d6b986dc10b6634cd6714b9e3e76f29bcb5db7cd841ed88f417f5a8a1e77c5"
# 6870efcf. The temporal diagnostic changes runtime.rs. Bind it together
# with the sampled grant and its two readers. HF6 neither schedules
# those diagnostics nor measures whether a live channel stayed valid.
HF1057_RUNTIME = "c7a529a2f02659a63f62c473a7b9d130af0a4ec26ba3a4b9bc725b4c1c2bc96c"
HF1057_CLOCK = {
    "channel_comparison/other.rs": "add45b465a13bcba739b45427ba3cb80fead84a8d331712791c89ee974b12dce",
    "channel_comparison/other/credential.rs": "18e628153f97b9483c3982ed21c7d324f46743ec6d9d68b3994a3742a1b59dd6",
    "channel_comparison/other/live.rs": "090dfb00f3b35056d05eafa4cec5e24f302aee68cffc682e8b6447a3049d4e82",
}
HF1057_INVENTORY = "65ded8bb82d91703ff48181ff9dcf9bf1d6f0499c9bb57ff61375d800fa77152"
# f9a64162. A follow-up can borrow only the immediately adjacent
# onset. HF6 binds the new producer pair but never runs the follow-up.
FOLLOW_RUNTIME = "9bb77d786d87f00091328ad064aa84b72b42fdb006c4450a572408d620c396de"
FOLLOW_INVENTORY = "bd229d411370e0abb9f5b5158a85bbb5d05e17d0d22a959c45f2ed8eb31e5f02"
LAB_RUNTIMES = (HF466_RUNTIME, AF517_RUNTIME, HF1057_RUNTIME, FOLLOW_RUNTIME)
RETIREMENT_RUNTIMES = (LP180_RUNTIME, AM1_RUNTIME, *LAB_RUNTIMES)
JOINT_RUNTIMES = (HF168_RUNTIME, *RETIREMENT_RUNTIMES)
AFTER_HF65 = {
    HF76_RUNTIME: (HF76_INVENTORY,),
    HF81_RUNTIME: (HF81_INVENTORY, HF84_INVENTORY),
    VF107_RUNTIME: (VF107_INVENTORY, HF135_INVENTORY),
    LP131_RUNTIME: (HF135_LP_INVENTORY, LP138_INVENTORY),
    HF144_RUNTIME: (HF144_INVENTORY,),
    LP150_RUNTIME: (LP150_INVENTORY,),
    HF160_RUNTIME: (HF160_INVENTORY,),
    HF168_RUNTIME: (HF168_INVENTORY,),
    LP180_RUNTIME: (LP180_INVENTORY, LP203_INVENTORY, HF287_INVENTORY),
    AM1_RUNTIME: (AM1_INVENTORY,),
    HF466_RUNTIME: (HF466_INVENTORY,),
    AF517_RUNTIME: (AF517_INVENTORY,),
    HF1057_RUNTIME: (HF1057_INVENTORY,),
    FOLLOW_RUNTIME: (FOLLOW_INVENTORY,),
}
TURN_INPUTS = (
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
    "signal_watchdog/repetition.rs",
    "traits.rs",
)
TURN_WIRE = (
    "crates/nexa-proto/proto/nexa/v1/audio.proto",
    "crates/nexa-proto/proto/nexa/v1/common.proto",
    "crates/nexa-proto/src/lib.rs",
    "crates/nexa-proto/src/pair.rs",
)
# Include the cfg(test) files added with this tree. The withdrawn HF30
# endpoint is now confined to those tests. No HF6 observation uses it.
AFTER_CUT_ONLY = (
    "runtime/primary_continuity.rs",
    "runtime/primary_handoff_tests.rs",
    "endpoint/soft_onnx.rs",
    "endpoint/soft_onnx/candidate.rs",
    "endpoint/soft_onnx/sealed.rs",
    "endpoint/soft_onnx/tests.rs",
)
ORT = "1.24.3"
ITEMS = {
    0: "on",
    1: "off",
    18: "bare",
    43: "conversation",
    55: "mention",
    56: "negated",
}
STRIDE = hf.FRAMES * 4
_ZERO_PCM = bytes(hf.N * 2)
_ZERO_PIN = sha(_ZERO_PCM)
LIMIT = 8 * 2**20
PATTERN = r"hf6-phase-[a-z0-9-]{1,48}"


def _raw_pin(path):
    require(path.is_file() and not path.is_symlink(), "hf6_raw")
    return exp.digest(path)


def _bind_handoff(base, baseline):
    folder = base / "runtime/primary_handoff_tests"
    require(not folder.parent.is_symlink() and not folder.is_symlink(), "hf6_raw")
    if not folder.exists():
        return
    module = folder / "hf128.rs"
    runtime = baseline.get("crates/nexa-audiod/src/runtime.rs")
    require(
        runtime
        in (
            VF107_RUNTIME,
            LP131_RUNTIME,
            HF144_RUNTIME,
            LP150_RUNTIME,
            HF160_RUNTIME,
            *JOINT_RUNTIMES,
        )
        and folder.is_dir()
        and set(folder.iterdir()) == {module},
        "hf6_raw",
    )
    pin = _raw_pin(module)
    if runtime in RETIREMENT_RUNTIMES:
        require(pin == LP180_HANDOFF, "hf6_raw")
    baseline[module.relative_to(exp.ROOT).as_posix()] = pin


def _bind_quiet(base, baseline):
    module = base / "runtime/quiet_context.rs"
    folder = module.with_suffix("")
    if baseline.get("crates/nexa-audiod/src/runtime.rs") not in (
        LP131_RUNTIME,
        HF144_RUNTIME,
        LP150_RUNTIME,
        HF160_RUNTIME,
        *JOINT_RUNTIMES,
    ):
        require(
            all(not p.exists() and not p.is_symlink() for p in (module, folder)),
            "hf6_raw",
        )
        return

    # A digest of runtime.rs alone would also admit the pre-ticket revision.
    # Close each level before descending. Do not follow directory links.
    require(not module.parent.is_symlink(), "hf6_raw")
    tests = folder / "tests"
    parent = folder / "tests.rs"
    require(not folder.is_symlink() and folder.is_dir(), "hf6_raw")
    runtime = baseline["crates/nexa-audiod/src/runtime.rs"]
    members = set(folder.iterdir())
    edge = folder / "edge.rs"
    with_edge = runtime in RETIREMENT_RUNTIMES and edge in members
    modules = (parent, edge) if with_edge else (parent,)
    require(
        members == {*modules, tests} and not tests.is_symlink() and tests.is_dir(),
        "hf6_raw",
    )
    tickets = tests / "tickets.rs"
    children = set(tests.iterdir())
    if runtime in JOINT_RUNTIMES:
        expected = {tickets, tests / "rise.rs", tests / "late_window.rs"}
        if with_edge:
            expected.add(tests / "edge.rs")
            if tests / "soft.rs" in children:
                expected.add(tests / "soft.rs")
        require(children == expected, "hf6_raw")
    else:
        require(children in ({tickets}, {tickets, tests / "rise.rs"}), "hf6_raw")
    # _bind_capped requires a complete matching inventory for each layout.
    for path in (module, *modules, *sorted(children)):
        baseline[path.relative_to(exp.ROOT).as_posix()] = _raw_pin(path)


def _check_test_ancestor(folder):
    # Older inventories can omit these branches. A regular file here would
    # make every child look absent, even when its parent is malformed.
    require(
        not folder.is_symlink() and (folder.is_dir() or not folder.exists()),
        "hf6_raw",
    )


def _bind_joint(base, baseline):
    # Bind three arbiter test parents and the two branches below them.
    # Other siblings under arbiter/tests are outside this inventory.
    tests = base / "arbiter/tests"
    closing, trigger = tests / "closing_frame", tests / "trigger_phase"
    origin = trigger / "origin"
    continuity = base / "runtime/primary_continuity"
    # An old runtime cannot mask an orphan branch, including a dangling link.
    for folder in (tests.parent, tests, closing, trigger):
        _check_test_ancestor(folder)
    if baseline.get("crates/nexa-audiod/src/runtime.rs") not in JOINT_RUNTIMES:
        for path in (continuity, closing / "ar163.rs", trigger / "origin.rs", origin):
            require(not path.is_symlink() and not path.exists(), "hf6_raw")
        return

    files = [
        tests / name
        for name in ("closing_frame.rs", "trigger_phase.rs", "replaced_voice.rs")
    ]
    # Enumerate each closed branch top down, before reading any child.
    for folder, names in (
        (continuity, ("tests",)),
        (continuity / "tests", ("fallback.rs",)),
        (
            closing,
            (
                "ar17.rs",
                "ar18.rs",
                "ar19.rs",
                "ar20.rs",
                "ar24.rs",
                "ar25.rs",
                "grid.rs",
                "ar163.rs",
            ),
        ),
        (trigger, ("common.rs", "drain.rs", "origin.rs", "origin")),
        (origin, ("veto.rs", "veto")),
        (origin / "veto", ("supersede.rs", "supersede")),
        (origin / "veto/supersede", ("retired.rs",)),
    ):
        require(
            not folder.is_symlink()
            and folder.is_dir()
            and set(folder.iterdir()) == {folder / name for name in names},
            "hf6_raw",
        )
        files.extend(folder / name for name in names if name.endswith(".rs"))
    for path in files:
        baseline[path.relative_to(exp.ROOT).as_posix()] = _raw_pin(path)


def _bind_ambient(base, baseline, enabled):
    module = base / "paired/incomplete/coverage/ambient.rs"
    folder = module.with_suffix("")
    require(not module.is_symlink() and not folder.is_symlink(), "hf6_raw")
    if not enabled:
        require(not module.exists() and not folder.exists(), "hf6_raw")
        return
    test = folder / "tests.rs"
    require(folder.is_dir() and set(folder.iterdir()) == {test}, "hf6_raw")
    for path in (module, test):
        baseline[path.relative_to(exp.ROOT).as_posix()] = _raw_pin(path)


def _bind_lab(base, baseline, signature):
    # The runtime and arbiter ancestors were checked by _source and _bind_joint.
    clock = base / "runtime/lab_clock.rs"
    arbiter = base / "arbiter/tests/ar426.rs"
    tests = base / "paired/incomplete/coverage/tests"
    module, folder = tests / "soft_pairs.rs", tests / "soft_pairs"
    _check_test_ancestor(tests)
    require(not module.is_symlink() and not folder.is_symlink(), "hf6_raw")
    enabled = baseline.get("crates/nexa-audiod/src/runtime.rs") in LAB_RUNTIMES
    children = [folder / "mixed.rs", folder / "timing.rs"]
    if enabled:
        children.append(folder / "attack.rs")
    else:
        require(
            all(not p.is_symlink() and not p.exists() for p in (clock, arbiter)),
            "hf6_raw",
        )
        # Older scoped copies omit the entire test branch. If present in
        # a checkout, it must match the corresponding historical revision.
        if not module.exists() and not folder.exists():
            return
        require(signature not in BASES, "hf6_raw")
        previous = {
            SOFT_BASE: "fb1f74ec53d77597fc7237a0829c0eb01084876ffca88415f68394a4bd4a2f71",
            SOFT_VOICE_BASE: "0c4fbc6de8280cfba0aa0b2f9cf8f2cc3541b7b87f4a75f374ba4939c49d36f2",
            RAW_BASE: "70a747c3669d7757ac743cc32981ffb83ec3a890bacf95ef9673751781122ebb",
        }
        if signature in previous:
            require(
                not folder.exists() and _raw_pin(module) == previous[signature],
                "hf6_raw",
            )
            return
    require(folder.is_dir() and set(folder.iterdir()) == set(children), "hf6_raw")
    pins = {
        path.relative_to(exp.ROOT).as_posix(): _raw_pin(path)
        for path in (module, *children)
    }
    if enabled:
        for path in (clock, arbiter):
            pins[path.relative_to(exp.ROOT).as_posix()] = _raw_pin(path)
        baseline.update(pins)
    else:
        # 7a7a93a8 through AM1. Preserve the historical report keys.
        require(
            sha(encode(pins))
            == "36d7f198bea9b6bc4e89f1d2584312cf7cd04a77e900900337b181d137a40a9b",
            "hf6_raw",
        )


def _bind_follow_up(base, baseline):
    # The module is a single leaf. Its tests live in the same file.
    # Reject an orphan on every earlier producer, even a dangling link.
    module = base / "runtime/follow_up_prefix.rs"
    folder = module.with_suffix("")
    require(not folder.is_symlink() and not folder.exists(), "hf6_raw")
    if baseline.get("crates/nexa-audiod/src/runtime.rs") != FOLLOW_RUNTIME:
        require(not module.is_symlink() and not module.exists(), "hf6_raw")
        return
    # _bind_capped checks the complete inventory, including this file.
    baseline[module.relative_to(exp.ROOT).as_posix()] = _raw_pin(module)


def _bind_capped(base, baseline, after_cut, *, hf65):
    require(not (base / "signal_watchdog").is_symlink(), "hf6_raw")
    paths = [base / name for name in TURN_INPUTS]
    paths.extend(exp.ROOT / name for name in TURN_WIRE)
    added = [base / name for name in AFTER_CUT_ONLY]
    if after_cut:
        paths.extend(added)
    else:
        require(all(not p.exists() and not p.is_symlink() for p in added), "hf6_raw")
    extra = {p.relative_to(exp.ROOT).as_posix(): _raw_pin(p) for p in paths}
    wire = {k: _raw_pin(exp.ROOT / k) for k in CAPPED_WIRE}
    ml = {k: _raw_pin(exp.ROOT / k) for k in CAPPED_ML}
    if after_cut and wire == RT55_WIRE:
        extra.update(ml)
        expected = (
            AFTER_HF65.get(
                baseline["crates/nexa-audiod/src/runtime.rs"], (HF65_INVENTORY,)
            )
            if hf65
            else (RT55_INVENTORY,)
        )
    else:
        require(not hf65 and wire == CAPPED_WIRE and ml == CAPPED_ML, "hf6_raw")
        expected = (AFTER_CUT_INVENTORY,) if after_cut else (CAPPED_INVENTORY,)
    baseline.update(wire)
    require(sha(encode(baseline | extra)) in expected, "hf6_raw")
    # Preserve the original HF25 report keys after checking its full tree.
    if after_cut:
        baseline.update(extra)


def _source():
    base = exp.ROOT / "crates/nexa-audiod/src"
    # HF5 already reads files under crates, and the raw pins below read
    # runtime children before the handoff check. Reject redirects first.
    proto = base.parent.parent / "nexa-proto"
    for folder in (
        base.parent.parent,
        base.parent,
        base,
        base / "channel_comparison",
        base / "channel_comparison/other",
        base / "paired",
        base / "paired/incomplete",
        base / "paired/incomplete/coverage",
        proto,
        proto / "proto",
        proto / "proto/nexa",
        proto / "proto/nexa/v1",
    ):
        require(not folder.is_symlink(), "hf6_raw")
    _check_test_ancestor(base / "runtime")
    source = hf._source()
    require(
        exp.digest(exp.LAB / "PEER_PHASE.md") == PROTOCOL and ev.TAIL == 256,
        "hf6_protocol",
    )
    paths = [
        base / n
        for n in (
            "paired/incomplete/coverage.rs",
            "paired/incomplete/coverage/floor.rs",
            "paired/incomplete/coverage/peer.rs",
            "signal_watchdog.rs",
            "hw/onnx/peer.rs",
        )
    ]
    paths.extend([exp.LAB / "peer_voice.py", exp.LAB / "PEER_VOICE.md"])
    require(all(p.is_file() and not p.is_symlink() for p in paths), "hf6_hf5")
    baseline = {p.relative_to(exp.ROOT).as_posix(): exp.digest(p) for p in paths}
    signature = sha(encode(baseline))
    additions = {
        RAW_BASE: RAW_FILES,
        MIXED_BASE: MIXED_FILES,
        LIVE_BASE: LIVE_FILES,
        QUEUE_BASE: QUEUE_FILES,
        RESET_BASE: RESET_FILES,
        RECHECK_BASE: RESET_FILES,
        CAPPED_BASE: CAPPED_FILES,
        HF65_BASE: HF65_FILES,
        AM1_BASE: HF65_FILES,
    }
    hf65 = signature in (HF65_BASE, AM1_BASE)
    if signature in additions:
        files = additions[signature]
        runtime = base / "runtime.rs"
        if (
            signature == RECHECK_BASE
            and _raw_pin(runtime) == MARGIN_FILES["runtime.rs"]
        ):
            files = MARGIN_FILES
        expected = {base / name: pin for name, pin in files.items()}
        if signature == CAPPED_BASE and _raw_pin(runtime) == AFTER_CUT_RUNTIME:
            expected[runtime] = AFTER_CUT_RUNTIME
        if hf65 and (revision := _raw_pin(runtime)) in AFTER_HF65:
            expected[runtime] = revision
            if revision in (HF1057_RUNTIME, FOLLOW_RUNTIME):
                expected.update(
                    {base / name: pin for name, pin in HF1057_CLOCK.items()}
                )
            if revision in RETIREMENT_RUNTIMES:
                expected[base / "prefix_guard.rs"] = LP180_GUARD
        for path, pin in expected.items():
            require(_raw_pin(path) == pin, "hf6_raw")
            baseline[path.relative_to(exp.ROOT).as_posix()] = pin
    elif signature in (SOFT_BASE, SOFT_VOICE_BASE):
        channel = base / "channel_comparison.rs"
        key = channel.relative_to(exp.ROOT).as_posix()
        baseline[key] = exp.digest(channel)
        require(baseline[key] == SOFT_CHANNEL, "hf6_channel")
    else:
        require(signature in BASES, "hf6_hf5")
    _bind_handoff(base, baseline)
    _bind_quiet(base, baseline)
    _bind_joint(base, baseline)
    _bind_ambient(base, baseline, signature == AM1_BASE)
    _bind_lab(base, baseline, signature)
    _bind_follow_up(base, baseline)
    if signature == CAPPED_BASE or hf65:
        revision = baseline["crates/nexa-audiod/src/runtime.rs"]
        _bind_capped(
            base,
            baseline,
            revision == AFTER_CUT_RUNTIME or revision in AFTER_HF65,
            hf65=hf65,
        )
    runners = (
        exp.LAB / n
        for n in (
            "peer_phase.py",
            "peer_phase_events.py",
            "PEER_PHASE.md",
            "fresh_bank.py",
            "speaker_reads.py",
            "speaker_reserve.py",
        )
    )
    source["hf6"] = baseline | {
        p.relative_to(exp.ROOT).as_posix(): exp.digest(p) for p in runners
    }
    return source


def _catalog(root):
    pins, controls, anchors = [], [], {}
    for pin, x, m in hf.windows(root):
        pins.append(pin)
        if m["group"] == "control":
            controls.append((x, m))
        if m["group"] == "main":
            anchors[m["voice"], m["content"], m["profile"], m["level"]] = pin
    require(
        hf._seal(pins) == SERIES and len(controls) == 40 and len(anchors) == 48,
        "hf6_series",
    )
    bank = root / "tune"
    cases, fingerprint = hf.ep.grid(bank, "tune")
    require(fingerprint == hf.TUNE, "hf6_tune")
    sources = []
    for v in range(3):
        for item in ITEMS:
            for p, profile in enumerate(("near", "far")):
                k = f"tune-{v}-{item:03}-{p}"
                row = cases[k]
                require(
                    row["id"] == k
                    and row["split"] == "tune"
                    and row["profile"] == profile
                    and row["schema"] == "nexa-synthetic-v1"
                    and 29440 <= row["onset"] <= row["end"] - 2560
                    and row["end"] + 29440 <= row["samples"],
                    "hf6_source",
                )
                src = hf.ep.pcm(read(bank / (k + ".wav"), hf.LIMIT), row)
                sources.append((v, item, profile, row, src))
    return sources, controls, anchors


def _require_s16(pcm):
    require(
        type(pcm) is np.ndarray
        and pcm.dtype == np.dtype("<i2")
        and pcm.shape == (hf.N,),
        "hf6_s16",
    )


class Pool:
    """Hash-identical S16LE only. A new zero state for every distinct window."""

    def __init__(self, session=None, prior=None):
        require((session is None) != (prior is None), "hf6_stage")
        self.session = session
        self.prior = prior
        self.entries = {}
        self.scores = bytearray()
        self.trace = hashlib.sha256()

    def observe(self, wave, delta, pcm, padded=False):
        _require_s16(pcm)
        # Whole windows can fall outside the source. Match every byte, never
        # infer silence from padding, and keep every position in the trace.
        raw = pcm.tobytes()
        silent = raw == _ZERO_PCM
        pin = _ZERO_PIN if silent else sha(raw)
        record = struct.pack("<Iq", wave, delta) + bytes.fromhex(pin)
        if pin not in self.entries:
            if self.prior is None:
                x = hf.peaks(self.session, pcm)
            else:
                offset = len(self.scores)
                require(offset + STRIDE <= len(self.prior), "hf6_missing")
                x = np.frombuffer(
                    self.prior, dtype="<f4", count=hf.FRAMES, offset=offset
                )
            require(
                x.dtype == np.dtype("<f4")
                and x.shape == (hf.FRAMES,)
                and np.all((x >= 0) & (x <= 1)),
                "hf6_scores",
            )
            self.entries[pin] = hf._run_length(x) >= 3
            self.scores.extend(x.tobytes())
        self.trace.update(record)
        return ev.Check(self.entries[pin], padded, silent)

    def receipt(self, logical):
        require(self.prior is None or self.prior == self.scores, "hf6_unused")
        n = len(self.entries)
        require(
            0 < n <= logical and len(self.scores) == n * STRIDE <= LIMIT, "hf6_count"
        )
        return dict(
            unique_windows=n,
            calls=n * (hf.N // hf.BLOCK),
            reused=logical - n,
            windows_in_both_runs=logical,
            pcm_order=hf._seal(self.entries),
            lookup=self.trace.hexdigest(),
            peaks=sha(self.scores),
        )


def _voice(pool, index, src, mark, gain):
    # The gain is fixed for this wave. HF5 rounds and clips pointwise, so
    # overlapping windows can slice one conversion in full HF5 blocks.
    padded = np.pad(src, (hf.N, hf.N + (-len(src)) % hf.N))
    wave = np.concatenate([hf._s16(block, gain) for block in padded.reshape(-1, hf.N)])
    wave.flags.writeable = False

    @cache
    def lookup(delta):
        end = mark + delta
        # Padding places source offset zero at N. This slice is [end-N,end).
        offset = end if 0 < end < len(src) + hf.N else 0
        pcm = wave[offset : offset + hf.N]
        return pool.observe(index, delta, pcm, end < hf.N or end > len(src))

    return lookup


def _control(pool, index, pcm):
    # Reject partial controls before repetition can produce a full slice.
    _require_s16(pcm)
    repeated = np.tile(pcm, 2)

    @cache
    def phase(offset):
        return pool.observe(index, offset, repeated[offset : offset + hf.N])

    return lambda delta: phase(delta % hf.N)


class _Strata:
    """Count every classified event, distributing equal tallies by multiplicity."""

    def __init__(self):
        self.total = Counter()
        self.rows = {}
        self.weights = defaultdict(Counter)

    def add(self, tally, **axes):
        self.total.update(tally)
        row = self.rows.setdefault(tuple(tally.items()), len(self.rows))
        for axis, value in axes.items():
            self.weights[axis, str(value)][row] += 1

    def report(self):
        table = ev.Table()
        table.total.update(self.total)
        rows = list(self.rows)
        for (axis, label), counts in self.weights.items():
            group = table.groups[axis][label]
            for row, count in counts.items():
                for key, value in rows[row]:
                    group[key] += count * value
        return table.report()


def _main(sources, anchors, pool):
    spoken, edges, whole = _Strata(), ev.Table(), _Strata()
    expected = wave = 0
    for v, item, profile, row, src in sources:
        mark = row["onset"]
        length = row["end"] - mark
        view = src[mark - 1600 : mark - 1600 + hf.N]
        for level in hf.LEVELS:
            gain = hf._gain(view, level)
            if item in hf.ITEMS:
                require(
                    sha(hf._s16(view, gain).tobytes())
                    == anchors[v, hf.ITEMS[item], profile, level],
                    "hf6_anchor",
                )
            lookup = _voice(pool, wave, src, mark, gain)
            wave += 1
            for n in ev.LENGTHS:
                expected += n + (length - 1) // hf.FRAME
                for start, placement in ev.placements(n, length):
                    tally = ev.classify(n, start, length, lookup)
                    intact = placement["bounds"] == "whole"
                    target = item in (0, 1) and intact and n >= 75
                    if target:
                        whole.add(
                            tally,
                            n=n,
                            content=ITEMS[item],
                            onset=placement["onset"],
                            phase=placement["phase"],
                            trailing=placement["trailing"],
                            end_phase=((start + length - 1) // hf.FRAME) % hf.FRAMES,
                            voice=v,
                            level=level,
                            profile=profile,
                        )
                    spoken.add(
                        tally,
                        **placement,
                        n=n,
                        content=ITEMS[item],
                        voice=v,
                        profile=profile,
                        level=level,
                        cohort="whole_requests_75" if target else "other",
                    )
            for where, start in ev.boundaries(length).items():
                edges.add(
                    ev.classify(75, start, length, lookup),
                    position=where,
                    content=ITEMS[item],
                )
    require(
        wave == 72
        and spoken.total["events"] == expected
        and edges.total["events"] == 288,
        "hf6_trials",
    )
    return spoken.report(), edges.report(), whole.report()


def _evaluate(catalog, pool):
    sources, controls, anchors = catalog
    spoken, edges, whole = _main(sources, anchors, pool)
    control = ev.Table()
    for index, (pcm, meta) in enumerate(controls, start=72):
        lookup = _control(pool, index, pcm)
        for n in ev.LENGTHS:
            control.add(
                ev.classify(n, 0, 0, lookup),
                n=n,
                family=meta["family"],
                level=meta["level"],
            )
    require(control.total["events"] == 40 * len(ev.LENGTHS), "hf6_controls")
    negatives = control.report()
    groups = (spoken, edges, negatives)
    logical = sum(d["total"][a]["opportunities"] for d in groups for a in ev.BOTH)
    require(all(not d["total"]["lost"] for d in groups), "hf6_loss")
    interest = spoken["by_cohort"]["whole_requests_75"]
    require(whole["total"] == interest, "hf6_whole")
    blockers = []
    if not interest["gained"]:
        blockers.append("no_whole_request_gain")
    if negatives["total"]["gained"]:
        blockers.append("new_speech_free_exposure")
    return dict(
        spoken=spoken,
        whole_requests=whole,
        boundaries=edges,
        controls=negatives,
        cost=pool.receipt(logical),
        blockers=blockers,
    )


def _files(out):
    mark = ks.ks._directory(out)
    require(
        {p.name for p in out.iterdir()} == {"report.json", "peaks.f32le"}, "hf6_output"
    )
    result = read(out / "report.json", LIMIT), read(out / "peaks.f32le", LIMIT)
    require(mark == ks.ks._directory(out), "hf6_directory")
    return result


def _inputs(root):
    model = root / "assets/models/vad/silero_vad.onnx"
    require(sha(read(model, LIMIT)) == hf.VAD, "hf6_model")
    return _source(), exp.stamps({"model": model}), model


def run(root: Path, out: Path, seal=None):
    with ks._destination(root, out, seal, PATTERN):
        if seal is not None:
            require(
                type(seal) is str and re.fullmatch("[a-f0-9]{64}", seal), "hf6_seal"
            )
            body, raw = _files(out)
            require(
                sha(body) == seal and sha(raw) == parse(body)["cost"]["peaks"],
                "hf6_pin",
            )
        source, marks, model = _inputs(root)
        catalog = _catalog(root)
        if seal is None:
            session, version = hf._engine(model)
            require(version == ORT, "hf6_version")
            pool = Pool(session=session)
        else:
            pool = Pool(prior=raw)
        report = dict(
            schema="nexa-hf6-s-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            source=source,
            protocol=PROTOCOL,
            hf5=SERIES,
            tune=hf.TUNE,
            silero=hf.VAD,
            numpy=np.__version__,
            onnxruntime=ORT,
            lengths=list(ev.LENGTHS),
            **_evaluate(catalog, pool),
        )
        data = encode(report)
        require(
            len(data) <= LIMIT and (source, marks, model) == _inputs(root), "hf6_drift"
        )
        for _, _, _, row, _ in catalog[0]:
            require(
                sha(read(root / "tune" / (row["id"] + ".wav"), hf.LIMIT))
                == row["sha256"],
                "hf6_wav_drift",
            )
        require(
            sha(read(root / "tune/manifest.jsonl", hf.LIMIT)) == hf.TUNE,
            "hf6_manifest_drift",
        )
        expected = (data, bytes(pool.scores))
        if seal is None:
            out.mkdir(mode=0o700)
            publish(out / "peaks.f32le", expected[1])
            publish(out / "report.json", data)
        else:
            require(expected == (body, raw), "hf6_replay")
        require(_files(out) == expected, "hf6_recheck")
        return report


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--verify", metavar="REPORT_SHA256")
    args = p.parse_args(argv)
    try:
        print(sha(encode(run(args.root, args.out, args.verify))))
        return 0
    except exp.Invalid as exc:
        print(
            "HF6-S rejected",
            str(exc) if re.fullmatch("[a-z0-9_]{1,48}", str(exc)) else "invalid",
        )
    except Exception:
        print("HF6-S rejected")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
