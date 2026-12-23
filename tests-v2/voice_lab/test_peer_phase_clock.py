"""HF1057. Exercise all four changed producer inputs on physical trees."""

from itertools import product

import pytest

from experiment import Invalid
from hybrid_run import sha
import peer_phase as study

NATIVE = "crates/nexa-audiod/src/"
# Independent inventories of f421a968 and 6870efcf, including the wire.
BEFORE = {
    "channel_comparison/other.rs": "8f53752034835f75c603025f81c311fd72b94ceb37091d43029980376d8b2bd1",
    "channel_comparison/other/credential.rs": "f1e2a93989fe539ebf5a703780ed8b9e9ae0fb0f200bc41bb21f3bdb9ad0cf2c",
    "channel_comparison/other/live.rs": "4c1b8d2fce9fd5490f4c4af3442a229dca519d1d5b399f8b6b36f4dffe8e4152",
    "runtime.rs": "a92f31472704658a3e24c02d4180615088c7289c482ff8f008cd3b562b87c1ee",
}
AFTER = {
    "channel_comparison/other.rs": "add45b465a13bcba739b45427ba3cb80fead84a8d331712791c89ee974b12dce",
    "channel_comparison/other/credential.rs": "18e628153f97b9483c3982ed21c7d324f46743ec6d9d68b3994a3742a1b59dd6",
    "channel_comparison/other/live.rs": "090dfb00f3b35056d05eafa4cec5e24f302aee68cffc682e8b6447a3049d4e82",
    "runtime.rs": "c7a529a2f02659a63f62c473a7b9d130af0a4ec26ba3a4b9bc725b4c1c2bc96c",
}

# Reconstruct historical fixture bytes offline. Coordinates are zero-based,
# half-open slices in 6870efcf, applied from bottom to top. Check both
# complete files so a refactor cannot silently change a prior fixture.
_RESTORE = {
    "channel_comparison/other.rs": (
        (
            427,
            429,
            b"        let earliest = now\n            .monotonic\n            .checked_sub(Duration::from_millis(margin_ms))?;\n        (earliest >= state.window?.0).then_some(Ticket {\n",
        ),
        (401, 405, b"        let now = Clock::now();\n"),
        (366, 367, b"            let Some(now) = state.current(self) else {\n"),
        (349, 353, b""),
        (
            280,
            281,
            b"        let now = Clock::now();\n        if now.since(refreshed).is_some_and(|d| d < TTL) {\n",
        ),
        (
            270,
            279,
            b"    fn current(&mut self, owner: &OtherRing) -> Option<Clock> {\n",
        ),
        (254, 255, b"    window: Option<(Instant, Clock)>,\n"),
        (242, 243, b"    issued: Clock,\n"),
        (137, 230, b""),
        (
            133,
            133,
            b"    fn now() -> Self {\n        Self {\n            monotonic: Instant::now(),\n            wall: SystemTime::now(),\n        }\n    }\n\n",
        ),
    ),
    "channel_comparison/other/credential.rs": (
        (
            104,
            107,
            b"    pub(super) fn current(&self, ring: &OtherRing, totals: &Totals) -> Option<Clock> {\n        let now = Clock::now();\n        (now.since(self.refreshed)? < TTL && ring.still_current(totals) && self.key.available())\n",
        ),
        (84, 85, b"    refreshed: Clock,\n"),
        (59, 60, b"    pub(super) window: (Instant, Clock),\n"),
    ),
    "channel_comparison/other/live.rs": (
        (
            113,
            114,
            b"        if !sealed.issued.live_at(access.current(self, &totals)?) {\n",
        ),
        (
            98,
            99,
            b"        if !sealed.issued.live_at(access.current(self, &totals)?) {\n",
        ),
        (77, 78, b"        if !issued.live_at(access.current(self, &totals)?) {\n"),
        (68, 69, b"        let issued = access.current(self, &totals)?;\n"),
        (
            51,
            53,
            b"        aad[61..].copy_from_slice(&wall.as_nanos().to_le_bytes());\n",
        ),
        (45, 46, b"        let mut aad = [0; 77];\n"),
        (
            41,
            44,
            b"        let age = issued.monotonic.checked_duration_since(self.opened)?;\n",
        ),
        (
            28,
            29,
            b"    pub(super) fn live_aad(&self, totals: &Totals, issued: Clock) -> Option<Aad<[u8; 77]>> {\n",
        ),
    ),
    "runtime.rs": (
        (4010, 4013, b""),
        (4005, 4007, b""),
        (4000, 4003, b""),
        (3997, 3999, b""),
        (3963, 3964, b""),
        (
            3953,
            3954,
            b"                && let Some(screen) = recording.lab_screen.take()\n",
        ),
        (3938, 3945, b""),
        (3921, 3923, b""),
        (3916, 3917, b""),
        (3868, 3870, b""),
        (3857, 3859, b""),
        (3833, 3835, b""),
        (3827, 3829, b""),
        (3791, 3811, b""),
        (2942, 2944, b""),
        (2934, 2937, b""),
        (2366, 2370, b""),
        (2361, 2365, b""),
    ),
}


def previous(name, raw):
    assert sha(raw) == AFTER[name]
    lines = raw.splitlines(keepends=True)
    for start, end, old in _RESTORE[name]:
        lines[start:end] = [old]
    result = b"".join(lines)
    assert sha(result) == BEFORE[name]
    return result


def copy_tree(monkeypatch, root):
    monkeypatch.setattr(study.hf, "_source", dict)
    current = study._source()["hf6"]
    for key in current:
        path = root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((study.exp.ROOT / key).read_bytes())
    monkeypatch.setattr(study.exp, "ROOT", root)
    monkeypatch.setattr(study.exp, "LAB", root / "tests-v2/voice_lab")
    assert study._source()["hf6"] == current
    return current


def restore(root, expected, name):
    key = NATIVE + name
    path = root / key
    raw = previous(name, path.read_bytes())
    path.write_bytes(raw)
    expected[key] = sha(raw)


@pytest.mark.parametrize("bits", list(product((False, True), repeat=4)))
def test_clock_and_runtime_are_one_revision(monkeypatch, tmp_path, bits):
    expected = copy_tree(monkeypatch, tmp_path)
    for name, keep in zip(BEFORE, bits, strict=True):
        if not keep:
            restore(tmp_path, expected, name)
    if any(bits) and not all(bits):
        with pytest.raises(Invalid, match="^hf6_raw$"):
            study._source()
    else:
        assert study._source()["hf6"] == expected


@pytest.mark.parametrize("name", BEFORE)
def test_substitution_or_link_cannot_stand_in_for_a_clock_input(
    monkeypatch, tmp_path, name
):
    expected = copy_tree(monkeypatch, tmp_path)
    path = tmp_path / NATIVE / name
    real = path.rename(tmp_path / "saved")
    with pytest.raises(Invalid, match="^hf6_raw$"):
        study._source()
    for target in (real, tmp_path / "missing"):
        path.symlink_to(target)
        with pytest.raises(Invalid, match="^hf6_raw$"):
            study._source()
        path.unlink()
    path.write_bytes(real.read_bytes() + b"\n")
    with pytest.raises(Invalid, match="^hf6_raw$"):
        study._source()
    real.replace(path)
    assert study._source()["hf6"] == expected


@pytest.mark.parametrize("name", ("channel_comparison", "channel_comparison/other"))
def test_check_the_directory_before_opening_a_redirected_clock(
    monkeypatch, tmp_path, name
):
    expected = copy_tree(monkeypatch, tmp_path)
    folder = tmp_path / NATIVE / name
    real = folder.rename(tmp_path / "saved")
    folder.symlink_to(real, target_is_directory=True)
    digest = study.exp.digest

    def check(path):
        assert not path.is_relative_to(folder)
        return digest(path)

    with monkeypatch.context() as guard:
        guard.setattr(study.exp, "digest", check)
        with pytest.raises(Invalid, match="^hf6_raw$"):
            study._source()
    folder.unlink()
    real.replace(folder)
    assert study._source()["hf6"] == expected
