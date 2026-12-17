from types import SimpleNamespace

import pytest

from experiment import Invalid
from hybrid_run import sha, encode
import wake_alignment_store as timing


@pytest.mark.parametrize(
    "lo,hi", [(4000, 4000), (4000, 3999), (3999, 5000), (4000, 5001), (4000, False)]
)
def test_closed_span(lo, hi):
    with pytest.raises(Invalid):
        timing._bound([5, lo, hi], 5, 4000, 5000)
    with pytest.raises(Invalid):
        timing._bound([4, 4000, 5000], 5, 4000, 5000)
    assert timing._bound((5, 4000, 5000), 5, 4000, 5000) == 5000


def test_bind_and_load_twice(monkeypatch, tmp_path):
    root = tmp_path.resolve()
    root.chmod(0o700)
    e = SimpleNamespace(voice=1, line=SimpleNamespace(role="a"), key="synthetic")
    n = 3240
    bank = [(e, bytes(18000))] * n
    monkeypatch.setattr(timing.fit, "bank", lambda _: bank)
    monkeypatch.setattr(timing.fit.model.dec, "labels", lambda e: (5,))
    spans = [[[5, 4000, 4200]]] * (n - 1) + [None]
    digest = sha(bank[0][1])
    evidence = [
        [i, e.key, digest, row, None if row else "empty"] for i, row in enumerate(spans)
    ]
    producer = "b" * 40
    r = dict(
        count=n,
        pcm_equal=n,
        training_only=True,
        production_authorized_by_report=False,
        pilot=False,
        protocol_sha256=timing.align.PLAN,
        wla2_sha256=timing.fit.pairs.WLA2,
        wn2_sha256=timing.fit.PCM,
        producer=dict(git=producer),
        unaligned=[dict(index=n - 1, cause="empty", role="a", voice=1)],
        aligned=n - 1,
        evidence_sha256=sha(encode(evidence)),
    )
    raw = timing._encode(spans, r)
    a, b = (root / p for p in timing.OUTPUTS)
    timing.store.publish(a, raw)
    pin = sha(raw)
    with pytest.raises(Invalid):
        timing.load(root, pin, producer)
    timing.store.publish(b, raw)
    assert timing.load(root, pin, producer)[1:] == (spans, r)
    with pytest.raises(Invalid):
        timing.load(root, pin, "a" * 40)
    spans[1] = [[5, 4000, 4201]]
    with pytest.raises(Invalid):
        timing._validate(spans, r, bank)
    b.write_bytes(timing._encode(spans, r))
    with pytest.raises(Invalid):
        timing.load(root, pin, producer)
