"""WLA4. Greedy decoding with the adaptation on silence subtracted.

The caller supplies the frozen WLA2 adapter and the encoded silence control.
Every lane follows the same generated prefix. No labels, texts or proposed
tokens enter the decoder. Outputs are synthetic laboratory hypotheses only.
"""

from __future__ import annotations

from experiment import require
import whisper_cache as cache
import whisper_greedy as original
import whisper_lowrank as model

ARMS = ("base", "wla2", "residual")


def _check(torch, value, shape, dtype, reason):
    require(
        torch.is_tensor(value)
        and tuple(value.shape) == shape
        and value.device.type == "cpu"
        and value.dtype == dtype
        and torch.isfinite(value).all().item(),
        reason,
    )


def _subtract(torch, signal, adapted_silence, base_silence):
    # Evaluate both exact identities before subtraction. Even FP64 can lose
    # the smaller term in a - (a - b), changing a near tie into an exact tie.
    if torch.equal(signal, adapted_silence):
        return base_silence
    if torch.equal(adapted_silence, base_silence):
        return signal
    scores = signal - (adapted_silence - base_silence)
    _check(torch, scores, (1, model.VOCAB), torch.float32, "wla4_residual")
    return scores


def _advance(net, lanes, states, current):
    torch = net.torch
    logits = []
    for i, (adapted, matrix) in enumerate(lanes):
        net.adapter.active = adapted
        out = net.decoder(
            input_ids=current,
            encoder_hidden_states=matrix,
            use_cache=True,
            cache=states[i],
        )
        state = out.cache
        require(
            state is not None
            and all(state is not s for j, s in enumerate(states) if j != i),
            "wla4_cache",
        )
        states[i] = state
        _check(
            torch,
            out.last_hidden_state,
            (1, current.shape[1], model.D),
            torch.bfloat16,
            "wla4_state",
        )
        scores = net.output(out.last_hidden_state[:, -1, :]).float()
        _check(torch, scores, (1, model.VOCAB), torch.float32, "wla4_logits")
        require(net.adapter.active is adapted, "wla4_adapter")
        logits.append(scores)
    return logits[0] if len(lanes) == 1 else _subtract(torch, *logits)


def greedy(net, hidden, silence, arm):
    """Return a list of token IDs including EOS if generated within the limit.

    Both matrices have shape (1, 1500, 1280) and CPU BF16 dtype. The decoder
    is used exclusively for this call. Only the adapter switch is changed.
    """
    require(type(arm) is str and arm in ARMS, "wla4_arm")
    torch = net.torch
    for matrix in (hidden, silence):
        _check(torch, matrix, (1, *cache.SHAPE), torch.bfloat16, "wla4_input")
    lanes = [(arm != "base", hidden)]
    if arm == "residual":
        lanes.extend([(True, silence), (False, silence)])
    states = [None] * len(lanes)
    ids = []
    active = net.adapter.active
    with torch.no_grad():
        try:
            current = torch.tensor([model.PREFIX], dtype=torch.long)
            for j in range(model.LIMIT):
                scores = _advance(net, lanes, states, current)
                # Suppress only after combining finite FP32 logits.
                scores[:, model.END + 1 :] = -torch.inf
                scores[:, net.suppressed] = -torch.inf
                if not j:
                    scores[:, net.begin] = -torch.inf
                current = scores.argmax(dim=-1, keepdim=True)
                token = current.item()
                ids.append(token)
                if token == model.END:
                    break
            original._tokens(ids, net.suppressed, net.begin)
            return ids
        finally:
            net.adapter.active = active


def predict(net, matrices, silence, *, reverse=False):
    """Yield one mapping per input in caller order. Reverse only the arms."""
    require(type(reverse) is bool, "wla4_order")
    arms = ARMS[::-1] if reverse else ARMS
    for hidden in matrices:
        yield {arm: greedy(net, hidden, silence, arm) for arm in arms}
