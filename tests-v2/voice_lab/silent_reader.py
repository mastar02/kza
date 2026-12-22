"""Run one CP289 measurement on a fresh CPU engine in an isolated process."""

from multiprocessing import get_context
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np

import decoder_budget as reference
from experiment import Invalid, require
from hybrid_run import encode
import silent_encoder as encoder

cap = reference.cap
cpu = cap.cpu
_LIMIT = 1024 * 1024


def _arguments(root, pcm, arm, width, order):
    require(
        isinstance(root, Path)
        and root.is_absolute()
        and type(arm) is str
        and arm in reference.ARMS
        and type(width) is int
        and width in encoder.WIDTHS
        and type(order) is str
        and order in cap.ORDERS
        and type(pcm) is dict
        and len(pcm) == 22
        and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
        "cp289_args",
    )
    plan = cpu.ct.reads._plan(pcm, order)
    require(all(5120 <= x.size <= 64000 for _, x in plan), "cp289_pcm")


def _measure(root, pcm, arm, width, order):
    _arguments(root, pcm, arm, width, order)
    folder = (
        root / "assets/models" / cpu.ct.nbest.MODEL
        if arm == "base"
        else root / cpu.ct.export.OUT / arm
    )
    start = time.perf_counter_ns()
    model = cpu.cpu.open_model(folder, cap.COMPUTE, threads=reference.THREADS)
    load_ns = time.perf_counter_ns() - start
    rows = encoder.read(model, pcm, order, width)
    peak = cpu._kib(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, sys.platform)
    payload = dict(load_ns=load_ns, rows=rows, rss_kib=peak)
    cpu._validate(payload, pcm, order)
    return payload


def _child(pipe, root, frozen, arm, width, order):
    # A fresh interpreter for every cold load. The parent authenticates
    # the experiment and retains only a bounded, canonical synthetic receipt.
    with pipe:
        with open(os.devnull, "wb") as sink:
            for fd in (1, 2):
                os.dup2(sink.fileno(), fd)
        try:
            pcm = {k: np.frombuffer(v, dtype="<f4") for k, v in frozen}
            raw = encode(_measure(root, pcm, arm, width, order))
            require(0 < len(raw) <= _LIMIT, "cp289_size")
        except Exception:
            raw = b""
        pipe.send_bytes(raw)


def _fresh(root, frozen, arm, width, order):
    ctx = get_context("spawn")
    receiver, sender = ctx.Pipe(duplex=False)
    with receiver, sender:
        child = ctx.Process(
            target=_child, args=(sender, root, frozen, arm, width, order)
        )
        child.start()
        try:
            sender.close()
            require(receiver.poll(300), "cp289_timeout")
            raw = receiver.recv_bytes(_LIMIT)
            child.join(15)
            require(child.exitcode == 0 and raw, "cp289_child")
            return raw
        finally:
            if child.is_alive():
                child.kill()
                child.join()
            child.close()


def acquire(root, pcm, arm, width, order):
    _arguments(root, pcm, arm, width, order)
    frozen = tuple((k, x.tobytes()) for k, x in pcm.items())
    try:
        raw = _fresh(root, frozen, arm, width, order)
        require(type(raw) is bytes and 0 < len(raw) <= _LIMIT, "cp289_size")
        result = cpu.ct.store.record(raw, "cp289_record")
        cpu._validate(result, pcm, order)
        require(encode(result) == raw, "cp289_record")
        return result
    except Exception:
        pass
    raise Invalid("cp289_read") from None
