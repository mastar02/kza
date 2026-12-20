"""FT70-S. Scripted COMMAND replies for the synthetic FJ2 fixture only.

The runner authenticates the book and its derivation from native S16 and two
left-padded views. A wire request has no case identifier. Serve by exact PCM,
then reject any cross-case use on joining the trace. A match proves delivery
of the specified script. It cannot establish speech accuracy or permission.
"""

import asyncio
from collections import Counter, defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
import re
import time
from types import SimpleNamespace

from google.protobuf.message import DecodeError
from google.protobuf.unknown_fields import UnknownFieldSet
import grpc
import numpy as np

import activity_pcm
import delivery_echo
from experiment import Invalid, require
from hybrid_run import encode, sha
import journey_asr as uds
from journey_effects_house import fields
import journey_inputs
import journey_join as rpc
import journey_run as run

MODEL = "ft70-script"
SCHEMA = "nexa-ft70-script-v1"
_ID = re.compile(r"(?:tune|guard|holdout)-[0-9]-[0-9]{3}-[0-9]")
_PAD = {"native": 0, "left160": 2560, "left320": 5120}
_MAX = 112000 + max(_PAD.values())
_FLAGS = ("include_literal_probe", "spanish_pair_recipe")
_INPUTS = {"pcm_f32le", "sample_rate", "mode", "language", "beam_size"}


def _book(book):
    """Freeze the small script before publishing the socket, never retain PCM."""
    with run._evidence():
        require(type(book) is dict and 3 <= len(book) <= 240, "ft70s_batch")
        frozen, sizes, groups = {}, {}, defaultdict(set)
        for key, item in book.items():
            fields(item, "id samples profile read")
            case, size, profile = item["id"], item["samples"], item["profile"]
            require(
                rpc._digest(key)
                and type(case) is str
                and _ID.fullmatch(case)
                and rpc._uint(size)
                and type(profile) is str
                and profile in _PAD,
                "ft70s_position",
            )
            native = size - _PAD[profile]
            require(
                0 < native <= 112000
                and native % 1280 == 0
                and sizes.setdefault(case, native) == native
                and profile not in groups[case],
                "ft70s_geometry",
            )
            groups[case].add(profile)
            fields(item["read"], "text avg_logprob compression_ratio no_speech_prob")
            frozen[key] = dict(item, read=delivery_echo._read(item["read"]))
        require(
            all(profiles == _PAD.keys() for profiles in groups.values()),
            "ft70s_profiles",
        )
        return frozen, sha(encode(book))


def _counts(calls):
    counts = Counter(r["status"] for r in calls)
    result = dict(
        ok=counts["OK"],
        unknown=counts["NOT_FOUND"],
        cancelled=counts["CANCELLED"],
        pending=counts["PENDING"],
    )
    return dict(result, error=len(calls) - sum(result.values()))


def _request(payload):
    from nexa_ml.pb import ml_pb2 as pb

    request = pb.TranscribeRequest.FromString(payload)
    raw = request.pcm_f32le
    require(
        request.mode == pb.STT_MODE_COMMAND
        and request.language == "es"
        and request.beam_size == uds.BEAM
        and request.sample_rate == uds.RATE
        and all(f.name in _INPUTS for f, _ in request.ListFields())
        and not len(UnknownFieldSet(request))
        and 0 < len(raw) <= _MAX * 4
        and len(raw) % 4 == 0,
        "ft70s_request",
    )
    activity_pcm._units(np.frombuffer(raw, "<f4"), publication=False)
    return request


class _Service:
    def __init__(self, runtime, book):
        self.path = runtime / "asr.sock"
        self._book, self._pin = _book(book)
        self._native = {
            e["id"]: d for d, e in self._book.items() if e["profile"] == "native"
        }
        self._calls = []

    def snapshot(self):
        calls = [c.copy() for c in self._calls]
        return dict(
            schema=SCHEMA,
            model_id=MODEL,
            book_sha256=self._pin,
            calls=calls,
            counts=_counts(calls),
        )

    async def _transcribe(self, payload, context):
        from nexa_ml.pb import ml_pb2 as pb

        started = time.perf_counter_ns()
        call = dict(
            index=len(self._calls),
            status="PENDING",
            elapsed_ns=None,
            **dict.fromkeys((*uds.OPTIONS, *_FLAGS, *uds.RESULT)),
        )
        self._calls.append(call)
        try:
            try:
                request = _request(payload)
            except (DecodeError, Invalid, ValueError):
                await context.abort(
                    grpc.StatusCode.INVALID_ARGUMENT, "invalid FT70 request"
                )
            call.update(
                uds.describe(request), **{k: getattr(request, k) for k in _FLAGS}
            )
            item = self._book.get(call["pcm_sha256"])
            if item is None:
                await context.abort(grpc.StatusCode.NOT_FOUND, "unscripted PCM")
            if item["samples"] * 4 != call["pcm_bytes"]:
                await context.abort(
                    grpc.StatusCode.INVALID_ARGUMENT, "unexpected PCM length"
                )
            # Rereads may arrive before native. Bind the suffix to the native
            # digest in the authenticated script, never to an earlier call.
            offset = 4 * _PAD[item["profile"]]
            if offset:
                raw = request.pcm_f32le
                if (
                    not raw.startswith(bytes(offset))
                    or sha(memoryview(raw)[offset:]) != self._native[item["id"]]
                ):
                    await context.abort(
                        grpc.StatusCode.INVALID_ARGUMENT, "invalid PCM profile"
                    )
            reply = pb.TranscribeResponse(model_id=MODEL, latency_ms=0, **item["read"])
            call.update(
                status="OK",
                model_id=MODEL,
                worker_ms=0,
                text_sha256=sha(reply.text.encode()),
                **{k: getattr(reply, k) for k in rpc.SCORES},
            )
            return reply
        except (asyncio.CancelledError, GeneratorExit):
            call["status"] = "CANCELLED"
            raise
        except grpc.aio.AbortError:
            call["status"] = (context.code() or grpc.StatusCode.UNKNOWN).name
            raise
        except Exception:
            call["status"] = "INTERNAL"
            await context.abort(grpc.StatusCode.INTERNAL, "script unavailable")
        finally:
            call["elapsed_ns"] = time.perf_counter_ns() - started


@asynccontextmanager
async def serve(runtime: Path, book):
    """Bind only Transcribe in the caller's empty private /tmp/fj1-xxxxxxxx."""
    require(isinstance(runtime, Path), "ft70s_directory")
    with uds.directory(runtime) as fd:
        service = _Service(runtime, book)
        limits = SimpleNamespace(max_audio_seconds=_MAX / uds.RATE)
        try:
            async with uds.endpoint(service, fd, limits):
                yield service
        finally:
            service._book.clear()


def _lookup(request, book):
    digest, size = request
    item = book.get(digest)
    require(
        size <= _MAX and size % 1280 == 0 and (item is None or item["samples"] == size),
        "ft70s_length",
    )
    return item


def _result(body, item, *, server):
    require(item is not None, "ft70s_unscripted")
    if server:
        model, ms, digest = body["model_id"], body["worker_ms"], body["text_sha256"]
    else:
        require(body.keys() == rpc.END and type(body["text"]) is str, "ft70s_end")
        model, ms, digest = (
            body["model"],
            body["latency_ms"],
            sha(body["text"].encode()),
        )
    script = item["read"]
    quality = rpc._quality(body, server)
    require(
        model == MODEL
        and rpc._uint(ms)
        and ms == 0
        and digest == sha(script["text"].encode())
        and quality == rpc._quality(script, True),
        "ft70s_response",
    )
    return digest, ms, quality


def _server(snapshot, book, pin):
    fields(snapshot, "schema model_id book_sha256 calls counts")
    calls = snapshot["calls"]
    require(
        snapshot["schema"] == SCHEMA
        and snapshot["model_id"] == MODEL
        and snapshot["book_sha256"] == pin
        and type(calls) is list
        and len(calls) <= 2048 * (len(book) // 3),
        "ft70s_snapshot",
    )
    observed = defaultdict(list)
    for i, c in enumerate(calls):
        require(
            type(c) is dict
            and c.keys() == rpc.CALL.union(_FLAGS)
            and rpc._uint(c["index"])
            and c["index"] == i
            and rpc._uint(c["elapsed_ns"])
            and c["elapsed_ns"] > 0
            and c["include_literal_probe"] is False
            and rpc._uint(c["spanish_pair_recipe"])
            and c["spanish_pair_recipe"] == 0,
            "ft70s_call",
        )
        request = rpc._request(c, True)
        item = _lookup(request, book)
        if item is None:
            require(
                c["status"] == "NOT_FOUND" and all(c[f] is None for f in rpc.RESULT),
                "ft70s_unknown",
            )
            reply = None
        else:
            require(c["status"] == "OK", "ft70s_status")
            reply = _result(c, item, server=True)
        observed[request].append((i, reply))
    counts = snapshot["counts"]
    require(
        type(counts) is dict
        and counts == _counts(calls)
        and all(map(rpc._uint, counts.values())),
        "ft70s_counts",
    )
    return observed


def _trace(row, book, requested):
    """Use the FJ1 event grammar with an independent, script-only result type."""
    require(
        type(row) is dict
        and row["schema"] == journey_inputs.SCHEMA
        and type(row["events"]) is list
        and len(row["events"]) <= 2048,
        "ft70s_trace",
    )
    attempts = {}
    previous = 0
    for i, event in enumerate(row["events"]):
        fields(event, "event body us")
        kind, body = event["event"], event["body"]
        require(type(kind) is str, "ft70s_event")
        if kind == "excluded_mode":
            require(type(body) is int and body != 1, "ft70s_mode")
        if kind not in ("asr", "asr_end"):
            continue
        require(rpc._uint(event["us"]) and previous <= event["us"], "ft70s_time")
        previous = event["us"]
        if kind == "asr":
            request = rpc._request(body, False)
            item = _lookup(request, book)
            a = attempts[i] = rpc._Attempt(i, request)
            if item is None:
                a.reasons.append("unknown_pcm")
            else:
                require(item["id"] == row["case"]["id"], "ft70s_cross_case")
            requested[request].append(a)
            continue
        require(type(body) is dict and rpc._uint(body.get("start")), "ft70s_reference")
        a = attempts.get(body["start"])
        require(a is not None and a.finish is None, "ft70s_reference")
        a.finish = i
        if "error" in body:
            fields(body, "start error")
            code = body["error"]
            require(rpc._uint(code) and 0 < code < len(rpc.CODES), "ft70s_error")
            a.reasons.append("client_" + rpc.CODES[code].lower())
        else:
            a.reply = _result(body, _lookup(a.key, book), server=False)
    return list(attempts.values())


def join(rows, snapshot, book):
    """Bind one ordered attempt list per row. Never recover lost text from book."""
    with run._evidence():
        frozen, pin = _book(book)
        require(type(rows) is list and 1 <= len(rows) <= 80, "ft70s_rows")
        ids = [row["case"]["id"] for row in rows]
        require(
            len(set(ids)) == len(ids)
            and set(ids) == {x["id"] for x in frozen.values()},
            "ft70s_cases",
        )
        observed = _server(snapshot, frozen, pin)
        requested = defaultdict(list)
        groups = [_trace(row, frozen, requested) for row in rows]
        require(
            observed.keys() <= requested.keys()
            and len(dict(requested.keys())) == len(requested),
            "ft70s_external",
        )
        for key, attempts in requested.items():
            records = observed.get(key, ())
            # A complete serial repeat of this exact deterministic request
            # has a forced order. Concurrent repeats and transport losses
            # retain the original ambiguity analysis.
            if (
                len(records) == len(attempts)
                and all(a.reply is not None for a in attempts)
                and all(
                    prev.finish < nxt.start for prev, nxt in zip(attempts, attempts[1:])
                )
            ):
                for a, (index, reply) in zip(attempts, records, strict=True):
                    require(reply == a.reply, "ft70s_mismatch")
                    a.call = index
            else:
                rpc._resolve(attempts, records, snapshot["calls"])
        rpc._order(groups, observed)
        return [[a.result() for a in attempts] for attempts in groups]
