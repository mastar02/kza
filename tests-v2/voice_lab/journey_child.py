"""LP5-C. FJ1's exact native test, with accounting for this child only."""

import asyncio
import hashlib
import os
import re
import signal
import subprocess
import sys
import time

from experiment import Invalid, require
import journey_identity as provenance
import journey_inputs as src
from journey_run import CLOCK, DONE

SWITCH = "journey::live_synthetic_switch"


async def _output(pipe, count):
    stream = asyncio.StreamReader(limit=4096)
    transport, _ = await asyncio.get_running_loop().connect_read_pipe(
        lambda: asyncio.StreamReaderProtocol(stream), pipe
    )
    transcript = hashlib.sha256()
    lines = results = 0
    try:
        async for line in stream:
            lines += 1
            require(lines <= 512 and len(line) <= 4096, "fj_stdout")
            transcript.update(line)
            token = line.rstrip(b"\r\n")
            if token.startswith(b"test result:"):
                require(DONE.fullmatch(token), "fj_native")
                results += 1
            progress = re.fullmatch(rb"FJ1 complete ([1-9][0-9]?)", token)
            if progress:
                done = int(progress[1])
                require(done <= count, "fj_native")
                if done % 8 == 0:
                    print("journey", done, file=sys.stderr, flush=True)
    except (ValueError, asyncio.LimitOverrunError):
        raise Invalid("fj_stdout") from None
    finally:
        transport.close()
    return transcript.hexdigest(), results


async def _reap(child):
    # Never use poll(), wait(), send_signal() or an asyncio child watcher:
    # any of those could reap the PID without collecting its own rusage.
    while True:
        try:
            pid, status, usage = os.wait4(child.pid, os.WNOHANG)
        except ChildProcessError:
            # Lost ownership. Use the same dead-state sentinel as Popen's
            # finalizer so neither cleanup nor __del__ retries a recycled PID.
            child.returncode = sys.maxsize
            raise
        if pid:
            child.returncode = os.waitstatus_to_exitcode(status)
            return usage
        # Only reached after pipe EOF or a forced stop. The process may
        # have closed both descriptors without actually finishing.
        await asyncio.sleep(0.002)


async def _abort(child):
    # The leader has not been reaped. A descendant holding the write end
    # cannot force us to signal a recycled process group after EOF.
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError:
        # Darwin may reject signalling a group of zombies.
        try:
            os.kill(child.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass

    # SIGKILL has already been delivered. Keep ownership through wait4 even
    # if the kernel takes time to finish the child. The outer campaign owns
    # the hard stop, not an independent timer that can abandon the PID here.
    cancelled = False
    while True:
        try:
            await _reap(child)
            break
        except asyncio.CancelledError:
            # A second cancellation must not abandon a waitable child.
            cancelled = True
    if cancelled:
        raise asyncio.CancelledError


async def native(binary, runtime, env, count, *, test=src.TEST):
    """Run one caller-authenticated synthetic block; the caller bounds fan-out."""
    require(type(count) is int and 1 <= count <= 80, "fj_batch")
    src.wire_schema(test)
    return await _spawn(binary, runtime, env, count, test)


async def design(binary, runtime, env, count):
    """Run only the blind VD54 test, without expanding the FJ1 contract."""
    require(type(count) is int and 1 <= count <= 80, "fj_batch")
    return await _spawn(
        binary, runtime, env, count, "journey::live_synthetic_voice_design"
    )


async def switch(binary, runtime, env, count):
    """Only the IN614 pilot or a complete block, outside the FJ1 wire schema."""
    require(type(count) is int and count in (4, 24), "fj_batch")
    return await _spawn(binary, runtime, env, count, SWITCH)


async def _spawn(binary, runtime, env, count, test):
    require(
        type(test) is str
        and test
        in (src.TEST, src.MARGIN_TEST, "journey::live_synthetic_voice_design", SWITCH),
        "fj_binary",
    )
    start = time.perf_counter_ns()
    try:
        # Synchronous spawn makes ownership unambiguous before the first
        # cancellation point. Only the output pipe belongs to asyncio.
        child = subprocess.Popen(
            [
                str(binary),
                "--ignored",
                "--exact",
                test,
                "--test-threads=1",
                "--nocapture",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=runtime,
            start_new_session=True,
            bufsize=0,
        )
        try:
            async with asyncio.timeout(120 + 60 * count):
                digest, results = await _output(child.stdout, count)
                usage = await _reap(child)
        finally:
            child.stdout.close()
            if child.returncode is None:
                await _abort(child)
    except TimeoutError:
        raise Invalid("fj_timeout") from None
    except (OSError, subprocess.SubprocessError, TypeError, ValueError, OverflowError):
        raise Invalid("fj_native") from None

    require(child.returncode == 0 and results == 1, "fj_native")
    report = dict(
        wall_ns=time.perf_counter_ns() - start,
        clock=CLOCK,
        cpu_user_s=usage.ru_utime,
        cpu_sys_s=usage.ru_stime,
        child_peak_rss_kib=(usage.ru_maxrss + 1023) // 1024
        if sys.platform == "darwin"
        else usage.ru_maxrss,
        stdout_sha256=digest,
    )
    provenance.native(report, CLOCK)
    return report
