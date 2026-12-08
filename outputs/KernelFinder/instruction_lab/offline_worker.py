"""Local-only Windows driver. Run a frozen snapshot with python -I -S -B."""

import argparse
import ctypes
import hashlib
import os
import sys
import time
import traceback
from ctypes import wintypes as wt
from datetime import UTC, datetime
from pathlib import Path


def limit_windows(cap):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    ptr = ctypes.c_size_t

    class Basic(ctypes.Structure):
        _fields_ = [
            ("proc_time", ctypes.c_int64),
            ("job_time", ctypes.c_int64),
            ("flags", wt.DWORD),
            ("min_ws", ptr),
            ("max_ws", ptr),
            ("active", wt.DWORD),
            ("affinity", ptr),
            ("priority", wt.DWORD),
            ("scheduling", wt.DWORD),
        ]

    class Extended(ctypes.Structure):
        _fields_ = [
            ("basic", Basic),
            ("io", ctypes.c_uint64 * 6),
            ("proc_memory", ptr),
            ("job_memory", ptr),
            ("peak_proc", ptr),
            ("peak_job", ptr),
        ]

    def fn(name, result, *args):
        f = getattr(kernel, name)
        f.restype, f.argtypes = result, list(args)
        return f

    def ok(value):
        if not value:
            raise ctypes.WinError(ctypes.get_last_error())
        return value

    proc = fn("GetCurrentProcess", wt.HANDLE)()
    handle = ok(fn("CreateJobObjectW", wt.HANDLE, wt.LPVOID, wt.LPCWSTR)(None, None))
    spec = Extended()
    spec.basic.flags = 0x108  # ACTIVE_PROCESS | PROCESS_MEMORY
    spec.basic.active = 1
    spec.proc_memory = cap
    ok(
        fn(
            "SetInformationJobObject",
            wt.BOOL,
            wt.HANDLE,
            ctypes.c_int,
            wt.LPVOID,
            wt.DWORD,
        )(handle, 9, ctypes.byref(spec), ctypes.sizeof(spec))
    )
    ok(fn("AssignProcessToJobObject", wt.BOOL, wt.HANDLE, wt.HANDLE)(handle, proc))
    ok(fn("SetPriorityClass", wt.BOOL, wt.HANDLE, wt.DWORD)(proc, 0x4000))
    get_aff = fn(
        "GetProcessAffinityMask",
        wt.BOOL,
        wt.HANDLE,
        ctypes.POINTER(ptr),
        ctypes.POINTER(ptr),
    )
    mask, system = ptr(), ptr()
    ok(get_aff(proc, ctypes.byref(mask), ctypes.byref(system)))
    one = 1 << (mask.value.bit_length() - 1)
    ok(fn("SetProcessAffinityMask", wt.BOOL, wt.HANDLE, ptr)(proc, one))
    ok(get_aff(proc, ctypes.byref(mask), ctypes.byref(system)))
    if mask.value != one:
        raise RuntimeError("CPU affinity not applied")
    # The OS closes this process-owned job handle at exit.
    return {
        "windows_job_process_limit": 1,
        "windows_job_commit_bytes": cap,
        "cpu_affinity_mask": hex(one),
        "priority": "below_normal",
    }


def restrict_writes(directory):
    def within(path):
        return (
            isinstance(path, (str, bytes, os.PathLike))
            and Path(os.fsdecode(path)).resolve().parent == directory
        )

    def hook(event, args):
        if event.startswith(
            (
                "socket.",
                "subprocess.",
                "ctypes.dlopen",
                "ctypes.dlsym",
                "os.spawn",
                "os.exec",
                "os.startfile",
            )
        ) or event in (
            "os.system",
            "os.link",
            "os.symlink",
            "os.mkdir",
            "os.rmdir",
            "os.chdir",
            "os.chmod",
            "os.truncate",
            "_winapi.CreateProcess",
        ):
            raise PermissionError(event)
        if event == "open":
            path, _mode, flags = args
            if flags & (
                os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
            ) and not within(path):
                raise PermissionError("write outside the result directory")
        if event == "os.rename" and not (within(args[0]) and within(args[1])):
            raise PermissionError("rename outside the result directory")
        if event == "os.remove" and not within(args[0]):
            raise PermissionError("remove outside the result directory")

    sys.addaudithook(hook)
    for key, args in (
        ("socket.connect", (None, None)),
        ("subprocess.Popen", ("", (), None, None)),
        ("open", (str(directory.parent / "blocked"), "w", os.O_CREAT)),
    ):
        try:
            sys.audit(key, *args)
        except PermissionError:
            continue
        raise RuntimeError("missing local worker restriction")


class Done(Exception):
    pass


def utc(value):
    return datetime.fromtimestamp(value, UTC).isoformat()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument(
        "--seconds",
        required=True,
        type=int,
        choices=range(1, 21601),
        metavar="1..21600",
    )
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--exclude", type=int, nargs=2, metavar=("BEGIN", "END"))
    parser.add_argument("--max-rounds", type=int)
    args = parser.parse_args()
    if not sys.flags.isolated or not sys.flags.no_site or not sys.dont_write_bytecode:
        raise RuntimeError("launch the frozen worker with -I -S -B")
    if args.offset < 0 or (args.max_rounds is not None and args.max_rounds < 1):
        raise ValueError("invalid study range")
    if args.exclude and not 0 <= args.exclude[0] <= args.exclude[1]:
        raise ValueError("invalid quarantined pilot interval")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from instruction_lab import offline_campaign as campaign

    directory = args.directory.resolve()
    directory.mkdir(exist_ok=False)
    start = time.time()
    steady = time.monotonic()
    deadline = start + args.seconds
    status = {
        "pid": os.getpid(),
        "started_utc": utc(start),
        "deadline_utc": utc(deadline),
        "requested_seconds": args.seconds,
        "offset": args.offset,
        "excluded_interval": args.exclude,
        "state": "starting",
    }
    journal = directory / "cases.jsonl.gz"
    totals = {}
    ablations = selections = 0
    stop_reason = "exhausted"
    max_journal = 48 * 1024 * 1024

    def snapshot(state):
        status.update(
            state=state,
            as_of_utc=utc(time.time()),
            elapsed_seconds=round(time.monotonic() - steady, 3),
            cpu_seconds=round(time.process_time(), 3),
            ablation_cases=ablations,
            selection_cases=selections,
            journal_bytes=journal.stat().st_size if journal.exists() else 0,
        )
        campaign.atomic(directory / "totals.json", totals)
        campaign.atomic(directory / "status.json", status)

    def check():
        if time.monotonic() - steady >= args.seconds or time.time() >= deadline:
            raise Done("deadline")
        if (directory / "STOP").is_file():
            raise Done("stopped")
        if journal.exists() and journal.stat().st_size >= max_journal - 262144:
            raise Done("disk_budget")

    try:
        status["limits"] = limit_windows(192 * 1024**2)
        restrict_writes(directory)
        graphs = {n: campaign.la.decoder(args.source, n) for n in (1, 2, 3, 4)}
        status["source_sha256"] = hashlib.sha256(
            campaign.la.source_bytes(args.source)
        ).hexdigest()
        status["flags"] = {
            "isolated": True,
            "site": False,
            "bytecode": False,
            "network_process_and_external_write_checks": "passed",
            "journal_cap_bytes": max_journal,
        }
        snapshot("running")
        i = args.offset
        while i < campaign.SELECTION_LIMIT:
            check()
            if args.max_rounds and i - args.offset >= args.max_rounds:
                stop_reason = "requested_rounds"
                break
            if args.exclude and args.exclude[0] <= i < args.exclude[1]:
                i = args.exclude[1]
                continue

            def keep(row):
                campaign.record(journal, row)
                campaign.accumulate(totals, row)

            if i < len(campaign.GRID):
                row = campaign.ablate(i, graphs, check)
                keep(row)
                ablations += 1
                snapshot("running")
            row = campaign.selection(
                i, check, physical_replay=(i % 32 in (0, 9, 18, 27))
            )
            keep(row)
            selections += 1
            if row.get("program"):
                pct = 1 - row["costs"]["generated"] / row["costs"][row["strongest"]]
                if pct > status.get("best_proxy_gain", -1):
                    status["best_proxy_gain"] = pct
                    campaign.atomic(directory / "best-proxy.json", row)
            snapshot("running")
            i += 1
    except Done as exc:
        stop_reason = str(exc)
    except Exception:
        status["error"] = traceback.format_exc()
        snapshot("failed")
        raise
    snapshot(stop_reason)


if __name__ == "__main__":
    main()
