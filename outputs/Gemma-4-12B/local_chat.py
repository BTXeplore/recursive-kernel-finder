"""Start or stop this workspace's loopback-only Gemma chat server on Windows."""
import argparse
import ctypes as ct
from ctypes import wintypes as wt
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.request import urlopen
import webbrowser

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "runtime"
EXE = RUNTIME / "llama-server.exe"
MODEL = ROOT / "models/gemma-4-12b-it-qat-q4_0.gguf"
DRAFT = ROOT / "models/mtp-gemma-4-12b-it-Q8_0.gguf"
STATE = ROOT / "state"
RECORD = STATE / "server.json"
ALIAS = "Gemma-4-12B-local"


def process_identity(pid):
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
    kernel.OpenProcess.restype = wt.HANDLE
    kernel.CloseHandle.argtypes = [wt.HANDLE]
    kernel.QueryFullProcessImageNameW.argtypes = [wt.HANDLE, wt.DWORD, wt.LPWSTR, ct.POINTER(wt.DWORD)]
    kernel.GetProcessTimes.argtypes = [wt.HANDLE] + [ct.POINTER(wt.FILETIME)] * 4
    h = kernel.OpenProcess(0x1000, False, pid)
    if not h:
        return None
    try:
        length = wt.DWORD(32768)
        name = ct.create_unicode_buffer(length.value)
        times = [wt.FILETIME() for _ in range(4)]
        if not kernel.QueryFullProcessImageNameW(h, 0, name, ct.byref(length)):
            return None
        if not kernel.GetProcessTimes(h, *(ct.byref(t) for t in times)):
            return None
        if Path(name.value).resolve() != EXE.resolve():
            return None
        return (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
    finally:
        kernel.CloseHandle(h)


def current():
    try:
        rec = json.loads(RECORD.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return None
    return rec if process_identity(rec["pid"]) == rec["created"] else None


def port_for_chat():
    for port in range(18126, 18176):
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError("No available local port in 18126-18175")


def start():
    rec = current()
    if rec:
        return rec
    STATE.mkdir(exist_ok=True)
    port = port_for_chat()
    tuned = json.loads((ROOT / "profile.json").read_text(encoding="utf-8"))
    args = [str(EXE), "-m", str(MODEL), "--model-draft", str(DRAFT), "--spec-type", "draft-mtp",
            "--spec-draft-n-max", str(tuned["draft_max"]), "--spec-draft-backend-sampling",
            "-c", "8192", "-np", "1", "-ngl", "auto", "--fit", "on", "--fit-target", "1536",
            "-fa", "on", "-b", "512", "-ub", "256", "-t", "8", "--cache-ram", "256",
            "--reasoning", "on", "--host", "127.0.0.1", "--port", str(port), "--alias", ALIAS,
            "--sleep-idle-seconds", "600"]
    if tuned["target_gpu_sampling"]:
        args.append("--backend-sampling")
    with (STATE / "server.log").open("ab", buffering=0) as log:
        p = subprocess.Popen(args, cwd=RUNTIME, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                             creationflags=subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP)
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(360):
            if p.poll() is not None:
                raise RuntimeError(f"Model server exited with status {p.returncode}. See {STATE / 'server.log'}")
            try:
                with urlopen(url + "/health", timeout=1) as response:
                    healthy = json.load(response).get("status") == "ok"
                if healthy: break
            except (OSError, ValueError):
                pass
            time.sleep(0.4)
        else:
            raise RuntimeError("Model loading timed out. See the server log.")
        created = process_identity(p.pid)
        if created is None:
            raise RuntimeError("Unable to verify the new server's process identity")
        rec = {"pid": p.pid, "created": created, "url": url}
        temp = RECORD.with_suffix(".tmp")
        temp.write_text(json.dumps(rec), encoding="utf-8")
        temp.replace(RECORD)
        return rec
    except BaseException:
        if p.poll() is None: p.terminate()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "stop", "status"))
    parser.add_argument("--open", action="store_true", help="Open the local chat in the default browser")
    args = parser.parse_args()
    STATE.mkdir(exist_ok=True)
    # Serialize launches and shutdowns. Windows releases the lock on process exit.
    import msvcrt
    with (STATE / "control.lock").open("a+b") as lock:
        if not lock.seek(0, 2):
            lock.write(b"0")
            lock.flush()
        deadline = time.monotonic() + 160
        while True:
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                if time.monotonic() >= deadline: raise RuntimeError("Another start or stop is still in progress")
                time.sleep(.25)
        if args.action == "start":
            rec = start()
            print(rec["url"])
            if args.open: webbrowser.open(rec["url"])
        elif args.action == "status":
            rec = current()
            print(rec["url"] if rec else "Stopped")
        else:
            rec = current()
            if rec:
                subprocess.run(["taskkill", "/PID", str(rec["pid"]), "/F"], check=True,
                               creationflags=subprocess.CREATE_NO_WINDOW, stdout=subprocess.DEVNULL)
                for _ in range(40):
                    if process_identity(rec["pid"]) is None: break
                    time.sleep(.1)
            RECORD.unlink(missing_ok=True)
            print("Stopped")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)
