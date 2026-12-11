"""Lease specific GPUs on the assigned node and restore their original holders."""

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import threading
import time


NODE = "rjob-a675255a49f6ff43-f61eb500bddbbf61-0"
SCRIPT = "train_yinlian_debug.py"
SCRIPT_SHA = "2d48364f6e1057c2d9400eb3265ee332547bfc0c0acb978246b220c0531776ef"
ACTIVATE = "/mnt/shared-storage-user/tangjia/miniconda3/bin/activate"
HOLDER_CWD = "/mnt/shared-storage-user/tangjia"
MAX_COLD_START_S = 600
LOW_UTILIZATION_S = 30 * 60
RESTORE_LIMIT_S = 55
OWNED = {}


def register_gpu_process(pid, *, group=False):
    OWNED[pid] = group


def unregister_gpu_process(pid):
    OWNED.pop(pid, None)


def install_signal_handlers():
    def interrupt(signum, _frame):
        for pid, group in tuple(OWNED.items()):
            try:
                (os.killpg if group else os.kill)(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        raise KeyboardInterrupt(f"GPU job interrupted by signal {signum}")
    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, interrupt)


def query(kind, fields):
    rows = subprocess.check_output(
        ["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"], text=True,
    ).splitlines()
    return [tuple(field.strip() for field in row.split(",")) for row in rows if row.strip()]


def cards():
    if socket.gethostname() != NODE:
        raise RuntimeError("Unexpected GPU node")
    rows = query("gpu", "index,uuid,name,memory.used,utilization.gpu")
    if len(rows) != 4 or any(i != str(n) or "H200" not in name
                             for n, (i, _, name, _, _) in enumerate(rows)):
        raise RuntimeError("Expected precisely the four assigned H200s")
    return {int(i): (uuid, int(memory), int(util)) for i, uuid, _, memory, util in rows}


def compute_processes():
    return Counter(uuid for (uuid,) in query("compute-apps", "gpu_uuid"))


@dataclass(frozen=True)
class Holder:
    pid: int
    argv: tuple
    cwd: Path
    executable: str
    env: dict = field(repr=False)


def argv_for(proc):
    return tuple(os.fsdecode(part) for part in (proc / "cmdline").read_bytes().split(b"\0") if part)


def holders(indices):
    found = {}
    for proc in Path("/proc").iterdir():
        if not proc.name.isdecimal():
            continue
        try:
            argv = argv_for(proc)
            if len(argv) != 3 or Path(argv[1]).name != SCRIPT or argv[2] not in {str(i) for i in indices}:
                continue
            index = int(argv[2])
            cwd = (proc / "cwd").resolve(strict=True)
            script = (cwd / argv[1]).resolve(strict=True)
            if hashlib.sha256(script.read_bytes()).hexdigest() != SCRIPT_SHA:
                continue
            if index in found:
                raise RuntimeError(f"Multiple holder processes claim GPU {index}")
            env = dict(os.fsdecode(pair).split("=", 1) for pair in (proc / "environ").read_bytes().split(b"\0")
                       if b"=" in pair)
            executable = os.readlink(proc / "exe")
            found[index] = Holder(int(proc.name), argv, cwd, executable, env)
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return found


def wait_until(check, description, limit=55):
    deadline = time.monotonic() + limit
    while time.monotonic() < deadline:
        state = check()
        if state:
            return state
        time.sleep(1)
    raise RuntimeError(description)


def stop(holder):
    proc = Path(f"/proc/{holder.pid}")
    start = (proc / "stat").read_text().rsplit(")", 1)[1].split()[19]
    if argv_for(proc) != holder.argv or os.readlink(proc / "exe") != holder.executable:
        raise RuntimeError(f"Holder PID {holder.pid} changed before release")
    if hasattr(os, "pidfd_open"):
        fd = os.pidfd_open(holder.pid)
        try:
            if (proc / "stat").read_text().rsplit(")", 1)[1].split()[19] != start:
                raise RuntimeError(f"Holder PID {holder.pid} was recycled")
            signal.pidfd_send_signal(fd, signal.SIGTERM)
        finally:
            os.close(fd)
    else:
        if (proc / "stat").read_text().rsplit(")", 1)[1].split()[19] != start:
            raise RuntimeError(f"Holder PID {holder.pid} was recycled")
        os.kill(holder.pid, signal.SIGTERM)


class Lease:
    def __init__(self, indices, logs, name):
        self.indices = tuple(indices)
        self.logs = logs
        self.name = name
        self.released = {}
        self.guard_stop = threading.Event()
        self.guard_thread = None

    def clear(self):
        state = cards()
        processes = compute_processes()
        # NVML leaves a 4 MiB baseline on free cards when other cards still have CUDA contexts.
        return all(state[i][1] <= 4 and state[i][2] == 0 and processes[state[i][0]] == 0
                   for i in self.released)

    def __enter__(self):
        before = cards()
        processes = compute_processes()
        current = holders(self.indices)
        if set(current) != set(self.indices) or any(
            processes[before[i][0]] != 1 or before[i][1] < 100_000 for i in self.indices
        ):
            raise RuntimeError("Each leased device must have exactly one verified holder")
        try:
            for i in self.indices:
                watched = {signal.SIGINT, signal.SIGHUP, signal.SIGTERM}
                previous = signal.pthread_sigmask(signal.SIG_BLOCK, watched)
                try:
                    stop(current[i])
                    self.released[i] = current[i]
                finally:
                    signal.pthread_sigmask(signal.SIG_SETMASK, previous)
            wait_until(self.clear, "GPU lease did not clear")
        except BaseException:
            self.restore()
            raise
        self.guard_thread = threading.Thread(target=self.watch_utilization, daemon=True)
        self.guard_thread.start()
        return [before[i][0] for i in range(4)]

    def watch_utilization(self):
        start = time.monotonic()
        zero = dict.fromkeys(self.indices, start)
        low = dict.fromkeys(self.indices, start)
        while not self.guard_stop.wait(5.):
            try:
                snapshot = cards()
            except (OSError, RuntimeError, subprocess.SubprocessError):
                continue
            now = time.monotonic()
            for i in self.indices:
                utilization = snapshot[i][2]
                if utilization > 0:
                    zero[i] = now
                if utilization >= 20:
                    low[i] = now
                if now - zero[i] >= MAX_COLD_START_S or now - low[i] >= LOW_UTILIZATION_S - RESTORE_LIMIT_S:
                    message = f"GPU {i} idle limit reached at {utilization}% utilization. Restoring holders."
                    print(message, flush=True)
                    os.kill(os.getpid(), signal.SIGTERM)
                    return

    def restore(self):
        if not self.released:
            return
        wait_until(self.clear, f"{self.name}: GPU use did not clear before restoring holders")
        processes = {}
        problems = []
        for i in self.released:
            try:
                command = 'source "$1" bagel && cd "$2" && exec nohup python train_yinlian_debug.py "$3"'
                logfile = f"/tmp/gpu_holder_{i}.log"
                fd = os.open(logfile, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
                with os.fdopen(fd, "w") as output:
                    processes[i] = subprocess.Popen(
                        ["/bin/bash", "-c", command, "gpu-holder", ACTIVATE, HOLDER_CWD, str(i)],
                        stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                        start_new_session=True,
                        env={name: value for name, value in os.environ.items()
                             if name not in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")},
                    )
            except OSError as error:
                problems.append(f"GPU {i}: {error}")

        def restored():
            state = cards()
            count = compute_processes()
            if not all(p.poll() is None for p in processes.values()):
                raise RuntimeError(f"{self.name}: restored holder exited before verification")
            verified = holders(tuple(processes))
            if any(state[i][1] < 100_000 or state[i][2] < 50 or count[state[i][0]] != 1
                   or i not in verified or verified[i].pid != processes[i].pid
                   or verified[i].cwd != Path(HOLDER_CWD)
                   or not verified[i].executable.startswith(HOLDER_CWD + "/miniconda3/envs/bagel/")
                   for i in processes):
                return None
            return {i: {"uuid": state[i][0], "memory_mib": state[i][1], "utilization_pct": state[i][2],
                        "original_pid": self.released[i].pid, "restored_pid": p.pid,
                        "cwd": str(verified[i].cwd), "executable": verified[i].executable,
                        "argv": verified[i].argv, "log": f"/tmp/gpu_holder_{i}.log"}
                    for i, p in processes.items()} or None

        if processes:
            receipt = wait_until(restored, f"{self.name}: holders did not recover GPU activity")
            with (self.logs / f"{self.name}-gpu-restored.json").open("x") as output:
                json.dump(receipt, output, indent=2)
        if problems:
            raise RuntimeError("; ".join(problems))

    def __exit__(self, *_):
        self.guard_stop.set()
        if self.guard_thread is not None:
            self.guard_thread.join()
        self.restore()
