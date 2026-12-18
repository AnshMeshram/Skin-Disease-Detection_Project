"""Best-effort process and container readings. Never log request data."""
import os
import sys
import time
from pathlib import Path

_START = time.monotonic()
_MIB = 1024 ** 2


def _windows_rss():
    import ctypes as c
    from ctypes import wintypes

    class Counters(c.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (name, c.c_size_t) for name in
            ("peak", "rss", "pool_peak", "pool", "nonpaged_peak", "nonpaged", "page", "page_peak")
        ]

    data = Counters()
    data.cb = c.sizeof(data)
    if not c.windll.psapi.GetProcessMemoryInfo(wintypes.HANDLE(-1), c.byref(data), data.cb):
        raise OSError("GetProcessMemoryInfo")
    return data.rss, data.peak


def _linux_memory():
    fields = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        key, _, value = line.partition(":")
        if key in ("VmRSS", "VmHWM"):
            fields["rss" if key == "VmRSS" else "peak"] = int(value.split()[0]) * 1024

    root = Path("/sys/fs/cgroup")
    # cgroup namespaces usually mount the container's own group at the root.
    groups = [(root, True), (root / "memory", False)]
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            _, controllers, relative = line.split(":", 2)
            if not controllers or "memory" in controllers.split(","):
                base = root / "memory" if controllers else root
                if ".." not in Path(relative).parts:
                    groups.insert(0, (base / relative.lstrip("/"), not controllers))
    except (OSError, ValueError):
        pass
    for directory, v2 in groups:
        names = ("current", "max", "peak") if v2 else ("usage_in_bytes", "limit_in_bytes", "max_usage_in_bytes")
        for key, name in zip(("cgroup", "limit", "cgroup_peak"), names):
            try:
                value = (directory / ("memory." + name)).read_text().strip()
                fields[key] = int(value) if value.isdigit() and int(value) < 2**60 else None
            except OSError:
                continue
        if "cgroup" in fields:
            break
    return fields


def log_memory(stage):
    try:
        fields = {"rss": None, "peak": None}
        if sys.platform.startswith("linux"):
            fields.update(_linux_memory())
        elif os.name == "nt":
            fields["rss"], fields["peak"] = _windows_rss()
        values = " ".join(f"{k}={v / _MIB:.2f}" if v is not None else f"{k}=n/a"
                          for k, v in fields.items())
        print(f"[memory +{time.monotonic() - _START:.3f}s] {stage} MiB {values}", flush=True)
    except Exception:
        # Diagnostics must not affect startup, responses or exception handling.
        pass
