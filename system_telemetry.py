"""Low-rate, read-only host telemetry. Missing counters stay unavailable."""
import ctypes as c
from dataclasses import dataclass
import os
import platform
import re
import struct
import subprocess
import sys
import threading
import time


@dataclass(frozen=True)
class Sample:
    cpu: float = None
    gpu: float = None
    rss: int = None


def gpu_load():
    # The driver reports device-wide utilization, not per-process load.
    data = subprocess.check_output(
        ["/usr/sbin/ioreg", "-r", "-d", "1", "-c", "IOAccelerator"],
        timeout=1, stderr=subprocess.DEVNULL,
    )
    values = re.findall(rb'"Device Utilization %"\s*=\s*(\d+)', data)
    return int(values[0]) if len(values) == 1 and int(values[0]) <= 100 else None


def cpu_load(old, new):
    if old is None:
        return None
    delta = [(b - a) % (1 << 32) for a, b in zip(old, new)]
    return 100 * (1 - delta[2] / sum(delta)) if sum(delta) else None


class MacCounters:
    def __init__(self):
        self.lib = c.CDLL("/usr/lib/libSystem.B.dylib")
        self.lib.mach_host_self.restype = c.c_uint32
        self.host = self.lib.mach_host_self()
        self.lib.host_statistics.argtypes = [
            c.c_uint32, c.c_int, c.POINTER(c.c_uint32), c.POINTER(c.c_uint32),
        ]
        self.lib.sysctlbyname.argtypes = [
            c.c_char_p, c.c_void_p, c.POINTER(c.c_size_t), c.c_void_p, c.c_size_t,
        ]
        self.proc = c.CDLL("/usr/lib/libproc.dylib")
        self.proc.proc_pidinfo.argtypes = [c.c_int, c.c_int, c.c_uint64, c.c_void_p, c.c_int]

    def ticks(self):
        ticks = (c.c_uint32 * 4)()
        count = c.c_uint32(4)
        # HOST_CPU_LOAD_INFO: user, system, idle, nice.
        if self.lib.host_statistics(self.host, 3, ticks, c.byref(count)) == 0:
            return tuple(ticks)

    def ram(self):
        data = c.create_string_buffer(96)
        # PROC_PIDTASKINFO starts with 64-bit virtual and resident sizes.
        if self.proc.proc_pidinfo(os.getpid(), 4, 0, data, len(data)) >= 16:
            return struct.unpack_from("=Q", data, 8)[0]

    def sysctl(self, name, value):
        n = c.c_size_t(c.sizeof(value))
        if self.lib.sysctlbyname(name, c.byref(value), c.byref(n), None, 0) == 0:
            return value.value


class SystemTelemetry:
    def __init__(self, renderer):
        self.sample = Sample()
        self.renderer = renderer
        self.chip = renderer if renderer.startswith("Apple ") else (platform.machine() or "UNKNOWN")
        self.cores = os.cpu_count()
        self.os_name = f"macOS {platform.mac_ver()[0]}" if sys.platform == "darwin" else platform.system()
        self.total_ram = None
        self.model = ""
        self.mac = None
        if sys.platform == "darwin":
            try:
                self.mac = MacCounters()
                self.total_ram = self.mac.sysctl(b"hw.memsize", c.c_uint64())
                model = self.mac.sysctl(b"hw.model", c.create_string_buffer(128))
                self.model = model.decode(errors="replace") if model else ""
            except (OSError, AttributeError):
                pass
        threading.Thread(target=self._sample, name="system-telemetry", daemon=True).start()

    def _sample(self):
        old = None
        while True:
            cpu = gpu = rss = None
            if self.mac:
                new = self.mac.ticks()
                cpu = cpu_load(old, new) if new is not None else None
                old = new
                rss = self.mac.ram()
            elif sys.platform.startswith("linux"):
                try:
                    with open("/proc/self/statm", encoding="ascii") as source:
                        rss = int(source.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
                    with open("/proc/stat", encoding="ascii") as source:
                        user, nice, system, idle, wait, irq, softirq, steal = map(int, source.readline().split()[1:9])
                    new = (user, system + irq + softirq + steal, idle + wait, nice)
                    cpu, old = cpu_load(old, new), new
                except (OSError, ValueError, IndexError):
                    pass
            if sys.platform == "darwin":
                try:
                    gpu = gpu_load()
                except (OSError, subprocess.SubprocessError):
                    pass
            self.sample = Sample(cpu, gpu, rss)
            time.sleep(1)
