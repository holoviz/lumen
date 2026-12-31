"""Resource limits for the isolated helpers. Standard library only: helpers load it with runpy."""

import math
import signal
import sys

MAX_MEMORY = 512 * 1024**2
MAX_SECONDS = 60


def _lower(resource, kind, value):
    bounds = [b for b in resource.getrlimit(kind) if b != resource.RLIM_INFINITY]
    limit = min([value, *bounds])
    resource.setrlimit(kind, (limit, limit))


def _reserved_data():
    """Data segment a free-threaded interpreter reserves at startup, which is not the helper's own allocation."""
    if sys.platform != 'linux' or getattr(sys, '_is_gil_enabled', lambda: True)():
        return 0
    try:
        with open('/proc/self/status', 'rb') as status:
            for line in status:
                if line.startswith(b'VmData:'):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return 0


def limit_resources(resource, memory=MAX_MEMORY, seconds=MAX_SECONDS, *, file_size=1024**2):
    """Bound CPU time and file writes everywhere, and memory and new processes on Linux."""
    _lower(resource, resource.RLIMIT_CPU, math.ceil(seconds))
    # Fail writes with EFBIG rather than killing the helper, e.g. when caching bytecode.
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    _lower(resource, resource.RLIMIT_FSIZE, file_size)
    if sys.platform == 'linux':
        # Limit allocations without charging all of PDFium's mapped address space.
        _lower(resource, resource.RLIMIT_DATA, memory + _reserved_data())
        _lower(resource, resource.RLIMIT_NPROC, 0)


def peak_memory(resource):
    """Peak resident memory of this process image in bytes.

    Linux carries ru_maxrss across exec, so a helper started by a large server would
    report the server's peak. VmHWM only covers the current address space. macOS
    reports ru_maxrss in bytes and Linux in KiB.
    """
    if sys.platform == 'linux':
        try:
            with open('/proc/self/status', 'rb') as status:
                for line in status:
                    if line.startswith(b'VmHWM:'):
                        return int(line.split()[1]) * 1024
        except (OSError, ValueError, IndexError):
            pass
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak * (1 if sys.platform == 'darwin' else 1024)
