"""Provenance stamp for every result JSON.

Principle 3 of the plan: each result carries its own run record, so a number
can always be traced to the machine and the code that produced it. The record
reads process and system facts only. It never reads or writes environment
variables, so a secret exported in the shell cannot reach a result file.
"""

import importlib.metadata
import os
import platform
import shlex
import subprocess
import sys
from collections.abc import Mapping
from datetime import UTC, datetime

_TIMEOUT_S = 10


def run_record(packages=None):
    """Return the run record that goes into a result JSON.

    ``packages`` may be a mapping of package name to version, or an iterable
    of names whose versions are looked up in the installed metadata. A missing
    package is recorded as ``"not installed"`` instead of failing the run.
    """
    return {
        "utc": _utc(),
        "command": _command_line(),
        "git_sha": _git_sha(),
        "git_dirty": _git_dirty(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": _cpu_model(),
        "cores": os.cpu_count(),
        "ram_mb": _ram_mb(),
        "gpu": _gpu(),
        "packages": _package_versions(packages),
    }


def _utc():
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _command_line():
    argv = getattr(sys, "orig_argv", None)
    if argv:
        argv = argv[1:]
    else:
        argv = sys.argv
    return " ".join(shlex.quote(str(arg)) for arg in argv)


def _run(command):
    try:
        return subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def _git_sha():
    result = _run(["git", "rev-parse", "HEAD"])
    if result is None or result.returncode != 0:
        return None
    return result.stdout.strip() or None


def _git_dirty():
    result = _run(["git", "status", "--porcelain"])
    if result is None or result.returncode != 0:
        return False
    return bool(result.stdout.strip())


def _cpu_model():
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as handle:
            for line in handle:
                name, _, value = line.partition(":")
                if name.strip() in {"model name", "Model", "Hardware", "Processor"}:
                    value = value.strip()
                    if value:
                        return value
    except OSError:
        pass
    return platform.processor() or platform.machine() or "unknown"


def _ram_mb():
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return int(pages * page_size // (1024 * 1024))
    except (AttributeError, OSError, ValueError):
        pass
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def _gpu():
    result = _run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
    if result is None or result.returncode != 0:
        return "none"
    names = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    return ", ".join(names) if names else "none"


def _package_versions(packages):
    if not packages:
        return {}
    if isinstance(packages, Mapping):
        return {str(name): str(version) for name, version in packages.items()}
    versions = {}
    for name in packages:
        name = str(name)
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions
