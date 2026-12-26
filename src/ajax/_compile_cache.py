"""Persistent JAX compile cache, one subdirectory per host fingerprint.

HPO sweeps and any workflow that re-launches Ajax in a fresh Python
process pay the JIT compile cost once per launch. Pointing JAX at a
persistent cache directory lets later launches with identical shapes and
code load the compiled executable instead of compiling it again.

Behaviour:
  * Root directory: ~/.cache/ajax/jax_compile_cache, overridden by
    AJAX_JAX_COMPILE_CACHE_DIR.
  * Entries live in a subdirectory of the root named by the fingerprint
    hash. The fingerprint is the
    CPU model (plus the CPU feature flags on Linux), the machine
    architecture, and the Python, JAX and jaxlib versions.
  * AJAX_NO_COMPILE_CACHE=1 disables the cache and leaves the disk
    untouched.
  * Nothing bounds its size on import. prune_compile_cache (public as
    ajax.prune_compile_cache) trims the root to a size, least recently
    used entries first (CI runs prune once per job).

Why a fingerprint: JAX's cache key covers the HLO, the JAX/jaxlib
versions and the device kind, but on CPU not the instruction-set
features. An entry built on another CPU loads with "Target machine
feature ... could lead to SIGILL" warnings and falls back to a fresh
compile, which once looked like a multi-hour stall. Keying the
subdirectory by CPU keeps such entries apart.

Why a subdirectory rather than a wipe on mismatch: the previous design
recorded one fingerprint in the cache root and deleted the whole cache
whenever it changed. The hostname was part of it, so switching networks
wiped the cache, and every project importing Ajax from an environment
with another JAX or Python version wiped it for all the others. Keeping
one subdirectory per fingerprint, never deleted, lets each environment
keep its own warm cache.

JAX 0.10 never writes a program that contains a host callback to this
cache, so on 0.10 a run that logs through jax.debug.callback
recompiles on every launch. JAX 0.11 caches such programs like any other.
"""

import hashlib
import os
import platform
import subprocess
import sys
from typing import Iterable, Optional

_TRUTHY = ("1", "true", "yes")


def _read_cpuinfo(lines: Iterable[str]) -> tuple[str, str]:
    """The first model name in /proc/cpuinfo's lines and a hash of the
    first feature list (flags on x86, Features on ARM)."""
    model, flags = "", ""
    for line in lines:
        key, _, value = line.partition(":")
        key = key.strip().lower()
        if key == "model name" and not model:
            model = value.strip()
        elif key in ("flags", "features") and not flags:
            flags = hashlib.sha256(value.strip().encode()).hexdigest()[:12]
        if model and flags:
            break
    return model, flags


def _cpu_description() -> str:
    """The CPU model, plus its feature flags where the OS reports them.

    platform.processor() is not enough: it returns "arm" on every
    Apple Silicon Mac and is often empty on Linux.
    """
    if sys.platform == "darwin":
        try:
            return subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=True,
                timeout=5,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    model, flags = "", ""
    try:
        with open("/proc/cpuinfo") as fh:
            model, flags = _read_cpuinfo(fh)
    except OSError:
        pass
    return f"{model} flags={flags}" if model or flags else platform.processor()


def host_fingerprint() -> str:
    """What must match for a cached CPU executable to be safe to load.

    Deliberately excludes the hostname: it changes with the network on
    macOS and says nothing about the CPU.
    """
    from importlib.metadata import version

    py = f"{sys.version_info.major}.{sys.version_info.minor}"
    return (
        f"cpu={_cpu_description()}|arch={platform.machine()}|py={py}"
        f"|jax={version('jax')}|jaxlib={version('jaxlib')}"
    )


def cache_dir_for(root: str, fingerprint: str) -> str:
    """The subdirectory of root that holds this fingerprint's entries."""
    return os.path.join(root, hashlib.sha256(fingerprint.encode()).hexdigest()[:16])


def cache_root() -> str:
    """The cache's root: AJAX_JAX_COMPILE_CACHE_DIR, else the default."""
    return os.environ.get("AJAX_JAX_COMPILE_CACHE_DIR") or os.path.join(
        os.path.expanduser("~"), ".cache", "ajax", "jax_compile_cache"
    )


def configure() -> None:
    """Point JAX at this host's cache subdirectory (see the module docstring)."""
    if os.environ.get("AJAX_NO_COMPILE_CACHE", "").lower() in _TRUTHY:
        return

    import jax

    root = cache_root()
    try:
        cache_dir = cache_dir_for(root, host_fingerprint())
        os.makedirs(cache_dir, exist_ok=True)
        jax.config.update("jax_compilation_cache_dir", cache_dir)
        # Cache every compile. JAX's default skips compiles under one
        # second, which are cheap to store and add up over a sweep.
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
    except Exception:
        # A read-only home or an unusual filesystem must not block
        # importing Ajax; run without the cache instead.
        pass


def prune(root: str, max_bytes: int) -> int:
    """Delete the least recently used files under root until those left
    total at most max_bytes; return the bytes deleted.

    JAX's own bound (jax_compilation_cache_max_size) lists and stats
    every entry under a file lock on every write, which doubled the CI test
    jobs (Ajax caches every compile); this runs once, when called. A file's
    last use is its last write or, where the filesystem records it, read.
    A file another process removes meanwhile is skipped and not counted.
    """
    files = []
    for directory, _, names in os.walk(root):
        for name in names:
            path = os.path.join(directory, name)
            try:
                stat = os.stat(path)
            except FileNotFoundError:
                # JAX writes entries through temporary files it renames, and
                # other processes may prune the same root: a listed file can
                # be gone by now.
                continue
            files.append((max(stat.st_atime, stat.st_mtime), stat.st_size, path))
    excess = sum(size for _, size, _ in files) - max_bytes
    deleted = 0
    for _, size, path in sorted(files):
        if deleted >= excess:
            break
        try:
            os.remove(path)
        except FileNotFoundError:
            # Removed by another process: its bytes are freed, not by this call.
            excess -= size
            continue
        deleted += size
    return deleted


def prune_compile_cache(max_bytes: int, root: Optional[str] = None) -> int:
    """Delete the least recently used files of the compile cache until those
    left total at most max_bytes; return the bytes deleted. root defaults to
    the cache's root (cache_root), so every machine's and version's
    subdirectory under it counts towards the bound."""
    return prune(cache_root() if root is None else root, max_bytes)
