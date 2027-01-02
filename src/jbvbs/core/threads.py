"""Share one image's work among a few threads. numpy and scipy let go of Python's lock while they calculate.

Threads share the image, so this needs hardly more memory, unlike more worker processes. Pieces should be small enough
(about 1 MB of temporary arrays) to stay in the processor's fast memory: that alone often saves more than the threads.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

MAX_THREADS = 4  # more gain little, because memory becomes the limit, and only heat a laptop

_lock = threading.Lock()
_pool: ThreadPoolExecutor | None = None
_count: int | None = None
_inside = threading.local()


def limit(n: int) -> None:
    """Use at most ``n`` threads from now on. Worker processes set 1, because they already share the cores."""
    global _pool, _count
    with _lock:
        _count, _pool = max(1, n), None


def count() -> int:
    global _count
    if _count is None:
        import psutil

        _count = max(1, min(MAX_THREADS, psutil.cpu_count(logical=False) or 1))
    return _count


def _mark() -> None:
    _inside.yes = True


def each[T, R](work: Callable[[T], R], items: Iterable[T]) -> list[R]:
    """``[work(i) for i in items]``, in several threads. The first error is raised here once all pieces have ended."""
    global _pool
    todo = list(items)
    if (
        len(todo) < 2 or count() == 1 or getattr(_inside, "yes", False)
    ):  # a thread waiting for its own pool would hang
        return [work(i) for i in todo]
    with _lock:
        if _pool is None:
            _pool = ThreadPoolExecutor(count(), thread_name_prefix="jbvbs-pixels", initializer=_mark)
        pool = _pool
    futures = [pool.submit(work, i) for i in todo]
    error: BaseException | None = None
    out: list[Any] = []
    for f in futures:
        try:
            out.append(f.result())
        except BaseException as exc:  # wait for the rest first: they may still be writing into shared arrays
            if error is None:
                error = exc
                for other in futures:
                    other.cancel()
    if error is not None:
        raise error
    return out


def ahead[R](read: Callable[[int], R], n: int, wait: bool = False) -> Iterator[R]:
    """``read(0)``, ``read(1)``, ... in this order. The next one is read while the caller works on the last; with ``wait`` it is not."""
    if wait or n < 2 or count() == 1:
        for i in range(n):
            yield read(i)
        return
    with ThreadPoolExecutor(1, thread_name_prefix="jbvbs-ahead") as reader:
        coming = reader.submit(read, 0)
        for i in range(n):
            now = coming.result()
            if i + 1 < n:
                coming = reader.submit(read, i + 1)
            yield now
            del now  # so that no more than two are held


def pieces(n: int, size: int) -> list[slice]:
    """0..n in slices of ``size``."""
    return [slice(a, min(a + size, n)) for a in range(0, n, size)]
