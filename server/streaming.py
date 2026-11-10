"""Guaranteed teardown for TTS response bodies.

A generation that is abandoned mid-stream (client disconnect, cancelled
request) must be closed explicitly: otherwise the provider keeps producing,
the ffmpeg encoder stays alive with open pipes, and the generation lock is
never released, which wedges every later request.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator
from typing import Any

_END = object()


def next_chunk(chunks: Iterator[bytes]) -> bytes | object:
    """Pull one encoded chunk without raising on exhaustion."""
    return next(chunks, _END)


def close_stream(stream: Any) -> None:
    """Close a provider stream, falling back to its chunk iterator."""
    close = getattr(stream, "close", None)
    if not callable(close):
        close = getattr(getattr(stream, "chunks", None), "close", None)
    if callable(close):
        try:
            close()
        except (RuntimeError, ValueError):
            # The generator is executing in a worker thread; cancellation
            # already asked it to stop, so it unwinds on its own.
            pass


async def stream_chunks(stream: Any) -> AsyncIterator[bytes]:
    """Iterate a synchronous generation off-thread and always close it."""
    chunks = stream.chunks
    try:
        while True:
            chunk = await asyncio.to_thread(next_chunk, chunks)
            if chunk is _END:
                return
            yield chunk  # type: ignore[misc]
    finally:
        close_stream(stream)
