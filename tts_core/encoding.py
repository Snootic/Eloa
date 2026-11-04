"""FFmpeg-backed audio encoding shared by every provider."""

import os
import queue
import subprocess
import threading
from collections.abc import Iterable, Iterator
from typing import BinaryIO

from tts_core.audio import AudioChunk, AudioFormat, to_f32le


def _output_args(audio_format: AudioFormat) -> list[str]:
    """FFmpeg output options for one non-PCM wire format."""
    bitrate = audio_format.opus_bitrate
    if bitrate is not None:
        return [
            # Output: voice-tuned Opus in an Ogg stream
            "-c:a",
            "libopus",
            "-application",
            "voip",
            "-b:a",
            bitrate,
            "-vbr",
            "constrained",
            "-frame_duration",
            "20",
            "-flush_packets",
            "1",
            "-f",
            "ogg",
            "pipe:1",
        ]
    match audio_format:
        case AudioFormat.MP3:
            return ["-c:a", "libmp3lame", "-b:a", "128k", "-f", "mp3", "pipe:1"]
        case AudioFormat.WAV:
            return ["-c:a", "pcm_s16le", "-f", "wav", "pipe:1"]
        case _:
            raise ValueError(f"{audio_format} is not an encoded audio format")


def encode_audio(
    chunks: Iterable[AudioChunk], sample_rate: int, audio_format: AudioFormat
) -> Iterator[bytes]:
    """Encode float32 mono chunks as Opus, MP3 or WAV, streaming through ffmpeg."""
    process = subprocess.Popen(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            # Input: mono float32 PCM received through stdin
            "-f",
            "f32le",
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            "-i",
            "pipe:0",
            *_output_args(audio_format),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
    )
    stdin = process.stdin
    stdout = process.stdout
    stderr = process.stderr
    assert stdin is not None
    assert stdout is not None
    assert stderr is not None
    writer_errors: queue.Queue[BaseException] = queue.Queue(maxsize=1)

    def write_audio(output: BinaryIO) -> None:
        try:
            for chunk in chunks:
                _ = output.write(to_f32le(chunk))
        except Exception as error:  # noqa: BLE001  # re-raised in the consumer thread
            writer_errors.put(error)
        finally:
            output.close()

    writer = threading.Thread(target=write_audio, args=(stdin,), daemon=True)
    writer.start()
    try:
        while encoded_chunk := os.read(stdout.fileno(), 4096):
            yield encoded_chunk
    finally:
        if process.poll() is None:
            process.terminate()
        writer.join()

    if not writer_errors.empty():
        raise writer_errors.get()
    if process.wait() != 0:
        error = stderr.read().decode(errors="replace").strip()
        raise RuntimeError(f"Audio encoding failed: {error}")
