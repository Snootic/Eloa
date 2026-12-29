"""tiny-voca provider (4.5M parameters, CPU, ONNX).

tiny-voca is a two-voice American English model. Text is phonemized outside
the graph with ``dizione`` and the graph returns the waveform for one
utterance (at most 512 tokens / 32 s), so the provider splits input at
sentence ends and yields one chunk per utterance.

Weights, vocabulary, and phonemizer data come from the ``n4ze3m/tiny-voca``
Hugging Face repo, or from a local copy passed as ``model_dir``.
"""

import json
import logging
import threading
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import onnxruntime as ort
from dizione.engine import Phonemizer
from dizione.symbols import PHONE_SET, SP, SYMBOL_TO_ID, UNK, tokenize
from huggingface_hub import snapshot_download

from tts_core.audio import AudioChunk
from tts_core.provider import SynthesisModel, TTSProvider, VoiceState

logger = logging.getLogger(__name__)

REPO_ID = "n4ze3m/tiny-voca"
VOICES = ("F2", "M2")

# The graph accepts 512 tokens / 32 s; stay well inside so slow speech and
# long phoneme runs never hit the limit.
MAX_UTTERANCE_TOKENS = 300
SENTENCE_END = frozenset(".?!…")
SOFT_BREAK = frozenset(",;:—")

DEFAULT_OPTIONS: dict[str, Any] = {
    "speed": 1.0,
    "pitch_shift": 0.0,
    "pitch_range": 1.0,
    "threads": None,
    "repo_id": REPO_ID,
    "model_dir": None,
}
ALLOWED_OPTIONS = frozenset(DEFAULT_OPTIONS)
GENERATION_OPTIONS = ("speed", "pitch_shift", "pitch_range")


def split_utterances(symbols: tuple[str, ...]) -> list[range]:
    """Index ranges into ``symbols`` (a ``<bos> ... <eos>`` sequence), one per utterance.

    Cuts after sentence-ending punctuation, then breaks any remaining run longer
    than ``MAX_UTTERANCE_TOKENS`` at its last comma-like mark or word gap.
    Ranges with nothing to pronounce are dropped.
    """
    pieces: list[range] = []
    start = 1
    for index in range(1, len(symbols) - 1):
        if symbols[index] in SENTENCE_END:
            pieces.append(range(start, index + 1))
            start = index + 1
    pieces.append(range(start, len(symbols) - 1))

    utterances: list[range] = []
    for piece in pieces:
        while len(piece) > MAX_UTTERANCE_TOKENS:
            head = range(piece.start, piece.start + MAX_UTTERANCE_TOKENS)
            cut = next(
                (i for i in reversed(head) if symbols[i] in SOFT_BREAK),
                next((i for i in reversed(head) if symbols[i] == SP), head.stop - 1),
            )
            utterances.append(range(piece.start, cut + 1))
            piece = range(cut + 1, piece.stop)
        utterances.append(piece)

    return [
        trimmed
        for piece in utterances
        if (trimmed := _trim_gaps(symbols, piece)) is not None
        and any(symbols[i] in PHONE_SET or symbols[i] == UNK for i in trimmed)
    ]


def _trim_gaps(symbols: tuple[str, ...], piece: range) -> range | None:
    start, stop = piece.start, piece.stop
    while start < stop and symbols[start] == SP:
        start += 1
    while stop > start and symbols[stop - 1] == SP:
        stop -= 1
    return range(start, stop) if start < stop else None


class TinyVocaModel(SynthesisModel):
    def __init__(
        self,
        session: ort.InferenceSession,
        phonemizer: Phonemizer,
        config: Mapping[str, Any],
        options: Mapping[str, Any],
    ):
        self._session = session
        self._phonemizer = phonemizer
        self._options = dict(options)
        self._sample_rate = int(config["sample_rate"])
        self._voices: list[str] = list(config["voices"])
        self._bos = int(config["vocab"]["<bos>"])
        self._eos = int(config["vocab"]["<eos>"])
        self._cancelled = threading.Event()

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    def load_voice(
        self, source: str | Path | None, *, name: str | None = None
    ) -> VoiceState:
        selected = name or VOICES[0]
        if selected not in self._voices:
            raise ValueError(f"Unknown tiny-voca voice: {selected}")
        return selected

    def synthesize(
        self,
        voice: str,
        text: str,
        *,
        options: Mapping[str, Any] | None = None,
    ) -> Iterator[AudioChunk]:
        opts = {**self._options, **(options or {})}
        voice_id = np.array([self._voices.index(voice)], dtype=np.int64)
        scalars = {
            key: np.array([float(opts[key])], dtype=np.float32)
            for key in GENERATION_OPTIONS
        }

        self._cancelled.clear()
        phonemized = tokenize(self._phonemizer.pieces(text))
        for utterance in split_utterances(phonemized.symbols):
            if self._cancelled.is_set():
                return
            ids = [self._bos, *(phonemized.ids[i] for i in utterance), self._eos]
            stress = [0, *(phonemized.stress[i] for i in utterance), 0]
            audio, _durations = self._session.run(
                None,
                {
                    "tokens": np.array([ids], dtype=np.int64),
                    "stress": np.array([stress], dtype=np.int64),
                    "voice": voice_id,
                    **scalars,
                },
            )
            samples = np.clip(audio.reshape(-1), -1.0, 1.0).astype(
                np.float32, copy=False
            )
            if samples.size:
                yield samples

    def export_voice(self, voice: str, destination: Path) -> None:
        raise NotImplementedError("tiny-voca voices are built in and cannot be exported")

    def cancel(self) -> None:
        self._cancelled.set()


class TinyVocaProvider(TTSProvider):
    """tiny-voca: 4.5M-parameter English TTS with two built-in voices."""

    name: ClassVar[str] = "tiny-voca"
    available_models: ClassVar[tuple[str, ...]] = ("tiny-voca",)
    builtin_voices: ClassVar[tuple[str, ...]] = VOICES
    voice_extension: ClassVar[str] = "pt"
    default_voice: ClassVar[str | None] = VOICES[0]
    default_voice_source: ClassVar[str | None] = None

    def resolve_options(self, model: str, options: Mapping[str, Any]) -> dict[str, Any]:
        unknown = sorted(set(options) - ALLOWED_OPTIONS)
        if unknown:
            raise ValueError(f"Unknown tiny-voca options: {', '.join(unknown)}")
        resolved = {**DEFAULT_OPTIONS, **options}
        if not 0.25 <= float(resolved["speed"]) <= 4.0:
            raise ValueError("speed must be between 0.25 and 4.0")
        if not -1.0 <= float(resolved["pitch_shift"]) <= 1.0:
            raise ValueError("pitch_shift must be between -1.0 and 1.0")
        if not 0.0 <= float(resolved["pitch_range"]) <= 3.0:
            raise ValueError("pitch_range must be between 0.0 and 3.0")
        if resolved["threads"] is not None and int(resolved["threads"]) < 1:
            raise ValueError("threads must be a positive integer or null")
        return resolved

    def model_cache_options(self, options: Mapping[str, Any]) -> Mapping[str, Any]:
        return {key: options[key] for key in ("threads", "repo_id", "model_dir")}

    def load_model(self, options: Mapping[str, Any]) -> SynthesisModel:
        directory = _model_directory(options)
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        if config["vocab"] != SYMBOL_TO_ID:
            raise RuntimeError(
                "tiny-voca vocabulary does not match the installed dizione; "
                "update dizione or the model"
            )

        session_options = ort.SessionOptions()
        if options["threads"] is not None:
            session_options.intra_op_num_threads = int(options["threads"])
        logger.info("Loading tiny-voca from %s", directory)
        session = ort.InferenceSession(
            str(directory / config["onnx"]["file"]),
            session_options,
            providers=["CPUExecutionProvider"],
        )
        phonemizer = Phonemizer(directory / "phonemizer")
        return TinyVocaModel(session, phonemizer, config, options)


def _model_directory(options: Mapping[str, Any]) -> Path:
    if options["model_dir"] is not None:
        return Path(str(options["model_dir"])).expanduser()
    return Path(
        snapshot_download(
            str(options["repo_id"]),
            allow_patterns=["config.json", "onnx/model.onnx", "phonemizer/*"],
        )
    )
