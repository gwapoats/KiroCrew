"""Live dictation over the ``openai`` STT provider, whose server only takes whole recordings.

The microphone's audio is cut into sentences at pauses. The sentence being spoken is
sent again every ``stt.partial_interval_ms`` and shown as a ``partial``; once it ends it
is sent a last time and becomes a ``final``, never decoded again. One worker makes every
request in order, so a slow server delays partials instead of queueing them.

The session has the shape ``stt_stream._drive_helper_session`` drives: ``start``,
``feed``, ``events``, ``finish`` and ``close``.
"""

from __future__ import annotations

import asyncio
import io
import logging
import time
import wave
from collections import deque
from collections.abc import AsyncIterator
from typing import Any

import numpy as np

from kiro_crew.stt import openai_compat
from kiro_crew.stt.openai_compat import SttRequestError
from kiro_crew.stt.session import (
    MIN_SPEECH_EVIDENCE_FRAMES,
    SUSTAINED_RISE_DB,
    _holds_speech,
)
from kiro_crew.stt.vad import FRAME_SAMPLES, SAMPLE_RATE_HZ, Endpointer, _frame_db

logger = logging.getLogger(__name__)

#: Past this length a sentence ends at the next short gap, so re-sending it stays cheap.
_SOFT_CUT_SECS = 12.0
_SOFT_CUT_SILENCE_MS = 200
#: A sentence with no gap at all is cut here, wherever the speaker is.
_HARD_CUT_SECS = 28.0
#: Audio kept in front of the first detected word, which the detector latches late.
_PREROLL_SECS = 1.0
#: How far past the last detected speech a partial must reach to stand as the final:
#: a quiet last consonant does not register as speech.
_TAIL_SECS = 0.16
_PARTIAL_TIMEOUT_SECS = 5.0
#: Waits before each new attempt at a sentence's final.
_RETRY_WAITS_SECS = (0.3, 1.0)
_SENTENCE_END = "。．.，,、"

SESSION_ERROR_CODES = frozenset(
    {
        openai_compat.CODE_NOT_CONFIGURED,
        openai_compat.CODE_UNREACHABLE,
        openai_compat.CODE_TIMEOUT,
        openai_compat.CODE_AUTH,
        openai_compat.CODE_HTTP_ERROR,
        openai_compat.CODE_BAD_RESPONSE,
    }
)


def _seconds(secs: float) -> int:
    return int(secs * SAMPLE_RATE_HZ)


def _as_float(pcm: np.ndarray) -> np.ndarray:
    return pcm.astype(np.float32) / 32768.0


def _wav(pcm: np.ndarray) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as clip:
        clip.setnchannels(1)
        clip.setsampwidth(2)
        clip.setframerate(SAMPLE_RATE_HZ)
        clip.writeframes(pcm.astype("<i2").tobytes())
    return out.getvalue()


class _Sentence:
    """One stretch of int16 audio, and the newest text heard in it."""

    def __init__(self, silence_ms: int) -> None:
        self.detector = Endpointer(silence_ms=silence_ms, max_utterance_ms=None)
        self.chunks: list[np.ndarray] = []
        self.samples = 0
        self.text = ""
        self.text_samples = 0
        #: The room's noise floor, when an earlier sentence measured it.
        self.room_db: float | None = None

    @property
    def spoken(self) -> bool:
        return self.detector.speech_frames_seen

    @property
    def speech_end(self) -> int:
        """The sample the last detected speech ended at."""
        return self.samples - self.detector.silence_ms * SAMPLE_RATE_HZ // 1000

    def audio(self) -> np.ndarray:
        if len(self.chunks) > 1:
            self.chunks = [np.concatenate(self.chunks)]
        return self.chunks[0] if self.chunks else np.empty(0, dtype=np.int16)

    def append(self, pcm: np.ndarray) -> None:
        if pcm.size:
            self.chunks.append(pcm)
            self.samples += pcm.size


def _maybe_speech(sentence: _Sentence, audio: np.ndarray) -> bool:
    """Whether audio the detector heard nothing in may still hold a quiet or short word.

    Recognisers invent text for room tone, so silence must not be sent. A stretch too
    short to show its own floor, such as the moment between a pause and the stop button,
    is measured against the floor carried over from the sentence before it.
    """
    if sentence.room_db is None or audio.size >= SAMPLE_RATE_HZ:
        return _holds_speech(audio)
    usable = audio.size - audio.size % FRAME_SAMPLES
    if not usable:
        return False
    loud = _frame_db(audio[:usable].reshape(-1, FRAME_SAMPLES)) > (
        sentence.room_db + SUSTAINED_RISE_DB
    )
    runs = np.convolve(loud, np.ones(MIN_SPEECH_EVIDENCE_FRAMES), mode="full")
    return bool(runs.max() >= MIN_SPEECH_EVIDENCE_FRAMES)


class StreamingSession:
    def __init__(self, stt_config: Any) -> None:
        self._config = stt_config
        self._interval = stt_config.partial_interval_ms / 1000.0
        self._key = ""
        self._events: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self._wake = asyncio.Event()
        self._sentence = self._new_sentence()
        self._ended: deque[_Sentence] = deque()
        self._odd_byte = b""
        self._finishing = False
        self._worker: asyncio.Task[None] | None = None
        self.failure: SttRequestError | None = None

    def _new_sentence(self) -> _Sentence:
        return _Sentence(self._config.silence_ms)

    async def start(self) -> str | None:
        problem = openai_compat.config_problem(self._config)
        if problem:
            self.failure = SttRequestError(openai_compat.CODE_NOT_CONFIGURED, problem, 503)
            return problem
        self._key = await asyncio.to_thread(openai_compat._api_key)
        self._worker = asyncio.create_task(self._work())
        return None

    async def feed(self, raw: bytes) -> bool:
        # A failed session still accepts audio: its `error` event ends the socket, and
        # refusing here would race it with a second, vaguer error.
        if self.failure is None and not self._finishing:
            raw = self._odd_byte + raw
            whole = len(raw) & ~1
            self._odd_byte = raw[whole:]
            self._push(np.frombuffer(raw[:whole], dtype="<i2"))
            self._wake.set()
        return True

    async def events(self) -> AsyncIterator[dict[str, Any]]:
        while (event := await self._events.get()) is not None:
            yield event

    async def finish(self) -> None:
        """Turn everything still buffered into finals, then end :meth:`events`."""
        if self._worker is None:
            return
        if not self._finishing:
            self._finishing = True
            self._end_sentence()
            self._wake.set()
        budget = float(self._config.timeout_secs)
        done, _ = await asyncio.wait({self._worker}, timeout=budget)
        if not done:
            self._worker.cancel()
            detail = f"The speech server did not finish within {budget:g} s."
            self._fail(SttRequestError(openai_compat.CODE_TIMEOUT, detail, 504))
            self._events.put_nowait(None)

    async def close(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            await asyncio.gather(self._worker, return_exceptions=True)

    # -- cutting the audio into sentences -------------------------------------------

    def _push(self, pcm: np.ndarray) -> None:
        while pcm.size:
            sentence = self._sentence
            was_spoken = sentence.spoken
            update = sentence.detector.push(_as_float(pcm))
            # What the detector left unread belongs to the next sentence.
            taken = pcm.size - update.pending.size
            sentence.append(pcm[:taken])
            pcm = pcm[taken:]
            if sentence.spoken and not was_spoken:
                self._split_lead_in(sentence)
            if update.ended or self._too_long(sentence):
                self._end_sentence()

    def _split_lead_in(self, sentence: _Sentence) -> None:
        """Set aside the quiet before the first word, as a sentence of its own.

        It is decoded only if it holds speech the detector missed.
        """
        extra = sentence.samples - _seconds(_PREROLL_SECS)
        if extra <= 0:
            return
        audio = sentence.audio()
        lead_in = self._new_sentence()
        lead_in.append(audio[:extra])
        self._ended.append(lead_in)
        sentence.chunks = [audio[extra:]]
        sentence.samples -= extra

    @staticmethod
    def _too_long(sentence: _Sentence) -> bool:
        if sentence.samples >= _seconds(_HARD_CUT_SECS):
            return True
        return (
            sentence.spoken
            and sentence.samples >= _seconds(_SOFT_CUT_SECS)
            and sentence.detector.silence_ms >= _SOFT_CUT_SILENCE_MS
        )

    def _end_sentence(self) -> None:
        if self._sentence.samples:
            self._ended.append(self._sentence)
        floor = self._sentence.detector.noise_floor_db
        self._sentence = self._new_sentence()
        if np.isfinite(floor):
            # The room did not change. A new detector would otherwise take its floor from
            # the first frame, which after a cut mid-word is the speaker's own voice.
            self._sentence.detector._floor_db = floor
            self._sentence.room_db = floor

    # -- the one worker that talks to the server --------------------------------------

    async def _work(self) -> None:
        last_partial = 0.0
        try:
            while self.failure is None:
                if self._ended:
                    await self._finalise(self._ended.popleft())
                    continue
                if self._finishing:
                    break
                self._wake.clear()
                sentence = self._sentence
                wait = None
                if sentence.spoken and sentence.speech_end > sentence.text_samples:
                    wait = last_partial + self._interval - time.monotonic()
                    if wait <= 0:
                        last_partial = time.monotonic()
                        await self._partial(sentence)
                        continue
                try:
                    await asyncio.wait_for(self._wake.wait(), wait)
                except asyncio.TimeoutError:
                    pass
        except Exception:
            logger.exception("openai streaming dictation failed")
            self._fail(SttRequestError(openai_compat.CODE_BAD_RESPONSE, "Dictation failed."))
        self._events.put_nowait(None)

    async def _transcribe(self, pcm: np.ndarray, timeout: float) -> str:
        return await openai_compat.transcribe_bytes(
            _wav(pcm), "speech.wav", self._config, key=self._key, timeout=timeout, raw=True
        )

    async def _partial(self, sentence: _Sentence) -> None:
        samples = sentence.samples
        try:
            text = await self._transcribe(sentence.audio(), _PARTIAL_TIMEOUT_SECS)
        except SttRequestError as exc:
            # The sentence's final asks again, and reports a server that stays down.
            logger.info("Live transcript skipped: %s", exc.code)
            return
        sentence.text, sentence.text_samples = text, samples
        # The server closes every clip with a full stop, which would blink mid-sentence.
        self._events.put_nowait({"type": "partial", "text": text.rstrip(_SENTENCE_END)})

    async def _finalise(self, sentence: _Sentence) -> None:
        audio = sentence.audio()
        if not sentence.spoken and not _maybe_speech(sentence, _as_float(audio)):
            return
        covered = sentence.text_samples >= min(
            sentence.samples, sentence.speech_end + _seconds(_TAIL_SECS)
        )
        text = sentence.text
        if not text or not covered:
            text = await self._final_text(sentence, audio)
        if self.failure is None:
            self._events.put_nowait({"type": "final", "text": text})

    async def _final_text(self, sentence: _Sentence, audio: np.ndarray) -> str:
        for wait in (*_RETRY_WAITS_SECS, None):
            try:
                return await self._transcribe(audio, float(self._config.timeout_secs))
            except SttRequestError as exc:
                if wait is None:
                    # Most of the sentence is better than none of it.
                    if not sentence.text:
                        self._fail(exc)
                    return sentence.text
                logger.info("Retrying a sentence: %s", exc.code)
            await asyncio.sleep(wait)
        raise AssertionError("unreachable")

    def _fail(self, error: SttRequestError) -> None:
        if self.failure is None:
            self.failure = error
            self._events.put_nowait({"type": "error", "message": error.detail, "code": error.code})
