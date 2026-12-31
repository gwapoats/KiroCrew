"""Live dictation over the ``openai`` provider: sentence cutting, partials and failures.

The server is replaced at ``openai_compat.transcribe_bytes``; the audio is synthetic
bursts over faint room noise, so the real detector decides every cut.
"""

from __future__ import annotations

import asyncio
import io
import json
import wave
from unittest.mock import MagicMock

import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from stt_stream_helpers import _make_app, _recv_json

from kiro_crew.config.sections import STT_PROVIDER_OPENAI, SttConfig
from kiro_crew.dashboard import stt_stream
from kiro_crew.dashboard.handlers import core
from kiro_crew.stt import openai_compat, openai_stream
from kiro_crew.stt.openai_compat import SttRequestError

RATE = 16000
CHUNK = RATE // 10
pytestmark = pytest.mark.timeout(30)


def _config(**fields) -> SttConfig:
    fields.setdefault("openai_base_url", "http://127.0.0.1:1/v1")
    return SttConfig(enabled=True, provider=STT_PROVIDER_OPENAI, openai_model="asr-test", **fields)


def _room(secs: float) -> np.ndarray:
    rng = np.random.default_rng(1)
    return (rng.normal(0, 20, int(secs * RATE))).astype("<i2")


def _voice(secs: float) -> np.ndarray:
    rng = np.random.default_rng(2)
    return (rng.normal(0, 5000, int(secs * RATE))).clip(-32768, 32767).astype("<i2")


def _down(status_code: str = openai_compat.CODE_UNREACHABLE) -> SttRequestError:
    return SttRequestError(status_code, "The speech server is down.")


class _Server:
    """Stands in for the speech server: records each clip's length, answers in turn."""

    def __init__(self) -> None:
        self.clips: list[float] = []
        self.failures = 0
        self.delay = 0.0

    async def __call__(self, data, name, stt_config, *, key, timeout, raw=False) -> str:
        assert raw, "live text must not be tidied sentence by sentence"
        with wave.open(io.BytesIO(data)) as clip:
            assert (clip.getframerate(), clip.getnchannels(), clip.getsampwidth()) == (RATE, 1, 2)
            self.clips.append(clip.getnframes() / RATE)
        await asyncio.sleep(self.delay)
        if self.failures:
            self.failures -= 1
            raise _down()
        return f"text {len(self.clips)}."


@pytest.fixture
def server(monkeypatch):
    fake = _Server()
    monkeypatch.setattr(openai_compat, "transcribe_bytes", fake)
    monkeypatch.setattr(openai_compat, "_api_key", lambda: "")
    monkeypatch.setattr(openai_stream, "_RETRY_WAITS_SECS", (0.0, 0.0))
    return fake


async def _dictate(*parts: np.ndarray, live: bool = False, config: SttConfig | None = None):
    """Feed *parts* in browser-sized chunks and return every event until the end."""
    session = openai_stream.StreamingSession(config or _config())
    assert await session.start() is None
    if live:
        pcm = np.concatenate(parts)
        for at in range(0, pcm.size, CHUNK):
            await _feed(session, pcm[at : at + CHUNK])
            await asyncio.sleep(0.005)
    else:
        await _feed(session, *parts)
    await session.finish()
    events = [event async for event in session.events()]
    await session.close()
    return events


async def _feed(session, *parts: np.ndarray) -> None:
    pcm = np.concatenate(parts)
    for at in range(0, pcm.size, CHUNK):
        assert await session.feed(pcm[at : at + CHUNK].tobytes())


def _finals(events: list[dict]) -> list[str]:
    return [event["text"] for event in events if event["type"] == "final"]


class TestSentences:
    @pytest.mark.asyncio
    async def test_a_pause_ends_a_sentence(self, server):
        events = await _dictate(_room(0.5), _voice(1.5), _room(1.0), _voice(1.0), _room(0.2))
        assert len(_finals(events)) == 2

    @pytest.mark.asyncio
    async def test_no_audio_is_lost_or_sent_twice_across_a_cut(self, server):
        await _dictate(_room(0.5), _voice(1.5), _room(1.0), _voice(1.0), _room(1.0))
        # 5.0 s in all; the room tone after the last sentence ends is never sent.
        assert sum(server.clips) == pytest.approx(4.7, abs=0.1)

    @pytest.mark.asyncio
    async def test_room_tone_alone_is_never_sent(self, server):
        assert await _dictate(_room(4.0)) == []
        assert server.clips == []

    @pytest.mark.asyncio
    async def test_a_short_word_just_before_stop_is_kept(self, server):
        # 80 ms is too short to latch the detector and too short to show its own floor.
        await _dictate(_room(0.5), _voice(1.0), _room(0.9), _voice(0.08), _room(0.1))
        assert len(server.clips) == 2

    @pytest.mark.asyncio
    async def test_a_long_wait_before_speaking_is_not_sent(self, server):
        await _dictate(_room(6.0), _voice(1.0), _room(0.2))
        assert max(server.clips) < 3.0

    @pytest.mark.asyncio
    async def test_speech_without_a_pause_is_cut_at_the_ceiling(self, server, monkeypatch):
        monkeypatch.setattr(openai_stream, "_HARD_CUT_SECS", 2.0)
        events = await _dictate(_room(0.3), _voice(5.0))
        assert len(_finals(events)) >= 3
        assert max(server.clips) <= 2.2

    @pytest.mark.asyncio
    async def test_a_long_sentence_is_cut_at_a_short_gap(self, server, monkeypatch):
        monkeypatch.setattr(openai_stream, "_SOFT_CUT_SECS", 2.0)
        events = await _dictate(_room(0.3), _voice(2.5), _room(0.35), _voice(1.0))
        assert len(_finals(events)) == 2

    @pytest.mark.asyncio
    async def test_a_sample_split_between_frames_survives(self, server):
        session = openai_stream.StreamingSession(_config())
        await session.start()
        raw = np.concatenate((_room(0.5), _voice(1.0))).tobytes()
        for at in range(0, len(raw), 3201):
            await session.feed(raw[at : at + 3201])
        await session.finish()
        assert server.clips[-1] == pytest.approx(1.5, abs=0.01)
        await session.close()


class TestPartials:
    @pytest.mark.asyncio
    async def test_live_text_precedes_the_final_and_drops_the_blinking_stop(self, server):
        config = _config(partial_interval_ms=100)
        events = await _dictate(_room(0.3), _voice(4.0), live=True, config=config)
        kinds = [event["type"] for event in events]
        assert kinds[0] == "partial" and kinds[-1] == "final"
        assert not events[0]["text"].endswith(".")
        assert events[-1]["text"].endswith(".")

    @pytest.mark.asyncio
    async def test_a_partial_that_heard_the_whole_sentence_is_the_final(self, server):
        session = openai_stream.StreamingSession(_config(partial_interval_ms=100))
        await session.start()
        await _feed(session, _room(0.3), _voice(1.0), _room(0.3))
        await asyncio.sleep(0.05)
        await session.finish()
        events = [event async for event in session.events()]
        await session.close()
        assert [event["type"] for event in events] == ["partial", "final"]
        assert len(server.clips) == 1

    @pytest.mark.asyncio
    async def test_a_slow_server_never_has_two_requests_queued(self, server):
        server.delay = 0.1
        config = _config(partial_interval_ms=100)
        await _dictate(_room(0.3), _voice(4.0), live=True, config=config)
        # About 0.2 s of feeding: at most one request in flight per 0.1 s, plus the final.
        assert len(server.clips) <= 5


class TestFailures:
    @pytest.mark.asyncio
    async def test_a_failed_final_is_asked_again(self, server):
        server.failures = 2
        assert len(_finals(await _dictate(_room(0.3), _voice(1.0)))) == 1

    @pytest.mark.asyncio
    async def test_a_server_that_stays_down_is_reported_with_its_code(self, server):
        server.failures = 99
        events = await _dictate(_room(0.3), _voice(1.0))
        assert [event["type"] for event in events] == ["error"]
        assert events[0]["code"] == openai_compat.CODE_UNREACHABLE

    @pytest.mark.asyncio
    async def test_the_live_text_stands_in_when_the_final_fails(self, server):
        session = openai_stream.StreamingSession(_config(partial_interval_ms=100))
        await session.start()
        await _feed(session, _room(0.3), _voice(1.0))
        await asyncio.sleep(0.05)
        server.failures = 99
        await _feed(session, _voice(1.0))
        await session.finish()
        events = [event async for event in session.events()]
        await session.close()
        assert _finals(events) == ["text 1."]

    @pytest.mark.asyncio
    async def test_finish_gives_up_at_the_time_limit(self, server):
        server.delay = 60
        config = _config()
        config.timeout_secs = 0.05
        events = await _dictate(_room(0.3), _voice(1.0), config=config)
        assert events[-1]["code"] == openai_compat.CODE_TIMEOUT

    @pytest.mark.asyncio
    async def test_missing_configuration_refuses_to_start(self, server):
        session = openai_stream.StreamingSession(_config(openai_base_url=""))
        assert "stt.openai_base_url" in await session.start()
        assert session.failure.code == openai_compat.CODE_NOT_CONFIGURED
        await session.close()


@pytest.mark.asyncio
async def test_the_socket_streams_finals_after_stop(server, monkeypatch):
    cfg = type("Cfg", (), {"stt": _config()})()
    monkeypatch.setattr(stt_stream.KiroCrewConfig, "load", classmethod(lambda cls: cfg))
    monkeypatch.setattr(stt_stream, "check_origin", lambda r, require: True)
    async with TestClient(TestServer(_make_app())) as client:
        ws = await client.ws_connect("/api/ws/stt")
        assert (await _recv_json(ws))["type"] == "ready"
        await ws.send_bytes(np.concatenate((_room(0.3), _voice(1.0))).tobytes())
        await ws.send_json({"type": "stop"})
        frame = await _recv_json(ws)
        while frame["type"] == "partial":
            frame = await _recv_json(ws)
        assert frame["type"] == "final" and frame["text"].startswith("text")
        await ws.close()


class TestCleanup:
    """``/api/stt/polish`` with this provider asks its server, never the background model."""

    @pytest.fixture
    def polish(self, monkeypatch):
        monkeypatch.setattr(core, "_deny_app_token", lambda request, scope: None)
        monkeypatch.setattr(openai_compat, "_api_key", lambda: "")

        async def forbidden(*args, **kwargs):
            raise AssertionError("the background model must not see this transcript")

        monkeypatch.setattr("kiro_crew.llm_helpers.run_bg_oneliner", forbidden)

        async def ask(handler, text: str) -> dict:
            app = web.Application()
            app.router.add_post("/v1/text/cleanup", handler)
            async with TestServer(app) as upstream:
                cfg = type("Cfg", (), {})()
                cfg.stt = _config(openai_base_url=str(upstream.make_url("/v1")), polish=True)
                monkeypatch.setattr(core.KiroCrewConfig, "load", staticmethod(lambda: cfg))
                request = MagicMock()
                request.get.return_value = None

                async def body():
                    return {"text": text}

                request.json = body
                return json.loads((await core.api_stt_polish(request)).body)

        return ask

    @pytest.mark.asyncio
    async def test_the_server_may_change_words(self, polish):
        async def handler(request):
            assert (await request.json()) == {"text": "三点 不对 五点"}
            return web.json_response({"text": "5点"})

        answer = await polish(handler, "三点 不对 五点")
        assert answer["changed"] and answer["text"] == "5点"
        assert answer["original"] == "三点 不对 五点"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status,payload", [(404, {}), (500, {}), (200, {"text": ""})])
    async def test_a_failure_keeps_the_transcript(self, polish, status, payload):
        async def handler(request):
            return web.json_response(payload, status=status)

        answer = await polish(handler, "hello there")
        assert answer == {
            "ok": True,
            "changed": False,
            "text": "hello there",
            "original": "hello there",
        }
