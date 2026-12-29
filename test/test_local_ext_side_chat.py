"""LOCAL PATCH: Side Chat follows its main chat's backend route and Claude profile.

Real side turns through ``_run_side_turn`` and real ``GET /api/chat/side/tools``
requests, with only the session manager, the model stream and the config faked.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp.test_utils import TestClient, TestServer
from chat_test_helpers import _make_state
from side_helpers import (  # noqa: F401 -- the fixture is used by name
    _SIDE_ANSWER,
    _SIDE_QUESTION,
    _capture_broadcasts,
    _make_side_app,
    _published_readonly_spec_fixture,
)

from kiro_crew.agent_sdk import backends as _backends
from kiro_crew.dashboard.handlers import side as side_mod
from kiro_crew.dashboard.side_state import SideState
from kiro_crew.dashboard.state import _ChatSlot  # noqa: F401 -- loads the slot module first
from kiro_crew.llm_helpers import ToolApprovalPolicy
from kiro_crew.local_ext import chat_backends as cb
from kiro_crew.local_ext import claude_profiles as cp

ROUTES = {"claude": "claude", "openai": "codex", "antigravity": "antigravity"}
PROFILES = {"claude": "cloud"}


@pytest.fixture(autouse=True)
def _host(monkeypatch, tmp_path):
    monkeypatch.setattr(
        _backends, "_selectable", {"", "kas", "claude", "codex", "antigravity", "opencode"}
    )
    monkeypatch.setattr(_backends, "_host_unservable", {})
    monkeypatch.setattr(side_mod, "claude_adapter_honours_session_options", lambda: True)
    for name in cp.PROVIDER_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    (tmp_path / ".claude-cloud").mkdir()
    monkeypatch.setattr(cp, "config_dir", lambda profile: str(tmp_path / f".claude-{profile}"))


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A side turn on a template chat; ``w.cfg(...)`` sets the config it loads."""
    w = SimpleNamespace(created=[], order=[], cloud=str(tmp_path / ".claude-cloud"))
    real_load = side_mod.KiroCrewConfig.load
    settings = {"backend": "claude", "ext": {}}

    def _load(*args, **kwargs):
        cfg = real_load(*args, **kwargs)
        cfg.agent.acp_backend = settings["backend"]
        cfg._extra_sections = {"local_ext": settings["ext"]} if settings["ext"] else {}
        return cfg

    monkeypatch.setattr(side_mod.KiroCrewConfig, "load", staticmethod(_load))

    def _bindings(_cfg, _key, agent, _project, _kind):
        return SimpleNamespace(
            kiro_agent=agent,
            selection_kind=w.kind,
            execution_context=SimpleNamespace(
                selection_kind=w.kind, member_id=None if w.kind == "template" else "m1"
            ),
        )

    def cfg(backend="claude", routes=None, profiles=None):
        ext = {}
        if routes is not None:
            ext["chat_backends"] = {"agents": routes}
        if profiles is not None:
            ext["claude_profiles"] = {"agents": profiles}
        settings.update(backend=backend, ext=ext)

    w.kind, w.cfg = "template", cfg
    monkeypatch.setattr(cb, "_slot_bindings", _bindings, raising=False)

    w.state = _make_state(tmp_path)
    w.events = _capture_broadcasts(w.state)
    w.state.sessions.get_mirror_link = MagicMock(return_value=None)
    w.state.sessions.release = MagicMock()

    async def _get_or_create(key, **kwargs):
        w.order.append(("create", key))
        w.created.append(kwargs)
        w.state.sessions.get_provider = MagicMock(return_value=MagicMock())
        return MagicMock(), True, False

    async def _destroy(key):
        w.order.append(("destroy", key))

    w.state.sessions.get_or_create = _get_or_create
    w.state.sessions.destroy = _destroy
    w.stream = AsyncMock(return_value=_SIDE_ANSWER)
    monkeypatch.setattr(side_mod, "stream_and_collect", w.stream)
    w.slot = w.state.get_or_create_slot("parent")
    w.slot.agent = "claude"
    w.slot._side = SideState(open=True, created_at="2026-01-01T00:00:00Z")

    async def turn(run_id="r1"):
        w.slot._side.append_user(_SIDE_QUESTION)
        w.slot._side.last_run_id = run_id
        w.slot._side.is_complete = False
        await side_mod._run_side_turn(w.state, w.slot, run_id, _SIDE_QUESTION, is_first_turn=True)

    async def tools(query="?slot=parent"):
        async with TestClient(TestServer(_make_side_app(w.state))) as client:
            resp = await client.get("/api/chat/side/tools" + query)
            assert resp.status == 200
            return await resp.json()

    w.turn, w.tools = turn, tools
    return w


def _policy(w):
    return w.stream.await_args.kwargs["approval_policy"]


def _errors(w):
    return [d["content"] for _t, d in w.events if d.get("is_error")]


@pytest.mark.asyncio
async def test_a_side_turn_runs_under_the_main_chats_claude_profile(world):
    world.cfg("claude", ROUTES, PROFILES)
    await world.turn()
    (kwargs,) = world.created
    assert kwargs["extra_env"] == {"CLAUDE_CONFIG_DIR": world.cloud}
    assert kwargs["side_read_only"] is True
    assert "backend_override" not in kwargs  # already the default backend
    assert _policy(world) is ToolApprovalPolicy.READ_ONLY


@pytest.mark.asyncio
@pytest.mark.parametrize("agent", ["openai", "antigravity"])
async def test_a_routed_harness_is_never_given_claudes_read_only_allowance(world, agent):
    """The default backend is claude (read-only capable); the routed one is not."""
    world.cfg("claude", ROUTES, PROFILES)
    world.slot.agent = agent
    await world.turn()
    (kwargs,) = world.created
    assert kwargs["backend_override"] == ROUTES[agent]
    assert "extra_env" not in kwargs
    assert "side_read_only" not in kwargs
    assert _policy(world) is ToolApprovalPolicy.REJECT_ALL
    assert (await world.tools())["read_only_tools"] is False


@pytest.mark.asyncio
async def test_a_route_to_claude_gets_the_read_only_shape_over_another_default(world):
    world.cfg("opencode", ROUTES, PROFILES)
    await world.turn()
    (kwargs,) = world.created
    assert kwargs["backend_override"] == "claude"
    assert kwargs["extra_env"] == {"CLAUDE_CONFIG_DIR": world.cloud}
    assert kwargs["side_read_only"] is True
    assert _policy(world) is ToolApprovalPolicy.READ_ONLY
    assert (await world.tools())["read_only_tools"] is True
    # Without the slot the answer is the configured default's, as upstream.
    assert (await world.tools(""))["read_only_tools"] is False


@pytest.mark.asyncio
async def test_the_chats_own_harness_pick_outranks_the_route(world):
    world.cfg("claude", {"openai": "claude"}, {})
    world.slot.agent, world.slot.backend = "openai", "codex"
    await world.turn()
    assert world.created[0]["backend_override"] == "codex"
    assert _policy(world) is ToolApprovalPolicy.REJECT_ALL


@pytest.mark.asyncio
async def test_a_changed_route_cold_starts_only_the_side_session(world, monkeypatch):
    from kiro_crew.dashboard import session_control

    armed = MagicMock()
    monkeypatch.setattr(session_control, "arm_model_switch_reset", armed)
    side_key = f"side:parent:{world.slot._side.gen}"
    world.cfg("claude", ROUTES, PROFILES)
    await world.turn("r1")
    await world.turn("r2")
    assert world.order == [("create", side_key)] * 2  # same route: kept
    world.order.clear()
    world.cfg("claude", ROUTES, {})  # the profile is gone
    await world.turn("r3")
    assert world.order == [("destroy", side_key), ("create", side_key)]
    assert "extra_env" not in world.created[-1]
    world.order.clear()
    world.cfg("claude", {"claude": "codex"}, {})
    await world.turn("r4")
    assert world.order == [("destroy", side_key), ("create", side_key)]
    armed.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("routes", "profiles", "code"),
    [
        ({"claude": "no-such-harness"}, {}, cb.CODE),
        (ROUTES, {"claude": "no-such-profile"}, cp.CODE),
        ({"claude": "codex"}, PROFILES, cp.CODE),
    ],
)
async def test_a_route_that_cannot_start_is_an_error_and_runs_nothing(
    world, routes, profiles, code
):
    world.cfg("claude", routes, profiles)
    world.slot._side.queue_append("next question")
    await world.turn()
    assert world.created == []
    world.stream.assert_not_awaited()
    assert code in _errors(world)[-1]
    assert world.slot._side.is_complete is True
    assert len(world.slot._side.queue) == 1  # held, not spent on the same refusal
    assert (await world.tools())["read_only_tools"] is False


@pytest.mark.asyncio
async def test_a_missing_profile_directory_is_an_error(world, tmp_path):
    (tmp_path / ".claude-cloud").rmdir()
    world.cfg("claude", ROUTES, PROFILES)
    await world.turn()
    assert world.created == []
    assert cp.CODE in _errors(world)[-1]


@pytest.mark.asyncio
async def test_an_unresolved_routed_agent_runs_nothing(world, monkeypatch):
    def _boom(*_a):
        raise RuntimeError("no bindings")

    monkeypatch.setattr(cb, "_slot_bindings", _boom)
    world.cfg("claude", ROUTES, PROFILES)
    await world.turn()
    assert world.created == [] and _errors(world)
    world.slot.agent = "unlisted"
    await world.turn("r2")
    assert len(world.created) == 1  # no route to lose: upstream's fallback


@pytest.mark.asyncio
async def test_an_unreadable_config_still_keeps_the_route_and_grants_no_tools(world, monkeypatch):
    world.cfg("claude", ROUTES, PROFILES)
    world.state.sessions._cfg = side_mod.KiroCrewConfig.load()

    def _unreadable(*_a, **_k):
        raise OSError("config unreadable")

    monkeypatch.setattr(side_mod.KiroCrewConfig, "load", staticmethod(_unreadable))
    await world.turn()
    (kwargs,) = world.created
    assert kwargs["extra_env"] == {"CLAUDE_CONFIG_DIR": world.cloud}
    assert _policy(world) is ToolApprovalPolicy.REJECT_ALL


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["off", "unlisted", "bot"])
async def test_an_unrouted_side_turn_is_upstreams(world, case):
    if case == "off":
        world.cfg("claude")
    else:
        world.cfg("claude", ROUTES, PROFILES)
    if case == "unlisted":
        world.slot.agent = "kirocrew"
    if case == "bot":
        world.kind = "member"
    await world.turn()
    (kwargs,) = world.created
    assert set(kwargs) == {"agent", "cwd", "start_priority", "side_read_only"}
    assert world.slot._side.binding == (kwargs["agent"], "", "claude_read_only")


@pytest.mark.asyncio
async def test_the_footer_answer_for_a_slot_is_scoped_to_its_app(world):
    world.slot._app = "someone-elses-app"
    app = _make_side_app(world.state)

    async def _as_other_app(request, handler):
        request["app"] = "other-app"
        return await handler(request)

    from aiohttp import web

    app.middlewares.append(web.middleware(_as_other_app))
    async with TestClient(TestServer(app)) as client:
        assert (await client.get("/api/chat/side/tools?slot=parent")).status == 404
