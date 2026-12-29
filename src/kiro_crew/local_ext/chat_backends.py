"""LOCAL PATCH (not upstream): route ordinary dashboard chats to a backend by agent template.

Configured in the owner-only ``~/.kiro/crew/config.json`` (write-protected for the
agent's file tools, read-only inside the sandbox)::

    "local_ext": {"chat_backends": {"agents": {"codex-coder": "codex"}}}

Keys are agent TEMPLATE names (the agent a chat runs); values use the
``agent.acp_backend`` spelling (``kiro``, ``kas``, ``claude``, ``codex``, ...).

Rules (the ones upstream's per-chat backend review settled on):

* Precedence stays ``spawn_run(backend=)`` > this route > a Bot's harness pin >
  the member route > ``agent.acp_backend``. The route only supplies the
  ``backend_override`` the one gate (``members.select_provider_backend``) already
  takes, so it rides the ``spawn_run`` plumbing: warm-pool bypass, the session's
  stamp, ``allocation_identity`` for reset/compaction successors, per-backend model
  scoping and the provider-switch transcript replay.
* Only ordinary dashboard chats running a TEMPLATE. Never a Bot's own chat (DM),
  a Bot's worker, any member selection, an app slot, a channel-linked or mirrored
  chat, or a session bound to a remote Session Environment.
* A route naming a harness this gateway cannot start refuses the turn with an
  error row in the chat (:class:`ChatBackendUnavailable`); nothing falls back to
  the default backend.
* A live session on another backend than the chat should run on is reset before
  the claim, so the turn cold-starts on the right harness (Crew replays the
  transcript into it). For a chat with no route this happens only to a session
  this route started, so an unrouted chat keeps upstream behaviour exactly.
* A template may also name a Claude profile (:mod:`kiro_crew.local_ext.claude_profiles`,
  which states its own rules). It rides the same three call sites: the turn's
  allocation gains the profile's ``extra_env``, the prewarm is left to the first
  turn, and a live session under another Claude config directory is reset.
* Side Chat follows its main chat (:func:`side_route`): same backend, same profile,
  its own session.
* With neither a ``local_ext.chat_backends`` nor a ``local_ext.claude_profiles``
  object in the config, every function here answers "nothing to do".
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from kiro_crew.crewmate_harness import CrewmateHarnessUnavailable
from kiro_crew.local_ext.claude_profile_dirs import CONFIG_DIR_ENV
from kiro_crew.local_ext.claude_profiles import (
    ClaudeProfileUnavailable,
    agent_profiles,
    ensure_startable,
    profile_env,
    profile_for_template,
    stamped_config_dir,
)

logger = logging.getLogger(__name__)

SECTION = "local_ext"
FEATURE = "chat_backends"
CODE = "chat_backend_unavailable"


class ChatBackendUnavailable(CrewmateHarnessUnavailable):
    """A route names a harness this gateway cannot start (fail closed).

    A :class:`~kiro_crew.crewmate_harness.CrewmateHarnessUnavailable`, so every
    caller that already refuses an unstartable Bot pin (the turn's error path,
    the selection-capabilities 409, the eager-spawn refusal predicate) handles
    this one the same way. Never echoes the raw stored value.
    """

    code = CODE

    def __init__(self, template: str, stored: object) -> None:
        from kiro_crew.crewmate_harness import harness_label

        self.crew = ""
        self.stored = stored if isinstance(stored, str) else ""
        self.template = template
        label = harness_label(stored) if isinstance(stored, str) else "an unknown harness"
        RuntimeError.__init__(
            self,
            f"{CODE}: chats on agent {template!r} are routed to {label} "
            "(local_ext.chat_backends in ~/.kiro/crew/config.json), which this gateway "
            "cannot start. Fix or remove that route, or pick another agent for this "
            "chat. Nothing runs on another harness in its place.",
        )


# ── configuration ────────────────────────────────────────────────────────────


def feature_section(cfg: Any) -> dict | None:
    """The ``local_ext.chat_backends`` object, or ``None`` when not configured."""
    extra = getattr(cfg, "_extra_sections", None)
    section = extra.get(SECTION) if isinstance(extra, dict) else None
    feature = section.get(FEATURE) if isinstance(section, dict) else None
    return feature if isinstance(feature, dict) else None


def agent_routes(cfg: Any) -> dict | None:
    """The template -> backend map; ``{}`` when configured with no map, ``None`` when off."""
    feature = feature_section(cfg)
    if feature is None:
        return None
    agents = feature.get("agents")
    return agents if isinstance(agents, dict) else {}


def route_for_template(cfg: Any, template: str | None) -> str | None:
    """The runtime backend id *template*'s chats are routed to, or ``None``.

    ``None``: not configured, no entry, or an empty value (inherit). A value this
    gateway cannot start raises :class:`ChatBackendUnavailable`. Read as a stored
    ``agent.acp_backend`` is: ``kiro`` reads as KAS, the Kiro CLI harness being gone.
    """
    routes = agent_routes(cfg)
    if not routes or not template or template not in routes:
        return None
    stored = routes[template]
    if isinstance(stored, str) and not stored.strip():
        return None
    if not isinstance(stored, str):
        raise ChatBackendUnavailable(template, stored)
    from kiro_crew.crewmate_harness import CrewBackendPin

    try:
        return CrewBackendPin(template, stored.strip()).resolve()
    except CrewmateHarnessUnavailable as exc:
        raise ChatBackendUnavailable(template, stored.strip()) from exc


def default_backend(cfg: Any, session_key: str) -> str:
    """The backend *session_key* gets with no route, from the one selection gate."""
    from kiro_crew.crewmate_harness import crewmate_backend_pin
    from kiro_crew.members import select_provider_backend

    return select_provider_backend(
        session_key,
        cfg.agent.member_acp_backend,
        cfg.agent.acp_backend,
        crew_backend=crewmate_backend_pin(cfg, session_key),
    )


# ── which chats a route may apply to ─────────────────────────────────────────


def slot_is_routable(state: Any, slot: Any, session_key: str) -> bool:
    """Whether *slot* is an ordinary dashboard chat (in-memory checks only)."""
    from kiro_crew.members import (
        DM_SLOT_MODE,
        is_crewmate_worker_session,
        is_member_session_key,
    )

    if is_member_session_key(session_key) or is_crewmate_worker_session(session_key):
        return False
    if getattr(slot, "mode", "") == DM_SLOT_MODE:
        return False
    for attr in (
        "_app",
        "app_agent_owner",
        "linked_session_key",
        "_slack_channel",
        "_slack_linked",
        "channel_origin",
        "_channel_runtime_origin",
    ):
        if getattr(slot, attr, None):
            return False
    sessions = getattr(state, "sessions", None) if state is not None else None
    get_mirror = getattr(sessions, "get_mirror_link", None)
    if callable(get_mirror) and get_mirror(session_key) is not None:
        return False
    return True


def execution_is_template(execution: Any, selection_kind: str = "") -> bool:
    """Whether the chat runs a template as no member (a Bot worker keeps its member id)."""
    if execution is None:
        return selection_kind == "template"
    return getattr(execution, "selection_kind", "") == "template" and not getattr(
        execution, "member_id", None
    )


async def _runs_remotely(session_key: str) -> bool:
    from kiro_crew.session_environment import session_environments_enabled, session_runs_remotely

    if not session_environments_enabled():
        return False
    return await asyncio.to_thread(session_runs_remotely, session_key)


async def _routable(state: Any, slot: Any, session_key: str) -> bool:
    return slot_is_routable(state, slot, session_key) and not await _runs_remotely(session_key)


def _explicit_slot_backend(slot: Any) -> str | None:
    from kiro_crew.agent_sdk.backends import backend_from_stored, resolve_selected_backend

    pick = backend_from_stored(getattr(slot, "backend", "") or None)
    return resolve_selected_backend(pick) if isinstance(pick, str) else None


# ── the live session ─────────────────────────────────────────────────────────


def live_backend(provider: Any) -> str | None:
    """The backend a live provider's own capabilities name, or ``None``."""
    from kiro_crew.agent_sdk.capabilities import SessionCapabilities

    caps = getattr(provider, "capabilities", None)
    return caps.backend if isinstance(caps, SessionCapabilities) else None


def stamped_override(sessions: Any, session_key: str) -> str | None:
    """The ``backend_override`` the live session on *session_key* was started with."""
    table = getattr(sessions, "_sessions", None)
    fold = getattr(sessions, "_fold_key", None)
    if not isinstance(table, dict) or not callable(fold):
        return None
    value = getattr(table.get(fold(session_key)), "backend_override", None)
    return value if isinstance(value, str) else None


#: ``reset_if_mismatched``'s "Claude profiles are off, do not compare" argument.
_NO_PROFILES: Any = object()


def reset_if_mismatched(
    state: Any,
    slot: Any,
    session_key: str,
    route: str | None,
    default: str,
    *,
    config_dir: Any = _NO_PROFILES,
) -> bool:
    """Arm the turn's pre-claim reset when the live session runs on the wrong harness.

    The consume right before the claim (``_consume_pending_reset``) performs it, so
    the turn cold-starts on the right harness. Returns whether it armed.

    *config_dir*, handed over only while Claude profiles are configured, is the
    Claude config directory the chat should run under (``None`` for the default).
    A live session allocated under another one is on the wrong account, so it is
    reset the same way; only this module's allocations carry that stamp, so a chat
    with no profile is moved only when a profile started its session.
    """
    sessions = getattr(state, "sessions", None)
    provider = sessions.get_provider(session_key) if sessions is not None else None
    live = live_backend(provider) if provider is not None else None
    if live is None:
        return False
    should = route if route is not None else default
    if route is not None:
        wrong = live != route
    else:
        # No route: only a session a route started is ours to move back.
        wrong = stamped_override(sessions, session_key) is not None and live != default
    what = f"runs {live!r}, should run {should!r}"
    if not wrong and config_dir is not _NO_PROFILES:
        wrong = stamped_config_dir(sessions, session_key) != config_dir
        what = "runs under another Claude config directory than " + (
            "its profile's" if config_dir else "the default"
        )
    if not wrong:
        return False
    from kiro_crew.dashboard.session_control import arm_model_switch_reset

    logger.info(
        "local_ext.chat_backends: slot %s live session %s; resetting",
        getattr(slot, "key", "?"),
        what,
    )
    arm_model_switch_reset(state, slot)
    return True


# ── call sites ───────────────────────────────────────────────────────────────


class TurnKwargs(dict):
    """What :func:`turn_route` answers, for the two call sites that spread it.

    The mapping itself is what both take: ``{}`` or ``{"backend_override": <id>}``,
    read by the model ladder (``_inherited_default_model``) and by the allocation.
    :attr:`allocation` is the mapping plus what only ``get_or_create`` accepts (a
    Claude profile's ``extra_env``), so the allocation spreads that instead.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.allocation_only: dict[str, Any] = {}

    @property
    def allocation(self) -> dict[str, Any]:
        return {**self, **self.allocation_only}

    @property
    def binding(self) -> tuple[str, ...]:
        """What a Side Chat binding adds for this route; ``()`` when there is none."""
        if not self.allocation:
            return ()
        env = self.allocation_only.get("extra_env") or {}
        return ("local_ext", self.get("backend_override", ""), env.get(CONFIG_DIR_ENV, ""))


async def turn_route(
    state: Any,
    slot: Any,
    session_key: str,
    cfg: Any,
    agent: str | None,
    execution_context: Any,
) -> TurnKwargs:
    """Dashboard turn admission: the extra allocation kwargs for this turn.

    ``{}`` (no route, or the route names the backend the chat gets anyway, so the
    warm pool stays usable) or ``{"backend_override": <id>}``; a template with a
    Claude profile also carries ``extra_env`` in :attr:`TurnKwargs.allocation`.
    Also arms the reset of a live session on the wrong backend or under the wrong
    Claude config directory. Raises :class:`ChatBackendUnavailable` for a route,
    and :class:`~kiro_crew.local_ext.claude_profiles.ClaudeProfileUnavailable`
    for a profile, that cannot start, before any session is claimed.
    """
    profiles_on = cfg is not None and agent_profiles(cfg) is not None
    if cfg is None or (agent_routes(cfg) is None and not profiles_on):
        return TurnKwargs()
    if not execution_is_template(execution_context) or not await _routable(
        state, slot, session_key
    ):
        return TurnKwargs()
    template = agent or getattr(slot, "agent", "") or None
    profile = profile_for_template(cfg, template)
    pinned = _explicit_slot_backend(slot)
    if pinned is not None and profile is None:
        return TurnKwargs()
    route = route_for_template(cfg, template) if pinned is None else None
    default = default_backend(cfg, session_key) if pinned is None else pinned
    env: dict[str, str] | None = None
    if profile is not None:
        await ensure_startable(cfg, template or "", profile, default if route is None else route)
        env = profile_env(profile)
    if profiles_on:
        reset_if_mismatched(
            state, slot, session_key, route, default, config_dir=(env or {}).get(CONFIG_DIR_ENV)
        )
    else:
        reset_if_mismatched(state, slot, session_key, route, default)
    kwargs = TurnKwargs()
    if route is not None and route != default:
        kwargs["backend_override"] = route
    if env:
        kwargs.allocation_only["extra_env"] = env
    return kwargs


#: What :func:`side_route` refuses a Side Chat turn with; the message is for the panel.
SIDE_REFUSALS = (ChatBackendUnavailable, ClaudeProfileUnavailable)


async def side_route(
    state: Any, slot: Any, cfg: Any, *, agent: str | None = None, project: str | None = None
) -> TurnKwargs:
    """Side Chat (turn and footer): the extra allocation kwargs of *slot*'s side session.

    The backend and Claude profile a main-chat turn of *slot* takes, decided on the
    main chat's own key and execution record. It never touches the main chat's
    session, so unlike :func:`turn_route` it arms no reset: the caller puts
    :attr:`TurnKwargs.binding` in the side session's binding, and a change of it
    cold-starts that session alone. *agent* and *project* are the turn's one reading
    of the slot (default: the slot's current ones). Raises one of
    :data:`SIDE_REFUSALS` when the route or the profile cannot start, and the
    resolver's own error when a routed name's agent cannot be resolved.
    """
    if cfg is None:
        # The turn's own config load failed. Upstream then runs the default backend from
        # the session manager's last good config, so the route is read from that one.
        cfg = getattr(getattr(state, "sessions", None), "_cfg", None)
    if cfg is None or (agent_routes(cfg) is None and agent_profiles(cfg) is None):
        return TurnKwargs()
    from kiro_crew.dashboard.chat_utils import effective_session_key

    key = effective_session_key(slot)
    if not await _routable(state, slot, key):
        return TurnKwargs()
    name = agent or getattr(slot, "agent", "") or ""
    folder = project or getattr(slot, "project", "") or ""
    kind = getattr(slot, "agent_kind", "") or ""
    pinned = _explicit_slot_backend(slot)
    try:
        bindings = await asyncio.to_thread(_slot_bindings, cfg, key, name, folder, kind)
    except Exception:  # noqa: BLE001 - upstream's side turn runs the raw name then
        logger.warning("local_ext.chat_backends: side turn of %s unresolved", key, exc_info=True)
        if route_for_template(cfg, name) is None and profile_for_template(cfg, name) is None:
            return TurnKwargs()
        raise
    execution = getattr(bindings, "execution_context", None)
    if not execution_is_template(execution, getattr(bindings, "selection_kind", "")):
        return TurnKwargs()
    template = bindings.kiro_agent or name or None
    # The backend a side session gets with no override is ``agent.acp_backend``.
    default = default_backend(cfg, key)
    route = route_for_template(cfg, template) if pinned is None else pinned
    backend = default if route is None else route
    profile = profile_for_template(cfg, template)
    kwargs = TurnKwargs()
    if profile is not None:
        await ensure_startable(cfg, template or "", profile, backend)
        kwargs.allocation_only["extra_env"] = profile_env(profile)
    if backend != default:
        kwargs["backend_override"] = backend
    return kwargs


async def blocks_prewarm(state: Any, slot: Any, session_key: str, cfg: Any, bindings: Any) -> bool:
    """Eager spawn: whether a routed chat must be left to its first real turn.

    The prefetch allocates with no route and no profile, so it would register a
    session on the default backend under the default Claude config. A broken
    route or profile also blocks (the turn reports it).
    """
    if cfg is None or not (agent_routes(cfg) or agent_profiles(cfg)):
        return False
    execution = getattr(bindings, "execution_context", None)
    if not execution_is_template(execution, getattr(bindings, "selection_kind", "")):
        return False
    if not await _routable(state, slot, session_key):
        return False
    template = getattr(bindings, "kiro_agent", "") or slot.agent
    try:
        profile = profile_for_template(cfg, template)
        route = route_for_template(cfg, template) if _explicit_slot_backend(slot) is None else None
    except (ChatBackendUnavailable, ClaudeProfileUnavailable):
        return True
    blocked = profile is not None or (
        route is not None and route != default_backend(cfg, session_key)
    )
    if blocked:
        logger.info(
            "Eager spawn: %s has a backend route or a Claude profile; left to first turn",
            slot.key,
        )
    return blocked


def _slot_bindings(cfg: Any, session_key: str, agent: str, project: str, agent_kind: str) -> Any:
    """Blocking: the bindings a turn on *session_key* resolves."""
    from kiro_crew.config.loader import resolve_agent_bindings
    from kiro_crew.session_agent_selection import resolve_session_agent_bindings

    return resolve_session_agent_bindings(
        resolve_agent_bindings,
        cfg,
        session_key,
        agent or None,
        project or None,
        agent_kind=agent_kind,
    )


def _cold_slot_route(cfg: Any, slot: Any, session_key: str) -> str | None:
    """Blocking: the route a cold slot's next session takes, resolved like a turn."""
    try:
        bindings = _slot_bindings(
            cfg,
            session_key,
            getattr(slot, "agent", "") or "",
            getattr(slot, "project", "") or "",
            getattr(slot, "agent_kind", "") or "",
        )
    except Exception:  # noqa: BLE001 - a display read; the turn reports real errors
        logger.debug("local_ext.chat_backends: cold slot %s unresolved", session_key, exc_info=True)
        return None
    execution = getattr(bindings, "execution_context", None)
    if not execution_is_template(execution, getattr(bindings, "selection_kind", "")):
        return None
    route = route_for_template(cfg, bindings.kiro_agent or getattr(slot, "agent", "") or None)
    return None if route is None or route == default_backend(cfg, session_key) else route


async def slot_backend_override(cfg: Any, slot: Any, session_key: str) -> str | None:
    """A cold slot's ``backend_override`` (model picker / effort reads), or ``None``.

    Raises :class:`ChatBackendUnavailable` for a route that cannot start, which the
    callers already answer as they answer an unstartable Bot pin.
    """
    if cfg is None or not agent_routes(cfg) or not await _routable(None, slot, session_key):
        return None
    if _explicit_slot_backend(slot) is not None:
        return None
    return await asyncio.to_thread(_cold_slot_route, cfg, slot, session_key)


async def catalog_session_backend(state: Any, cfg: Any, session_key: str) -> str | None:
    """``GET /api/agents/catalog``'s ``session_backend`` for a routed chat, else ``None``.

    The config spelling of the harness the chat's CURRENT agent runs on. ``None``
    leaves the upstream answer in place (no route, no chat, or a broken route).
    """
    if not session_key or cfg is None or not agent_routes(cfg) or state is None:
        return None
    slot = getattr(state, "_slots", {}).get(session_key.split(":", 1)[-1])
    if slot is None:
        return None
    from kiro_crew.acp_backends import backend_to_stored
    from kiro_crew.dashboard.chat_utils import effective_session_key

    key = effective_session_key(slot)
    provider = state.sessions.get_provider(key) if getattr(state, "sessions", None) else None
    live = live_backend(provider) if provider is not None else None
    if live is not None:
        return backend_to_stored(live)
    try:
        route = await slot_backend_override(cfg, slot, key)
    except ChatBackendUnavailable:
        return None
    return backend_to_stored(route) if route is not None else None
