"""Trusted API preparation and observation of the canonical durable FIFO."""
import asyncio
import contextvars
from contextvars import ContextVar
from contextlib import contextmanager, suppress
from functools import partial
import hmac
import json
import logging
import re
import threading
import uuid

from gateway.config import Platform
from gateway.session_api import bind_api_steps, restore_api_session, run_steps, run_steps_off_loop
from gateway.session_authority import admission_row
from gateway.session_persistence import authority_persistence
from gateway.session_results import admission_result
from persistence.authority.vocabulary import STEERING
from persistence.core.canonical import canonical_json
from persistence.core.errors import AuthorityRefusal

api_execution: ContextVar[dict | None] = ContextVar('api_execution', default=None)
_SETTINGS_PREFIX = 'gateway.api.settings.v1.'
# Request-owned sinks an API observer may register for its admission's execution.
_OBSERVER_KEYS = ('stream_delta_callback', 'tool_start_callback', 'tool_complete_callback',
                  'reasoning_callback', 'status_callback', 'interim_assistant_callback')
_TOOL_SINKS = {'tool_start_callback', 'tool_complete_callback'}
_SETTING_KEYS = ('ephemeral_system_prompt', 'requested_model', 'requested_provider',
                 'model_options', 'route', 'session_model', 'confirmed_runtime_lock',
                 'requested_runtime', 'route_source', 'room_dispatch', 'room_execution_policy',
                 'session_history_delivery')
_OWNER_SCOPE_RE = re.compile(r'[0-9a-f]{64}')


class AdmissionQueued(AuthorityRefusal):
    """The owner retired while this API admission was still queued. Unlike a refused request, the
    input is committed: the row stays queued and the next owner runs it exactly once, so a client
    that resends it submits the work twice. ``str()`` is the message every API surface shows."""

    MESSAGE = 'Hermes is restarting. Your input is saved and will run once when it is back; do not resend it.'

    def __init__(self):
        super().__init__('admission_queued')
        self.args = (self.MESSAGE,)


def api_settings(authority, ref):
    saved = authority_persistence(authority).state_meta.get(_SETTINGS_PREFIX + ref.session_id)
    return json.loads(saved) if saved else {}


def check_api_turn(authority, ref, payload):
    live = authority.sessions[ref.session_id]
    if live.source.platform == Platform.API_SERVER:
        restore_api_session(authority, ref.session_id)
    adapter = authority.runner._adapter_for_source(live.source)
    if adapter is None or getattr(adapter, 'gateway_runner', None) is not authority.runner:
        raise AuthorityRefusal('runtime_draining')
    if 'api_turn_v1' in payload:
        data = payload['api_turn_v1']
        # 'browser_control' is accepted and ignored: admissions persisted while the removed
        # browser-extension control existed may carry it and must still recover.
        if (set(data) - {'history', 'settings', 'turn_author', 'media', 'run_owner_scope', 'browser_control',
                         'relay_metadata', 'resume_unanswered', 'durable_approvals', 'approval_session_key',
                         'display_kind', 'surface', 'client_message_id'}
                or data.get('resume_unanswered', True) is not True
                or data.get('durable_approvals', True) is not True
                or ('approval_session_key' in data and not isinstance(data['approval_session_key'], str))
                or not {'history', 'settings'} <= set(data)
                or not isinstance(data.get('relay_metadata', {}), dict)
                or (data['history'] is not None and not isinstance(data['history'], list))
                or ('run_owner_scope' in data and not _valid_owner_scope(data['run_owner_scope']))
                or ('browser_control' in data and not _valid_browser_control(data['browser_control']))
                or ('client_message_id' in data and not _valid_client_message_id(data['client_message_id']))
                or ('surface' in data and not _valid_surface(data['surface']))):
            raise AuthorityRefusal('invalid_params')
        if set(data['settings']) - set(_SETTING_KEYS):
            raise AuthorityRefusal('invalid_params')
    settings = payload.get('api_turn_v1', {}).get('settings') or api_settings(authority, ref)
    check_api_settings(adapter, settings)
    return adapter


def _valid_owner_scope(value):
    return isinstance(value, str) and _OWNER_SCOPE_RE.fullmatch(value) is not None


_CLIENT_MESSAGE_ID_RE = re.compile(r'[A-Za-z0-9_-]{1,64}')


def _valid_client_message_id(value):
    """A safe client idempotency token or None (defense-in-depth; the door also validates)."""
    return isinstance(value, str) and _CLIENT_MESSAGE_ID_RE.fullmatch(value) is not None


def _valid_browser_control(value):
    return (isinstance(value, dict) and set(value) == {'principal', 'transport_family'}
            and isinstance(value['principal'], str) and value['principal'].startswith('principal:')
            and value['transport_family'] in ('local-api', 'remote-api'))


def _request_browser_control():
    """Browser control was removed upstream; nothing is bound (a persisted 'browser_control' is accepted and ignored)."""
    return


_SURFACE_RE = __import__('re').compile(r'^[a-z0-9|_-]{0,64}$')


def _valid_surface(value):
    """A surface string must be a strict allow-list token (never prose / spaces / newlines):
    it lands in the client-controlled region of the system prompt, so anything else is
    rejected outright. Redundant with the header-seam sanitize (defense-in-depth)."""
    return isinstance(value, str) and _SURFACE_RE.fullmatch(value) is not None


def _request_surface():
    """The authenticated request's client surface (Mercury's X-Hermes-Surface header),
    as the middleware derived + sanitized it; never client JSON."""
    from gateway.platforms.api_server import _api_request_surface
    value = _api_request_surface.get()
    return value if _valid_surface(value) else None


def _rebind_browser_control(adapter, data):
    """Browser control was removed upstream: never rebind a persisted principal."""
    return


def api_session_vars():
    """Session-context fields an executing API admission binds beyond the shared source:
    #98619 history-delivery provenance. ``{}`` when no API admission is executing."""
    current = api_execution.get()
    if current is None:
        return {}
    return {'session_history_delivery': current['settings'].get('session_history_delivery') or '',
            'surface': current.get('surface') or ''}


def check_api_settings(adapter, settings):
    dispatch = settings.get('room_dispatch')
    # A room policy is only ever issued with the dispatch it was verified for; a policy-only
    # blob (e.g. queued by an older build) would otherwise widen the operator's API config.
    if dispatch is None and settings.get('room_execution_policy') is not None:
        raise AuthorityRefusal('permission_denied')
    if dispatch is None and getattr(adapter, 'room_turns_only', False):
        raise AuthorityRefusal('runtime_draining')  # no api_server platform is running here
    if dispatch is not None:
        from gateway.hosted_room_peer import HostedMemberDispatch, GatewayRoomCatalog
        from gateway.platforms.api_server_room_grants import _local_room_catalog
        from gateway import hosted_rooms
        bound = HostedMemberDispatch.from_mapping(dispatch)
        if bound.target_install_id != hosted_rooms.local_authority_gateway_id():
            raise AuthorityRefusal('permission_denied')
        _, catalog = _local_room_catalog(adapter, bound.target_profile, bound.target_install_id)
        current = GatewayRoomCatalog.from_mapping(catalog)
        if (current.catalog_digest != bound.capability_digest
                or current.execution_policy.as_mapping() != settings.get('room_execution_policy')):
            raise AuthorityRefusal('permission_denied')
    return adapter


@contextmanager
def api_policy_scope():
    current = api_execution.get()
    policy = current['settings'].get('room_execution_policy') if current else None
    token = None
    if policy is not None:
        from gateway.hosted_room_execution_policy import RoomExecutionPolicy, bind_room_execution_policy
        token = bind_room_execution_policy(RoomExecutionPolicy.from_mapping(policy))
    try:
        yield
    finally:
        if token is not None:
            from gateway.hosted_room_execution_policy import reset_room_execution_policy
            reset_room_execution_policy(token)


def admit_api_turn(adapter, **kwargs):
    """Admit inline (sync callers and tests); the HTTP doors use ``admit_api_turn_async``."""
    return run_steps(admit_api_steps(adapter, **kwargs))


async def admit_api_turn_async(adapter, steps=None, **kwargs):
    """``admit_api_turn`` (or *steps*, a generator ending in ``admit_api_steps``) with every SQLite
    write off the owner loop, in admission order."""
    from gateway.session_authorities import require_active_authority
    from gateway.session_runtime_workers import cancel_turn_warmup
    authority = require_active_authority(adapter.gateway_runner)
    cancel_turn_warmup(adapter.gateway_runner)
    admitted = await run_steps_off_loop(authority, steps or admit_api_steps(adapter, **kwargs), orphaned=schedule_orphan)
    await _settle_stop_word(adapter, authority, admitted, kwargs)
    return admitted




async def _settle_stop_word(adapter, authority, admitted, kwargs):
    """S1 runtime kill-switch: a natural-language stop word, classified by ``agent.stopwords``, is
    enforced as a REAL runtime Cancel BEFORE the message is forwarded to the model. It interrupts
    the session's active run / cancels its queued admissions (reusing ``stop_session`` ->
    ``authority.interrupt``/``cancel_queued`` — never a second cancel mechanism) and settles its
    own admission as cancelled so the stop word is never sent to the model. With no active run
    there is nothing to abort, so no external cancel is dispatched; the stop word is still settled
    here (never forwarded). Any control-plane failure fails safe to cancelled (stopped), never
    keeps running."""
    from agent.stopwords import is_stop_word
    user_message = kwargs.get('user_message')
    if not (isinstance(user_message, str) and is_stop_word(user_message)):
        return
    authority_, ref, row = admitted
    # Cancel the session's in-flight or queued work through the shared control-plane helper (the
    # same primitives the physical Stop button reuses). Best-effort, forever safe.
    from gateway.platforms.api_server_authority_runs import stop_session
    try:
        await stop_session(adapter, authority_, ref)
    except Exception:
        pass  # fail-safe: the stop admission is still settled as cancelled below
    # Settle THIS admission as cancelled so the stop word is never forwarded to the model.
    import uuid
    from gateway.session_contract import SessionActor
    actor = SessionActor('api', authority_.profile_id,
                      frozenset({'session:submit', 'session:control'}), 'api-stop:' + uuid.uuid4().hex)
    try:
        await authority_.cancel_queued(actor, ref, row['admission_id'])
    except Exception:
        pass  # already settled/claimed: the store still reports it as cancelled



def schedule_orphan(admitted):
    """A caller cancelled while its admission committed never observes it: its drain runs anyway."""
    authority, ref, row = admitted[:3]
    if row['status'] == 'queued':
        authority._schedule(ref)


def admit_api_steps(adapter, **kwargs):
    # ``/p/<profile>/`` middleware scoped this request; the routed home's authority admits it.
    from gateway.session_authorities import require_active_authority
    authority = require_active_authority(adapter.gateway_runner, lambda: adapter._ensure_store())
    store = authority_persistence(authority)
    sid = kwargs.get('session_id') or uuid.uuid4().hex
    declared_key = kwargs.get('gateway_session_key') if kwargs.get('bind_declared_conversation') else None
    if declared_key:
        from gateway.session_api import declared_api_session
        sid = declared_api_session(store, declared_key) or sid
    # Every API door (chat header, runs session_id, /api/sessions/{id}/chat, Responses chain) may
    # name a compression continuation; the binding, FIFO and retry identity live on its root.
    sid = authority.logical_owner(sid)
    authority._require_admission_open()
    settings = {key: kwargs.get(key) for key in _SETTING_KEYS}
    # Route credentials remain in the server's configuration, never admission JSON.
    route = settings.get('route')
    if route and route.get('api_key'):
        alias = settings.get('requested_model')
        configured = adapter._model_routes.get(alias)
        if configured != route:
            raise AuthorityRefusal('permission_denied')
        settings['route'] = {k: v for k, v in route.items() if k != 'api_key'}
    _turn_v1 = {
        'history': None if kwargs.get('history_from_session') else kwargs['conversation_history'],
        'settings': settings,
    }
    _approval_key = kwargs.get('approval_session_key')
    if _approval_key:
        # Turn-unique run_id for the native producer to bind; only when a turn carries one.
        _turn_v1['approval_session_key'] = _approval_key
    payload = json.loads(canonical_json({'text': kwargs['user_message'], 'api_turn_v1': _turn_v1}))
    run_owner_scope = kwargs.get('run_owner_scope')
    if run_owner_scope is not None:
        if not _valid_owner_scope(run_owner_scope):
            raise AuthorityRefusal('invalid_params')
        # This opaque namespace is persisted in the same row/transaction as
        # admission. It is never a bearer credential or execution input.
        payload['api_turn_v1']['run_owner_scope'] = run_owner_scope
    browser_control = _request_browser_control()
    if browser_control is not None:
        # Server-derived like the owner scope: the admission keeps the identity the legacy
        # path bound for its executor, so execution and recovery can rebind it.
        payload['api_turn_v1']['browser_control'] = browser_control
    surface = _request_surface()
    if surface is not None:
        # Client surface (Mercury's X-Hermes-Surface), sanitized at the header seam and
        # re-validated here (defense-in-depth). Carried in the admission like browser_control
        # so the executing/recovered turn can bind it into the session context.
        payload['api_turn_v1']['surface'] = surface
    # Refuse a foreign-surface target before committing any media for it (a refused
    # admission otherwise retains its image bytes under native-inputs/ forever).
    existing = store.sessions.get(sid)
    if existing is not None and existing.source not in ('api_server', 'bot_room'):
        raise AuthorityRefusal('permission_denied')
    if kwargs.get('turn_author') is not None:
        from agent.turn_author import parse_turn_author
        author = parse_turn_author(kwargs['turn_author'])
        if author is None:
            raise AuthorityRefusal('invalid_params')
        payload['api_turn_v1']['turn_author'] = author
    if kwargs.get('resume_unanswered_turn'):
        # The session-chat door's one policy-gated re-run (#115325): its failed attempt left this text as
        # the transcript's unanswered tail, which the turn adopts instead of appending it again.
        payload['api_turn_v1']['resume_unanswered'] = True
    if kwargs.get('durable_approvals'):
        # /v1/runs admissions stay answerable through GET/POST /v1/runs/{id}/approval even across restart recovery.
        payload['api_turn_v1']['durable_approvals'] = True
    if kwargs.get('relay_metadata'):
        # The request's Relay metadata rides the admission to the turn it describes (main passed it
        # to ``run_conversation``); it is client JSON, so it is part of the exact-retry identity.
        payload['api_turn_v1']['relay_metadata'] = kwargs['relay_metadata']
    _cmid = kwargs.get('client_message_id')
    if _cmid:
        # Client idempotency key (validated at the door). Rides the admission to the durable
        # user row's display_metadata so the client matches its optimistic turn by EXACT id.
        payload['api_turn_v1']['client_message_id'] = _cmid

    _display_kind = kwargs.get('notification_display_kind')
    if _display_kind == 'internal_notification':
        # The gateway's own wake self-post (background completion / terminal watch) persists its
        # user row as a machinery notice, not a user bubble. Trusted: only the private-bound
        # gateway self-post may send hermes_display_kind; ordinary clients cannot author it.
        payload['api_turn_v1']['display_kind'] = _display_kind
    request_id = kwargs.get('request_id') or kwargs.get('active_run_id') or uuid.uuid4().hex
    if not isinstance(kwargs['user_message'], list):
        return (yield from _admit_api_payload(authority, adapter, sid, request_id, payload, settings, declared_key, kwargs))
    from gateway.session_api_media import commit_api_images
    from gateway.session_ingress_media import capture_lease, drop_capture_lease, release_unheld_media
    # Content-addressed bytes another admission may name are held from capture until this one
    # commits or is refused: a concurrent release would otherwise unlink them in between.
    with capture_lease():
        payload['api_turn_v1']['media'] = commit_api_images(kwargs['user_message'])
        # Retained bytes belong to an accepted admission. A refused request (or an exact retry of a
        # retired one, whose references were erased) owns nothing, so its bytes are collected unless
        # another admission holds them.
        release = partial(release_unheld_media, store, payload['api_turn_v1']['media'])
        try:
            admitted = yield from _admit_api_payload(authority, adapter, sid, request_id, payload, settings, declared_key, kwargs)
        except Exception:
            drop_capture_lease()
            yield release
            raise
    yield release
    return admitted


def _admit_api_payload(authority, adapter, sid, request_id, payload, settings, declared_key, kwargs):
    from persistence.authority.admissions import ApiTargetClaim
    store = authority_persistence(authority)
    row = store.admissions.retired_replay(epoch=authority.epoch, principal_id='api',
        session_id=sid, request_id=request_id, payload=payload)
    if row is not None:
        check_api_settings(adapter, settings)
        from gateway.session_contract import SessionRef
        return authority, SessionRef(authority.profile_id, sid), admission_row(row)
    ref = yield from bind_api_steps(authority, sid, hosted_dispatch=kwargs.get("room_dispatch"), declared_key=declared_key,
                                    caller_key=kwargs.get('gateway_session_key'), walked_from=kwargs.get('walked_from'))
    check_api_turn(authority, ref, payload)
    # In the admission's own off-loop transaction: one target per request id (an Idempotency-Key; a
    # deleted session's tombstone still spends a client key), and the session's settings for its later
    # payload-less (internal) turns, committed with the admitted turn rather than by the drain (N50).
    target = ApiTargetClaim(settings=payload['api_turn_v1']['settings'], client_key=bool(kwargs.get('request_id')))
    try:
        row, _created = yield lambda: store.admissions.admit(
            epoch=authority.epoch, principal_id='api', session_id=sid, request_id=request_id, payload=payload,
            gate=authority.gate_refusal(), api_target=target)
    except AuthorityRefusal as exc:
        if _has_running_loop():  # the inline ``admit_api_turn`` may run with no loop to drain on
            authority._wake_full_fifo(ref, exc)
        raise
    return authority, ref, admission_row(row)


def _has_running_loop():
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def owns_api_run(adapter, run_id, owner_scope):
    """Match a caller scope against one canonical API admission, failing closed."""
    if not _valid_owner_scope(owner_scope):
        return False
    from gateway.platforms.api_server_authority_runs import run_admission
    try:
        owned = run_admission(adapter, run_id)
    except AuthorityRefusal:
        # Duplicate admissions for one run are an unanswered ownership question.
        return False
    if owned is None:
        return False
    try:
        stored = owned[1]['payload']['api_turn_v1']['run_owner_scope']
    except (KeyError, TypeError):
        return False
    return _valid_owner_scope(stored) and hmac.compare_digest(stored, owner_scope)


def recover_api_turns(adapter):
    """Recover committed work only after the real API adapter is published. A parked profile's
    retained (retiring) authority is not served: its store is never read here."""
    from gateway.session_authorities import owner_scope, serving_authorities
    for authority in serving_authorities(adapter.gateway_runner):
        # Startup is unscoped (the launch profile's home): each profile's media root, config and
        # API bindings must pair with its own state.db, never the launch profile's.
        with owner_scope(authority):
            recover_authority_api_turns(adapter, authority)


# Profile dir -> the startup image sweep still running for that store (one in flight per store).
_STARTUP_SWEEPS: dict = {}
_STARTUP_SWEEPS_LOCK = threading.Lock()


def _collect_unheld_api_images_off_loop(store, authority):
    """Startup's retained-image sweep reads every transcript row (``_history_mentions``): on a large
    store that is minutes of CPU, and run inline it blocked the event loop past the liveness
    watchdog, so every restart was killed with exit 75 and retried until the page cache was warm.
    Run it on a daemon thread instead, in the caller's owner scope (``copy_context`` carries the
    profile's home override). Concurrent turns are safe: ``release_unheld_media`` re-checks holders
    under the write lock, as the post-delete sweep in ``api_server`` already relies on; a store
    failure is logged inside ``collect_unheld_api_images``. An adapter reconnect re-runs recovery:
    while this store's sweep is still running, it is not started again. The sweep is the profile's
    work (``track_owner_thread``): retirement waits for it before releasing the store, and a
    retiring profile starts none. A sweep the host cannot start is dropped from both registries (the
    files wait for the next sweep), so it never holds retirement or blocks a later sweep."""
    from gateway.session_ingress_media import collect_unheld_api_images
    from gateway.session_runtime_workers import track_owner_thread, untrack_owner_thread
    if getattr(authority, 'retiring', False):
        return
    key = str(store.scope.profile_dir)
    with _STARTUP_SWEEPS_LOCK:
        running = _STARTUP_SWEEPS.get(key)
        if running is not None and running.is_alive():
            return
        ctx = contextvars.copy_context()
        sweep = _STARTUP_SWEEPS[key] = threading.Thread(
            target=ctx.run, args=(collect_unheld_api_images, store), name='api-image-startup-sweep', daemon=True)
        track_owner_thread(authority, sweep)
        try:
            sweep.start()
        except RuntimeError:
            del _STARTUP_SWEEPS[key]
            untrack_owner_thread(authority, sweep)
            logging.getLogger(__name__).warning('Startup API image sweep could not start; files stay for the next sweep', exc_info=True)


def recover_authority_api_turns(adapter, authority):
    import logging
    store = authority_persistence(authority)
    try:
        from gateway.session_api_media import compact_settled_api_payloads
        compact_settled_api_payloads(store)
        targets = sorted(store.admissions.pending_targets(statuses=frozenset({'queued'}), principal_id='api'))
        for sid in targets:
            try:
                ref = restore_api_session(authority, sid)
                pending = store.admissions.list(session_id=sid)
                if any(row.status == 'unknown' for row in pending):
                    continue
                for row in pending:
                    if row.status == 'queued':
                        check_api_turn(authority, ref, row.payload)
                authority._schedule(ref)
            except AuthorityRefusal as exc:
                from gateway.session_local_recovery import _refused_check
                logging.getLogger(__name__).warning('API session %s paused: %s', sid, _refused_check(exc))
    finally:
        # Started after this pass's own reads: on a store without a pooled reader the scan holds the
        # read path, and recovery here must not queue behind it.
        _collect_unheld_api_images_off_loop(store, authority)


async def _persist_context_usage(adapter, admitted, usage):
    """Persist this session's last-known CURRENT context snapshot (used = the producer's current
    occupancy figure, window = the model's context length) so a client can render a used/window
    gauge on session load without a live turn. The producer derives occupancy from the compressor
    (last_prompt_tokens, clamped) -- never the cumulative billing sum -- and a value over the
    window is clamped here so the gauge never reads >100%. Best-effort: a metadata write must
    never break a turn, so every failure is swallowed."""
    import logging
    import time
    try:
        _authority, ref, _row = admitted
        session_id = getattr(ref, 'session_id', None)
        if not session_id or not isinstance(usage, dict):
            return
        used = usage.get('context_used')
        if not used:
            # The caller's usage dict can omit context_used (the producer returns {} when it
            # has no recorded occupancy). Re-derive from the LIVE authoritative agent so the
            # ring still persists last-known occupancy instead of staying NULL — the live
            # gauge already does this via get_authoritative_occupancy (context_breakdown.py),
            # which is why the ring pops to life during a turn and reverts on reload.
            try:
                _auth, _ref, _r = admitted
                _live = _auth.agent(_ref) if (_auth is not None and _ref is not None) else None
                if _live is not None:
                    from agent.compaction.context_breakdown import get_authoritative_occupancy
                    _fields = get_authoritative_occupancy(_live)
                    _used = _fields.get('context_used')
                    if _used:
                        usage = dict(usage)  # don't mutate the caller's dict
                        usage['context_used'] = _used
                        usage['context_window'] = _fields.get('context_max')
                        usage['context_source'] = _fields.get('context_source') or 'provider_usage'
                        used = _used
            except Exception:
                used = None  # re-derive is best-effort; never break the turn
        if not used:
            return
        used = max(0, int(used))
        window = int(usage.get('context_window') or 0)
        model = usage.get('model') or ''
        store = adapter._store_beside(await adapter._ensure_store_async())
        if store is None:
            return
        if not model:
            _rec = await asyncio.to_thread(store.sessions.get, session_id)
            model = (getattr(_rec, 'model', None) or '') if _rec is not None else ''
        if window <= 0 and model:
            from agent.model_metadata import get_model_context_length_async
            window = int(await get_model_context_length_async(model) or 0)
        if window <= 0:
            return
        # Current occupancy must never read over the model window (>100% gauge): clamp. The
        # produced value is already the compressor's last_prompt_tokens (never the cumulative
        # billing sum), where a running += would read false >100% on long sessions.
        used = min(used, window)
        # Persist the compressor threshold too so the client's 'Compacts at' survives a
        # reload (the live-runtime path already sends it at api_server.py:5576; storing it
        # here is what lets the on-load context_usage payload surface it). Best-effort:
        # absent compressor -> omit the key; the client shows the live value or 'n/a'.
        threshold = 0
        try:
            if _live is not None:
                _cc = getattr(_live, "context_compressor", None)
                threshold = int(getattr(_cc, "threshold_tokens", 0) or 0)
        except Exception:
            threshold = 0
        _payload = {'used': used, 'window': window, 'model': model, 'updated_at': time.time()}
        if threshold > 0:
            _payload['threshold'] = threshold
        await asyncio.to_thread(store.sessions.update_context_usage, session_id, _payload)
    except Exception:
        logging.getLogger(__name__).debug('context_usage persist skipped', exc_info=True)


async def _persist_turn_usage(adapter, admitted, usage):
    """Persist the settled assistant reply's token usage onto its message row so a client
    can show a per-message token badge on history load (no live turn needed). Best-effort:
    a metadata write must never break a turn, so every failure is swallowed."""
    import logging
    try:
        _authority, ref, _row = admitted
        session_id = getattr(ref, 'session_id', None)
        if not session_id or not isinstance(usage, dict):
            return
        in_tok = usage.get('input_tokens')
        out_tok = usage.get('output_tokens')
        tot = usage.get('total_tokens')
        if tot is None and (in_tok is not None or out_tok is not None):
            tot = int(in_tok or 0) + int(out_tok or 0)
        if tot is None:
            return
        db = adapter._ensure_session_db()
        if db is None:
            return
        db.update_latest_assistant_usage(
            session_id, int(in_tok or 0), int(out_tok or 0), int(tot))
    except Exception:
        logging.getLogger(__name__).debug('turn usage persist skipped', exc_info=True)


async def run_api_turn(adapter, *, approval_notify_callback=None, approval_session_key=None,
                       clarify_notify_callback=None, stop_on_cancel=False, on_admitted=None, **kwargs):
    admission, cancelled = admit_api_turn_async(
        adapter,
        # Thread the turn-unique run_id (approval_session_key) into the admission payload so the
        # native/TurnRunner producer parks gateway approvals under run_id, resolved FIFO by the
        # run-scoped leg. The resolver alias below keeps /v1/runs/{id}/approval working unchanged.
        approval_session_key=(approval_session_key if (approval_notify_callback is not None and approval_session_key) else None),
        **kwargs), False
    if stop_on_cancel:
        # A streaming chat request is cancelled only when its client left (#145750): its turn stops
        # instead of running on. An in-flight admission is waited out, not orphaned, so the row it
        # commits is stopped below. Every other cancelled observer only detaches.
        admission = asyncio.ensure_future(admission)
        try:
            admitted = await asyncio.shield(admission)
        except asyncio.CancelledError:
            admitted, cancelled = await admission, True
    else:
        admitted = await admission
    if on_admitted is not None:
        try:
            on_admitted(admitted)
        except Exception:
            logging.getLogger(__name__).debug('on_admitted callback failed', exc_info=True)
    has_approval = approval_notify_callback is not None and approval_session_key
    if not has_approval and clarify_notify_callback is None:
        result, usage = await observe_api_turn(admitted, **kwargs)
        await _persist_context_usage(adapter, admitted, usage)
        await _persist_turn_usage(adapter, admitted, usage)
        return result, usage
    # A streaming surface advertises its own run id (``chatcmpl-*`` / ``run_*``): bind it to this
    # exact admission so ``/v1/runs/{id}/approval`` answers the shared, generation-fenced prompt,
    # and hand that prompt to the stream's notifier in the event shape it already emits.
    aliases = adapter._run_admission_aliases
    bound = False
    if has_approval:
        aliases[approval_session_key] = admitted[2]['admission_id']
        bound = True

    def sink(event_type, prompt):
        if event_type == 'approval.request':
            choices = prompt.get('choices') or ()
            approval_notify_callback({  # ty: ignore[not-callable] -- has_approval (above) guarantees the callback is set
                **{k: v for k, v in prompt.items() if k not in ('kind', 'prompt_id', 'choices')},
                'request_id': prompt['prompt_id'], 'allow_session': 'session' in choices,
                'allow_permanent': 'always' in choices})
        elif event_type == 'clarify.request' and clarify_notify_callback is not None:
            # Forward the shared (session_authority) clarify.request onto the run's own
            # stream notifier; expose the pending control's id as ``clarify_id``, the wire
            # key the api_server client POSTs back to resolve it. Keep question/choices/
            # multi_select so the ClarifyCard renders.
            clarify_notify_callback({
                **{k: v for k, v in prompt.items() if k not in ('kind', 'prompt_id')},
                'clarify_id': prompt['prompt_id']})
    try:
        if cancelled:
            raise asyncio.CancelledError
        with observe_api_controls(admitted, sink):
            result, usage = await observe_api_turn(admitted, **kwargs)
    except asyncio.CancelledError:
        if stop_on_cancel and not getattr(admitted[0], 'api_observers', {}).get(admitted[2]['admission_id']):
            # The same generation-fenced Stop as POST /v1/runs/{id}/stop, on this exact admission.
            from gateway.platforms.api_server_authority_runs import stop_run
            try:
                await stop_run(adapter, approval_session_key)
            except AuthorityRefusal:
                pass  # already settled, or its execution is unknown: nothing to stop
            adapter._stopping_run_ids.discard(approval_session_key)  # no run outlives this stream
        raise
    finally:
        if bound and aliases.get(approval_session_key) == admitted[2]['admission_id']:
            aliases.pop(approval_session_key)
    await _persist_context_usage(adapter, admitted, usage)
    await _persist_turn_usage(adapter, admitted, usage)
    return result, usage


async def observe_api_turn(admitted, **kwargs):
    authority, ref, row = admitted
    store = authority_persistence(authority)
    # The admission-time snapshot is stale once a drain already running ahead claims and settles
    # (or a stop cancels) the row; a waiter registered after that is never resolved. The current
    # row decides, read with no suspension before the waiter is registered.
    current = store.admissions.get(admission_id=row['admission_id'])
    status = row['status'] if current is None else current.status
    if status == 'unknown':
        raise AuthorityRefusal('unknown_execution')
    # A row handed to the running claim (``transfer_to_running``) settles with that claim: wait for it.
    if status == 'terminal' and (current is None or current.outcome != STEERING):
        result, usage = _settled_api_result(authority, row['admission_id'])
        callback = kwargs.get('stream_delta_callback')
        if callback:
            callback(result.get('final_response') or '')
        return result, usage
    waiter = authority.waiters.setdefault(row['admission_id'], asyncio.get_running_loop().create_future())
    observers = getattr(authority, 'api_observers', None)
    if observers is None:
        observers = authority.api_observers = {}
    observer = {key: kwargs[key] for key in _OBSERVER_KEYS if kwargs.get(key) is not None}
    if kwargs.get('tool_progress_callback') is not None and not observer.keys() & _TOOL_SINKS:
        # Progress-only (the session chat stream): the producer's own tool.started / tool.completed
        # events with its preview and failure verdict. Structured observers keep only theirs.
        observer['tool_progress_callback'] = kwargs['tool_progress_callback']
    registered = observers.setdefault(row['admission_id'], [])
    registered.append(observer)
    try:
        authority._publish_pending(ref)
        authority._schedule(ref)
        await asyncio.shield(waiter)
    except AuthorityRefusal as exc:
        # Retirement releases every observer with runtime_draining, the same reason a refused
        # request gets. This one's input is admitted: say so while the row is still queued.
        current = store.admissions.get(admission_id=row['admission_id'])
        if exc.reason == 'runtime_draining' and current is not None and current.status == 'queued':
            raise AdmissionQueued() from exc
        raise
    finally:
        # Shielding keeps the canonical turn alive past a cancelled request; only this
        # request's observer leaves, and the entry itself goes once the last one is gone.
        registered.remove(observer)
        if not registered:
            observers.pop(row['admission_id'], None)
    return _settled_api_result(authority, row['admission_id'])


def _settled_api_result(authority, admission_id):
    store = authority_persistence(authority)
    saved = admission_result(store, admission_id)
    if saved is None:
        current = store.admissions.get(admission_id=admission_id)
        if current.outcome in ('cancelled', 'interrupted'):
            # ``interrupted``: its text was steered into a turn that then did not complete.
            return {'final_response': '', 'interrupted': True, 'completed': False}, {}
        if current.outcome == 'steered':
            # Delivered into the running turn (``if_busy: steer``): that turn's run carries the answer.
            return {'final_response': '', 'completed': True, 'steered': True}, {}
        raise AuthorityRefusal('unknown_execution')
    return saved['result'], saved['usage']


_CONTROL_EVENTS = frozenset({'approval.request', 'approval.settled', 'clarify.request', 'clarify.settled'})


@contextmanager
def observe_api_controls(admitted, sink):
    """Project the same approval/clarify prompts WS viewers receive to ``sink(type, payload)``
    for the admission's lifetime; ``sink`` runs under the stream lock.

    An exact retry joins an admission whose prompt may already be pending: it was published
    before this observer existed, so it is replayed from the shared pending controls (the
    source ``GET /v1/runs/{id}`` reports). Subscribing and snapshotting in ONE stream-lock hold
    is the consistent cut: prompts are registered and answered under that lock, so each one is
    either in the snapshot or arrives live (never both), and one already answered is absent."""
    authority, ref, row = admitted
    from gateway.session_retirement import restore_retired
    restore_retired(authority, ref.session_id)  # idle between its bind and this admission's commit
    live = authority.sessions.get(ref.session_id)
    if live is None:
        # Deleted or pruned: only an exact retry of a settled (retired) receipt reaches here,
        # and a settled admission has no prompts left to project.
        yield
        return
    events = live.event_stream

    seen_requests: set[str] = set()

    class _Observer:
        _api_admission_id = row['admission_id']

        def __call__(self, frame):
            params = frame['params']
            if params.get('admission_id') == row['admission_id'] and params.get('type') in _CONTROL_EVENTS:
                payload = params.get('payload') or {}
                if params['type'].endswith('.request') and payload.get('prompt_id'):
                    seen_requests.add(payload['prompt_id'])
                sink(params['type'], payload)

    observer = _Observer()

    # Register live observer first (under events.lock, zero storage I/O), read admission status outside
    # the lock, then replay any already-open prompt not yet delivered live: unrelated tool frames
    # cannot invalidate setup or block scheduling an already-admitted turn.
    with events.lock:
        events.observers.add(observer)
    try:
        current = admission_row(authority_persistence(authority).admissions.get(admission_id=row['admission_id'])) or row
        if current['status'] == 'started':
            with events.lock:
                for prompt in live.controls.snapshot(ref.session_id, current['generation']):
                    pid = prompt.get('prompt_id')
                    if pid and pid in seen_requests:
                        continue
                    if pid:
                        seen_requests.add(pid)
                    sink(prompt['kind'] + '.request', prompt)
    except BaseException:
        with events.lock:
            events.observers.discard(observer)
        raise
    try:
        yield
    finally:
        with events.lock:
            events.observers.discard(observer)


def prepare_api_execution(authority, ref, payload):
    adapter = check_api_turn(authority, ref, payload)
    data = payload.get('api_turn_v1')
    settings = data['settings'] if data else api_settings(authority, ref)
    content = payload['text']
    if data and isinstance(content, list):
        from gateway.session_api_media import restore_api_images
        content = restore_api_images(content, data.get('media') or [])
    return {'adapter': adapter, 'settings': settings, 'history': data['history'] if data else None,
            'content': content, 'turn_author': data.get('turn_author') if data else None,
            'relay_metadata': data.get('relay_metadata') if data else None,
            'client_message_id': data.get('client_message_id') if data else None,
            'resume_unanswered': bool(data and data.get('resume_unanswered')),
            'durable_approvals': bool(data and data.get('durable_approvals')),
            'browser_control': _rebind_browser_control(adapter, data),
            'approval_session_key': data.get('approval_session_key') if data else None,
            'surface': (data.get('surface') if data and _valid_surface(data.get('surface')) else None),
            'live': authority.sessions[ref.session_id]}


def _api_observers(authority, session_id):
    execution = authority.sessions[session_id].event_stream.execution
    admission_id = execution.get('admission_id') if execution else None
    return tuple(getattr(authority, 'api_observers', {}).get(admission_id, ()))


def _notify_observers(authority, session_id, key, *args, **kwargs):
    """Observer callbacks are request-owned sinks; one that raises (closed socket, torn-down
    loop) must not abort canonical execution or starve the other observers. Returns whether
    any observer accepted the event."""
    import logging
    accepted = False
    for observer in _api_observers(authority, session_id):
        callback = observer.get(key)
        if callback:
            try:
                callback(*args, **kwargs)
                accepted = True
            except Exception:
                logging.getLogger(__name__).warning('API observer %s failed for %s', key, session_id, exc_info=True)
    return accepted


def observed_status_callback(owner, status):
    """*status* (may be None) with this admission's API observers ahead of it, fenced like the rest."""
    authority, session_id, generation = owner

    def status_callback(kind, message=None):
        with suppress(AuthorityRefusal):
            authority.with_running_generation(
                session_id, generation,
                lambda: _notify_observers(authority, session_id, 'status_callback', kind, message))
        if status is not None:
            status(kind, message)
    return status_callback


def wire_api_observers(agent, owner, want_interim):
    """Hand this admission's API observers (Chat/Responses SSE, runs) the agent's reasoning,
    status, commentary and tool progress callbacks, the ones the direct API path gave the agent
    itself. Each event is fenced to the exact running claim, so a settled worker's late callback is inert;
    the turn's own status/commentary sinks keep running after the observers."""
    authority, session_id, generation = owner

    def publish(key, *args, **kwargs):
        try:
            return authority.with_running_generation(
                session_id, generation, lambda: _notify_observers(authority, session_id, key, *args, **kwargs))
        except AuthorityRefusal:
            return False

    interim = agent.interim_assistant_callback

    def interim_assistant_callback(text, *, already_streamed=False):
        publish('interim_assistant_callback', text, already_streamed=already_streamed)
        if interim is not None:
            interim(text, already_streamed=already_streamed)
    progress = agent.tool_progress_callback

    def tool_progress_callback(event_type, *args, **kwargs):
        if event_type in ('tool.started', 'tool.completed',
                          'subagent.start', 'subagent.complete', 'subagent.progress'):
            publish_api_tool_progress(authority, session_id, generation, event_type, *args, **kwargs)
        if progress is not None:
            return progress(event_type, *args, **kwargs)
    agent.reasoning_callback = lambda text: publish('reasoning_callback', text)
    agent.status_callback = observed_status_callback(owner, agent.status_callback)
    agent.tool_progress_callback = tool_progress_callback
    if want_interim:
        agent.interim_assistant_callback = interim_assistant_callback


def publish_api_event(authority, session_id, event_type, payload):
    if event_type == 'message.delta' and payload['text'] is not None:  # a None segment boundary is viewer-only
        return _notify_observers(authority, session_id, 'stream_delta_callback', payload['text'])
    return False


def publish_api_tool_progress(authority, session_id, generation, *args, **kwargs):
    """A ``tool_progress_callback`` tool event as its producer emitted it, for the admission's
    progress-only observers; never inferred again from formatted or bounded result text."""
    try:
        authority.with_running_generation(
            session_id, generation, lambda: _notify_observers(authority, session_id, 'tool_progress_callback', *args, **kwargs))
    except AuthorityRefusal:
        return


def publish_api_tool_event(authority, session_id, generation, event_type, call_id, tool_name, args, result=None):
    """Real tool arguments/results for the admission's API observers (Responses streaming,
    runs SSE); never part of the shared viewer event stream."""
    def emit():
        if event_type == 'tool.start':
            _notify_observers(authority, session_id, 'tool_start_callback', call_id, tool_name, args or {})
        elif event_type == 'tool.complete':
            _notify_observers(authority, session_id, 'tool_complete_callback', call_id, tool_name, args or {}, result)

    try:
        authority.with_running_generation(session_id, generation, emit)
    except AuthorityRefusal:
        return


def api_runtime_locked():
    """The executing API admission's settings when they carry a confirmed Browser model lock, else
    None. Main's ``_create_agent`` passes ``fallback_model=None`` under the lock and refuses a
    settled turn whose served runtime differs from it (``_turn_runtime_metadata``)."""
    current = api_execution.get()
    return current if current and current['settings'].get('confirmed_runtime_lock') else None


def prepare_api_runtime(model, runtime_kwargs):
    current = api_execution.get()
    if current is None:
        return model, runtime_kwargs
    options = current['settings']
    route = options.get('route')
    configured = current['adapter']._model_routes.get(options.get('requested_model'))
    if configured and {k: v for k, v in configured.items() if k != 'api_key'} == route:
        route = configured
    model, _, _, _ = current['adapter']._select_agent_runtime(runtime_kwargs, model,
        requested_model=options.get('requested_model'), requested_provider=options.get('requested_provider'),
        route=route, session_model=options.get('session_model'),
        confirmed_runtime_lock=bool(options.get('confirmed_runtime_lock')),
        gateway_session_key=None, session_id=None)
    if options.get('confirmed_runtime_lock'):
        # The lock's provider as the catalog resolved it (a named ``providers:`` entry -> ``custom``):
        # the settled turn is checked against this, not the request's alias (#148601).
        current['resolved_runtime'] = {'provider': runtime_kwargs.get('provider') or ''}
    return model, runtime_kwargs
