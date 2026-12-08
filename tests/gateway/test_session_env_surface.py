"""_set_session_env must bind HERMES_SURFACE from the executing API admission (#Mercury).

Mercury stamps X-Hermes-Surface; prepare_api_execution carries it into the
api_execution ContextVar, and the system-prompt builder appends
"Client surface: <token>." when HERMES_SURFACE is bound.  The seam that makes
that true is HermesRunner._set_session_env: it must pass the surface through to
set_session_vars like session_history_delivery.
"""

from types import SimpleNamespace

from gateway.config import Platform
from gateway.run import GatewayRunner
from gateway.session_api_turn import api_execution, api_session_vars
from gateway.session_context import (
    get_session_env, _SESSION_HISTORY_DELIVERY, _VAR_MAP, _UNSET,
)

_SURFACE_TOKEN = 'webkit|desktop-browser|browser|fine|gfm'


def _admission_settings_dict():
    """Minimal api_execution payload; api_session_vars only reads ['settings'] and .get('surface')."""
    return {'settings': {}, 'surface': _SURFACE_TOKEN, 'history': None, 'content': 'x'}


def _stub_context():
    """A SessionContext-shaped stub: _set_session_env reads actor_*/turn_event/session_*."""
    source = SimpleNamespace(
        platform=Platform.API_SERVER,  # hashable: _set_session_env keys an adapter dict by it
        chat_id='', chat_type=None, chat_name='', thread_id=None,
        user_id=None, user_id_alt=None, user_name=None, message_id=None,
        profile='', scope_id='', parent_chat_id='', shared_session=False,
    )
    return SimpleNamespace(
        source=source, actor_user_id=None, actor_user_name=None,
        turn_event=None, session_key='', session_id='',
    )


def _reset_all_session_vars():
    for var in _VAR_MAP.values():
        var.set(_UNSET)


def test_set_session_env_binds_surface_from_api_execution():
    """An executing API turn's surface reaches HERMES_SURFACE (history delivery stays '')."""
    _reset_all_session_vars()
    token = api_execution.set(_admission_settings_dict())
    runner = object.__new__(GatewayRunner)
    try:
        assert api_session_vars() == {'session_history_delivery': '', 'surface': _SURFACE_TOKEN}
        tokens = runner._set_session_env(_stub_context())
        try:
            assert get_session_env('HERMES_SURFACE') == _SURFACE_TOKEN
            assert _SESSION_HISTORY_DELIVERY.get() == ''
        finally:
            runner._clear_session_env(tokens)
    finally:
        api_execution.reset(token)
        _reset_all_session_vars()


def test_set_session_env_binds_empty_surface_without_admission(monkeypatch):
    """No executing admission: surface binds as '' (never leaks across turns)."""
    # An inherited HERMES_SURFACE in the real environment would leak through the
    # _UNSET -> os.environ fallback; the test asserts the BINDING, not the host env.
    monkeypatch.delenv('HERMES_SURFACE', raising=False)
    _reset_all_session_vars()
    assert api_execution.get() is None
    runner = object.__new__(GatewayRunner)
    tokens = runner._set_session_env(_stub_context())
    try:
        assert get_session_env('HERMES_SURFACE') == ''
    finally:
        runner._clear_session_env(tokens)
        _reset_all_session_vars()
