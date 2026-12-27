"""``session.stats`` and the context-length resolver must stay off the event loop: the sync
resolver can block on an HTTPS metadata fetch (models.dev), which froze the whole gateway
once. The stats handler defers ``usage_stats`` to a worker thread and the sync resolver
refuses on-loop entry; the async twin keeps working on its worker thread."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest


def _agent():
    # A compressor without a resolved window (0) forces _context into _context_length_metadata,
    # which reaches the (possibly network-blocking) model-metadata resolver.
    return SimpleNamespace(model='probe-model-xyz',
                           context_compressor=SimpleNamespace(context_length=0, last_prompt_tokens=0))


def _connection(agent):
    async def resolve(actor, ref):
        return None
    # upstream's stats() resolves the logical segment owner first; an authority always carries
    # its storage handle, here one whose lineage lookup finds no row (ref passes through).
    store = SimpleNamespace(lineage=SimpleNamespace(tip=lambda sid: sid),
                            sessions=SimpleNamespace(get=lambda sid: None))
    authority = SimpleNamespace(resolve=resolve, agent=lambda ref: agent, persistence=store,
                                sessions=SimpleNamespace(get=lambda sid: SimpleNamespace()))
    return SimpleNamespace(authority=authority, actor=SimpleNamespace())


@pytest.mark.asyncio
async def test_stats_defers_usage_stats_off_loop(monkeypatch):
    import agent.model_metadata as mm
    from gateway.session_usage import stats

    def probe(model, *args, **kwargs):
        try:
            asyncio.get_running_loop()
        except RuntimeError:  # a worker thread: exactly where the sync resolver belongs
            return 123456
        probe.observed_loop = True
        raise AssertionError('get_model_context_length ran on the event loop inside stats()')
    probe.observed_loop = False
    monkeypatch.setattr(mm, 'get_model_context_length', probe)
    monkeypatch.setattr('gateway.session_usage.compacted_context', lambda *a, **k: {})
    monkeypatch.setattr('gateway.session_usage.carried_compression_count', lambda *a, **k: 0)
    monkeypatch.setattr('gateway.session_usage.stored_warm_until', lambda *a, **k: None)

    agent = _agent()
    ref = SimpleNamespace(session_id='s')
    result = await stats(_connection(agent), ref, {'session_id': 's'})
    assert result['context_length'] == 123456
    assert not probe.observed_loop, 'stats ran the resolver on the event loop (blocking HTTPS fetch risk)'


@pytest.mark.asyncio
async def test_sync_resolver_refuses_on_loop(monkeypatch):
    from agent.model_metadata import get_model_context_length
    for name in ('fetch_model_metadata', '_resolve_provider_aware_context_length',
                 '_query_anthropic_context_length', '_resolve_custom_endpoint_context_length',
                 '_resolve_custom_codex_route_context_length', '_probe_local_context_length',
                 '_resolve_endpoint_context_length', '_resolve_bedrock_context_length',
                 '_resolve_moa_context_length'):
        if hasattr(__import__('agent.model_metadata', fromlist=[name]), name):
            monkeypatch.setattr('agent.model_metadata.' + name,
                                _make_network_assertion_raisers(name))
    with pytest.raises(RuntimeError):
        get_model_context_length('probe-model-xyz')


def _make_network_assertion_raisers(name):
    def raiser(*args, **kwargs):
        raise AssertionError(f'{name} would perform a blocking fetch; the guard must refuse first')
    return raiser


@pytest.mark.asyncio
async def test_async_twin_still_works():
    from agent.model_metadata import get_model_context_length_async
    assert await get_model_context_length_async('probe-model-xyz', config_context_length=128000) == 128000
