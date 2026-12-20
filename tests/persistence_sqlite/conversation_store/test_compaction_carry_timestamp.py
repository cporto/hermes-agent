"""Carried copies keep their original timestamp across in-place compactions (#155151).

The agent hands compaction its live rows without a ``timestamp``. The store adopts it from the durable
row, but on main it looked for that row only after deactivating it, so every carried copy was
re-stamped with the compaction time. That gave it a second display slot: the desktop transcript and
the resumed display painted an already delivered reply twice.
"""

from collections import Counter
from pathlib import Path

from persistence.sqlite._holder import StoreHolder

from persistence.sqlite.conversation._store.messages import (
    append_message,
    archive_and_compact,
    display_message_count,
    get_active_message_watermark,
    get_messages,
    get_messages_as_conversation,
)
from persistence.sqlite.conversation._store.sessions import create_session


def _live_without_timestamps(db, sid):
    return [{k: v for k, v in m.items() if k != "timestamp"} for m in get_messages_as_conversation(db, sid)]


def test_repeated_in_place_compaction_paints_each_message_once(tmp_path):
    db = StoreHolder(Path(tmp_path) / "state.db")
    sid, ts = "carry", 1727000000.0
    create_session(db, sid, source="desktop")
    turns = []
    for n in range(4):
        append_message(db, sid, "user", f"ask {n}", timestamp=ts + 10 * n)
        append_message(db, sid, "assistant", f"reply {n}", timestamp=ts + 10 * n + 1)
        turns.append(n)
        if n in (1, 3):  # two compactions; each carries the last two turns as the agent holds them
            live = _live_without_timestamps(db, sid)
            archive_and_compact(db, sid, [{"role": "user", "content": f"[summary {n}]"}] + live[-4:], tail_count=4)

    shown = [m for m in get_messages(db, sid, include_compacted=True) if not str(m.get("content")).startswith("[summary")]
    painted = Counter(m["content"] for m in shown)
    assert {text: count for text, count in painted.items() if count > 1} == {}, painted
    assert set(painted) == {f"{kind} {n}" for n in turns for kind in ("ask", "reply")}
    # Every stored generation of a message keeps the timestamp it was first written with.
    stamps = {}
    for row in db._read_all(
            "SELECT message_uid, timestamp FROM messages WHERE session_id = ? AND message_uid IS NOT NULL", (sid,)):
        stamps.setdefault(row[0], set()).add(row[1])
    assert all(len(values) == 1 for values in stamps.values()), stamps


def test_kept_prefix_noop_pass_keeps_rows_and_timestamps(tmp_path):
    db = StoreHolder(Path(tmp_path) / "state.db")
    sid = "noop"
    create_session(db, sid, source="desktop")
    append_message(db, sid, "user", "first", timestamp=100.0)
    append_message(db, sid, "assistant", "second", timestamp=101.0)
    before = db._read_all(
        "SELECT id, timestamp, display_order, active, compacted FROM messages WHERE session_id = ? ORDER BY id", (sid,))
    count_before = display_message_count(db, sid)

    archive_and_compact(db, sid, get_messages_as_conversation(db, sid), tail_count=0)

    after = db._read_all(
        "SELECT id, timestamp, display_order, active, compacted FROM messages WHERE session_id = ? ORDER BY id", (sid,))
    assert [tuple(r) for r in after] == [tuple(r) for r in before]
    assert display_message_count(db, sid) == count_before
    assert [m["timestamp"] for m in get_messages(db, sid, include_compacted=True)] == [100.0, 101.0]


def test_kept_prefix_row_does_not_donate_its_timestamp(tmp_path):
    db = StoreHolder(Path(tmp_path) / "state.db")
    sid = "kept-donor"
    create_session(db, sid, source="desktop")
    append_message(db, sid, "user", "start", timestamp=99.0)
    append_message(db, sid, "user", "hi", timestamp=100.0)
    watermark = get_active_message_watermark(db, sid)
    append_message(db, sid, "assistant", "bridge", timestamp=101.0)
    append_message(db, sid, "user", "hi", timestamp=102.0)
    rows = get_messages_as_conversation(db, sid, include_row_ids=True)
    first, second, _bridge, later = rows
    carried = {k: v for k, v in later.items() if k != "timestamp"}

    archive_and_compact(db, sid, [first, second, carried], watermark=watermark, tail_count=0)

    hi_rows = [m for m in get_messages(db, sid, include_compacted=True)
               if m["role"] == "user" and m["content"] == "hi"]
    assert [m["timestamp"] for m in hi_rows] == [100.0, 102.0]


def test_carried_copy_does_not_adopt_a_clone_timestamp(tmp_path):
    db = StoreHolder(Path(tmp_path) / "state.db")
    sid = "clone-donor"
    create_session(db, sid, source="desktop")
    append_message(db, sid, "user", "seed", timestamp=90.0)
    watermark = get_active_message_watermark(db, sid)
    append_message(db, sid, "user", "hi", timestamp=101.0)  # concurrent tail, cloned not carried
    append_message(db, sid, "user", "hi", timestamp=103.0)  # held and carried
    rows = get_messages_as_conversation(db, sid, include_row_ids=True)
    carried = {k: v for k, v in rows[-1].items() if k != "timestamp"}

    archive_and_compact(db, sid, [{"role": "assistant", "content": "[summary]"}, carried],
                        watermark=watermark, tail_count=1)

    hi_rows = [m for m in get_messages(db, sid, include_compacted=True)
               if m["role"] == "user" and m["content"] == "hi"]
    assert sorted(m["timestamp"] for m in hi_rows) == [101.0, 103.0]


def test_read_heal_draws_a_restamped_transcript_once(tmp_path):
    db = StoreHolder(Path(tmp_path) / "state.db")
    sid = "restamped"
    create_session(db, sid, source="desktop")
    uid = "u" * 32
    append_message(db, sid, "user", "hello", timestamp=100.0, message_uid=uid)
    append_message(db, sid, "user", "hello", timestamp=200.0, message_uid=uid)
    db._execute_write(lambda conn: conn.execute(
        "UPDATE messages SET active = 0, compacted = 1 WHERE session_id = ? AND timestamp = 200.0", (sid,)))

    rows = get_messages(db, sid, include_compacted=True)
    assert len(rows) == 1
    assert rows[0]["content"] == "hello"
    assert rows[0]["timestamp"] == 100.0
    assert display_message_count(db, sid) == len(rows) == 1
    convo = get_messages_as_conversation(db, sid, include_compacted=True)
    assert [(m["content"], m["timestamp"]) for m in convo] == [("hello", 100.0)]


def test_same_uid_different_content_still_shows_twice(tmp_path):
    db = StoreHolder(Path(tmp_path) / "state.db")
    sid = "control"
    create_session(db, sid, source="desktop")
    uid = "u" * 32
    append_message(db, sid, "user", "alpha", timestamp=100.0, message_uid=uid)
    append_message(db, sid, "user", "beta", timestamp=200.0, message_uid=uid)

    rows = get_messages(db, sid, include_compacted=True)
    assert [m["content"] for m in rows] == ["alpha", "beta"]
    assert display_message_count(db, sid) == 2
    convo = get_messages_as_conversation(db, sid, include_compacted=True)
    assert [m["content"] for m in convo] == ["alpha", "beta"]
