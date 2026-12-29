"""What a borrowed lane promises, and what is refused by name."""

import gc
import threading

import numpy as np
import pyarrow as pa
import pytest
from lance_graph_live import Table, col

COLUMNS = [("id", "integer"), ("ip", "text"), ("ok", "boolean"), ("n", "integer")]
ROWS = [[1, "a", True, -5], [2, None, False, 0], [3, "", None, None], [4, "a", True, 7]]


@pytest.fixture
def t():
    t = Table("t", 0x2B0A0141, COLUMNS, key="id")
    assert t.append(ROWS) == 4
    return t


def bits(plane, rows):
    return np.unpackbits(np.asarray(plane), count=rows, bitorder="little").astype(bool)


def at(x):
    return np.asarray(x).__array_interface__["data"][0]


def test_a_lane_is_the_tables_own_memory_and_read_only(t):
    a, b = np.asarray(t.lane("id")), np.asarray(t.lane("id").values)
    assert a.tolist() == [1, 2, 3, 4] and at(a) == at(b)
    assert not a.flags.writeable and t.lane("id").values.borrowed
    with pytest.raises(ValueError):
        a.flags.writeable = True
    with pytest.raises(BufferError):
        # What a writer into the lane would have to ask for.
        t.count_by("ip", t.bind(), np.zeros(1, np.int64).data.toreadonly())


def test_the_table_does_not_change_while_a_lane_is_out(t):
    a = np.asarray(t.lane("id"))
    tail = a[2:]  # a view of a view keeps the loan
    del a
    for change in (lambda: t.append([[5, "c", True, 1]]), lambda: t.delete(1)):
        with pytest.raises(BufferError, match="still in use"):
            change()
    assert len(t) == 4 and tail.tolist() == [3, 4]
    del tail
    assert t.append([[5, "c", True, 1]]) == 1
    t.delete(1)
    assert len(t) == 4


def test_an_arrow_reader_holds_the_loan_too_and_may_end_it_on_another_thread(t):
    held = [pa.table(t.arrow())]
    gc.collect()
    with pytest.raises(BufferError):
        t.delete(1)
    ends = threading.Thread(target=held.clear)
    ends.start()
    ends.join()
    t.delete(1)


def test_a_missing_value_or_a_deleted_row_is_never_handed_over_bare(t):
    with pytest.raises(BufferError, match="1 rows have no value and 0 are deleted"):
        np.asarray(t.lane("n"))
    with pytest.raises(BufferError, match="TextCode"):
        np.asarray(t.lane("ip"))
    n = t.lane("n")
    kept = np.asarray(n.values)[bits(n.present, 4)]
    assert kept.tolist() == [-5, 0, 7]  # a real 0 stays apart from no value
    del n, kept
    t.delete(4)
    with pytest.raises(BufferError, match="0 rows have no value and 1 are deleted"):
        np.asarray(t.lane("id"))
    assert bits(t.lane("id").live, 4).tolist() == [True, True, True, False]
    with pytest.raises(BufferError, match="1 rows are deleted"):
        t.arrow()
    with pytest.raises(BufferError, match="already has a column"):
        t.arrow(live="n")


def test_arrow_reads_the_same_memory(t):
    t.delete(4)
    b = pa.table(t.arrow(live="live")).combine_chunks().to_batches()[0]
    assert b.column("ip").to_pylist() == ["a", None, "", "a"]
    assert b.column("ok").to_pylist() == [True, False, None, True]
    assert b.column("live").to_pylist() == [True, True, True, False]
    n, lane = b.column("n"), t.lane("n")
    assert n.buffers()[0].address == at(lane.present)
    assert n.buffers()[1].address == at(lane.values)
    assert b.column("ip").indices.buffers()[1].address == at(t.lane("ip").values)
    assert b.column("live").buffers()[1].address == at(lane.live)


def test_a_query_is_tied_to_its_version(t):
    q = t.bind(col("n") >= 0)
    assert t.count(q) == 2 and np.asarray(t.positions(q)).tolist() == [1, 3]
    t.append([[9, None, None, None]])
    for ask in (t.count, t.positions):
        with pytest.raises(ValueError, match="Stale"):
            ask(q)


def test_counts_go_into_the_callers_memory(t):
    out = np.full(t.group_slots("ip"), -1, np.int64)
    t.count_by("ip", t.bind(), out)
    assert {t.text("ip", c): int(n) for c, n in enumerate(out)} == {None: 1, "a": 2, "": 1}
    with pytest.raises(ValueError, match="GroupSlots"):
        t.count_by("ip", t.bind(), np.zeros(9, np.int64))
    with pytest.raises(BufferError):
        t.count_by("ip", t.bind(), np.zeros(6, np.int64)[::2])


def test_what_has_no_meaning_is_refused(t):
    c = col("n")
    for wrong in (
        lambda: c == None,
        lambda: c == 1.5,
        lambda: c.isin([1, None]),
        lambda: (c > 1) and (c < 5),
    ):
        with pytest.raises(TypeError):
            wrong()
    with pytest.raises(ValueError):
        c.isin([])
    for wrong, why in (
        (col("ip") < "b", "Unordered"),
        (col("n") == "x", "KindMismatch"),
        (col("nope") == 1, "UnknownField"),
    ):
        with pytest.raises(ValueError, match=why):
            t.bind(wrong)
    with pytest.raises(KeyError):
        t.lane("nope")
    with pytest.raises(ValueError, match="NotAdmitted"):
        Table("x", 1 << 16, [("id", "numeric")], key="id")
    with pytest.raises(ValueError, match="DuplicateKey"):
        t.append([[7, None, None, None], [1, None, None, None]])
    assert len(t) == 4


def test_a_day_lane_reaches_no_arrow_reader():
    t = Table("t", 0x2B0A0142, [("id", "integer"), ("d", "date")], key="id")
    t.append([[1, "2026-12-29"]])
    with pytest.raises(BufferError, match="EpochDays"):
        t.arrow()
    assert np.asarray(t.lane("d").values).tolist() == [20816]


def test_torch_takes_a_copy():
    """PyTorch has no read-only tensor: one that shares the lane could write
    into it. Sharing is possible, so the copy is the caller's to ask for."""
    torch = pytest.importorskip("torch")
    t = Table("t", 0x2B0A0141, [("id", "integer")], key="id")
    t.append([[1], [2]])
    lane = np.asarray(t.lane("id"))
    x = torch.asarray(lane, copy=True)
    assert x.data_ptr() != at(lane)
    x[0] = 9
    assert lane.tolist() == [1, 2]
    with pytest.warns(UserWarning, match="not writable"):
        shared = torch.from_numpy(lane)
    assert shared.data_ptr() == at(lane)
