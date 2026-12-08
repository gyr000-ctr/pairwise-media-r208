import math
import os
import random
import sys
import tracemalloc

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from packseq import PackSeq


def _raises(fn, kind=Exception):
    try:
        fn()
    except kind:
        return True
    except Exception:
        return False
    return False


def _peak(fn):
    tracemalloc.start()
    fn()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak


def _ref(seqs):
    out = []
    for s in seqs:
        out.extend(s)
    return out


CASES = [
    ("shape", lambda: isinstance(PackSeq().run([[1.0, 2.0], [3.0], [4.0, 5.0, 6.0]]), list)),
    ("small_exact", lambda: all(abs(a - b) < 1e-12 for a, b in zip(PackSeq().run([[1.0, 2.0], [3.0], [4.0, 5.0, 6.0]]), _ref([[1.0, 2.0], [3.0], [4.0, 5.0, 6.0]])))),
    ("med_exact", lambda: all(abs(a - b) < 1e-12 for a, b in zip(PackSeq().run([[float(i)] * (i % 4 + 1) for i in range(30)]), _ref([[float(i)] * (i % 4 + 1) for i in range(30)])))),
    ("no_padding", lambda: len(PackSeq().run([[float(i)] * (i % 4 + 1) for i in range(30)])) == sum(len(s) for s in [[float(i)] * (i % 4 + 1) for i in range(30)])),
    ("order", lambda: all(abs(a - b) < 1e-12 for a, b in zip(PackSeq().run([[1.0, 2.0], [3.0], [4.0, 5.0, 6.0]])[:5], [1.0, 2.0, 3.0, 4.0, 5.0]))),
    ("single_seq", lambda: PackSeq().run([[1.0, 2.0]]) == [1.0, 2.0]),
    ("empty_raises", lambda: _raises(lambda: PackSeq().run([]), ValueError)),
    ("type_raises", lambda: _raises(lambda: PackSeq().run('bad'), ValueError)),
    ("bad_item", lambda: _raises(lambda: PackSeq().run([1.0]), ValueError)),
    ("cost_small", lambda: (PackSeq().run([[1.0, 2.0], [3.0], [4.0, 5.0, 6.0]]), PackSeq().cost())[1] <= 3 * sum(len(s) for s in [[1.0, 2.0], [3.0], [4.0, 5.0, 6.0]])),
    ("cost_med", lambda: (PackSeq().run([[float(i)] * (i % 4 + 1) for i in range(30)]), PackSeq().cost())[1] <= 3 * sum(len(s) for s in [[float(i)] * (i % 4 + 1) for i in range(30)])),
    ("mem_med", lambda: _peak(lambda: PackSeq().run([[float(i)] * (i % 4 + 1) for i in range(30)])) <= 512 * 1024),
    ("deterministic", lambda: PackSeq().run([[1.0, 2.0], [3.0], [4.0, 5.0, 6.0]]) == PackSeq().run([[1.0, 2.0], [3.0], [4.0, 5.0, 6.0]])),
    ("big", lambda: all(abs(a - b) < 1e-9 for a, b in zip(PackSeq().run([[float(i)] for i in range(200)]), _ref([[float(i)] for i in range(200)])))),
    ("tradeoff", lambda: (lambda o: (o.run([[float(i)] * (i % 4 + 1) for i in range(30)]), o.cost())[1] <= 3 * sum(len(s) for s in [[float(i)] * (i % 4 + 1) for i in range(30)]) and all(abs(a - b) < 1e-12 for a, b in zip(o.run([[float(i)] * (i % 4 + 1) for i in range(30)]), _ref([[float(i)] * (i % 4 + 1) for i in range(30)]))))(PackSeq())),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
