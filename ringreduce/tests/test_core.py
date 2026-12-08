import math
import os
import random
import sys
import tracemalloc

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ringreduce import RingReduce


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


def _ref(parts):
    total = 0.0
    for p in parts:
        total += p
    return [total] * len(parts)


CASES = [
    ("shape_len", lambda: len(RingReduce(4).run([1.0, 2.0, 3.0, 4.0])) == len([1.0, 2.0, 3.0, 4.0])),
    ("small_exact", lambda: all(abs(a - b) < 1e-12 for a, b in zip(RingReduce(4).run([1.0, 2.0, 3.0, 4.0]), _ref([1.0, 2.0, 3.0, 4.0])))),
    ("med_exact", lambda: all(abs(a - b) < 1e-12 for a, b in zip(RingReduce(4).run([float(i % 17) * 0.5 for i in range(64)]), _ref([float(i % 17) * 0.5 for i in range(64)])))),
    ("all_equal", lambda: len(set(round(v, 9) for v in RingReduce(4).run([float(i % 17) * 0.5 for i in range(64)]))) == 1),
    ("single", lambda: RingReduce(4).run([7.5]) == [7.5]),
    ("zeros", lambda: RingReduce(4).run([0.0, 0.0]) == [0.0, 0.0]),
    ("negatives", lambda: all(abs(a - b) < 1e-12 for a, b in zip(RingReduce(4).run([-1.0, 2.0, -3.0]), _ref([-1.0, 2.0, -3.0])))),
    ("empty_raises", lambda: _raises(lambda: RingReduce(4).run([]), ValueError)),
    ("type_raises", lambda: _raises(lambda: RingReduce(4).run('bad'), ValueError)),
    ("cost_small", lambda: (RingReduce(4).run([1.0, 2.0, 3.0, 4.0]), RingReduce(4).cost())[1] <= 3 * len([1.0, 2.0, 3.0, 4.0])),
    ("cost_med", lambda: (RingReduce(4).run([float(i % 17) * 0.5 for i in range(64)]), RingReduce(4).cost())[1] <= 3 * len([float(i % 17) * 0.5 for i in range(64)])),
    ("mem_med", lambda: _peak(lambda: RingReduce(4).run([float(i % 17) * 0.5 for i in range(64)])) <= 512 * 1024),
    ("deterministic", lambda: RingReduce(4).run([1.0, 2.0, 3.0, 4.0]) == RingReduce(4).run([1.0, 2.0, 3.0, 4.0])),
    ("large", lambda: all(abs(a - b) < 1e-9 for a, b in zip(RingReduce(4).run([float(i) for i in range(200)]), _ref([float(i) for i in range(200)])))),
    ("tradeoff", lambda: (lambda o: (o.run([float(i % 17) * 0.5 for i in range(64)]), o.cost())[1] <= 3 * len([float(i % 17) * 0.5 for i in range(64)]) and all(abs(a - b) < 1e-12 for a, b in zip(o.run([float(i % 17) * 0.5 for i in range(64)]), _ref([float(i % 17) * 0.5 for i in range(64)]))))(RingReduce(4))),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
