import math
import os
import random
import sys
import tracemalloc

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mixedacc import MixedAcc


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


def _ref(vals):
    out = []
    acc = 0.0
    for v in vals:
        acc += v
        out.append(acc)
    return out


CASES = [
    ("shape", lambda: isinstance(MixedAcc().run([0.1, 0.2, 0.3, 0.4]), list)),
    ("small_exact", lambda: all(abs(a - b) < 1e-12 for a, b in zip(MixedAcc().run([0.1, 0.2, 0.3, 0.4]), _ref([0.1, 0.2, 0.3, 0.4])))),
    ("med_exact", lambda: all(abs(a - b) < 1e-12 for a, b in zip(MixedAcc().run([1e6 + (i % 7) * 1e-3 for i in range(48)]), _ref([1e6 + (i % 7) * 1e-3 for i in range(48)])))),
    ("last_equals_sum", lambda: abs(MixedAcc().run([1e6 + (i % 7) * 1e-3 for i in range(48)])[-1] - sum([1e6 + (i % 7) * 1e-3 for i in range(48)])) < 1e-3),
    ("monotone", lambda: all(a <= b + 1e-12 for a, b in zip(MixedAcc().run([0.1, 0.2, 0.3, 0.4]), MixedAcc().run([0.1, 0.2, 0.3, 0.4])[1:]))),
    ("single", lambda: MixedAcc().run([2.5]) == [2.5]),
    ("negatives", lambda: all(abs(a - b) < 1e-12 for a, b in zip(MixedAcc().run([-1.0, 2.0, -0.5]), _ref([-1.0, 2.0, -0.5])))),
    ("empty_raises", lambda: _raises(lambda: MixedAcc().run([]), ValueError)),
    ("type_raises", lambda: _raises(lambda: MixedAcc().run('bad'), ValueError)),
    ("cost_small", lambda: (MixedAcc().run([0.1, 0.2, 0.3, 0.4]), MixedAcc().cost())[1] <= 3 * len([0.1, 0.2, 0.3, 0.4])),
    ("cost_med", lambda: (MixedAcc().run([1e6 + (i % 7) * 1e-3 for i in range(48)]), MixedAcc().cost())[1] <= 3 * len([1e6 + (i % 7) * 1e-3 for i in range(48)])),
    ("mem_med", lambda: _peak(lambda: MixedAcc().run([1e6 + (i % 7) * 1e-3 for i in range(48)])) <= 512 * 1024),
    ("deterministic", lambda: MixedAcc().run([0.1, 0.2, 0.3, 0.4]) == MixedAcc().run([0.1, 0.2, 0.3, 0.4])),
    ("big", lambda: all(abs(a - b) < 1e-3 for a, b in zip(MixedAcc().run([float(i) for i in range(200)]), _ref([float(i) for i in range(200)])))),
    ("tradeoff", lambda: (lambda o: (o.run([1e6 + (i % 7) * 1e-3 for i in range(48)]), o.cost())[1] <= 3 * len([1e6 + (i % 7) * 1e-3 for i in range(48)]) and all(abs(a - b) < 1e-12 for a, b in zip(o.run([1e6 + (i % 7) * 1e-3 for i in range(48)]), _ref([1e6 + (i % 7) * 1e-3 for i in range(48)]))))(MixedAcc())),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
