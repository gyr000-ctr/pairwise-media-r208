import math
import os
import random
import sys
import tracemalloc

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tokenloss import TokenLoss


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


def _ref(batch):
    num = 0.0
    den = 0
    for p, y, m in batch:
        if m:
            den += 1
            num += (p - y) ** 2
    return [num / den if den else 0.0]


CASES = [
    ("shape", lambda: isinstance(TokenLoss().run([(0.5, 0.4, 1), (1.5, 1.4, 0), (2.0, 2.3, 1)]), list)),
    ("small_exact", lambda: all(abs(a - b) < 1e-12 for a, b in zip(TokenLoss().run([(0.5, 0.4, 1), (1.5, 1.4, 0), (2.0, 2.3, 1)]), _ref([(0.5, 0.4, 1), (1.5, 1.4, 0), (2.0, 2.3, 1)])))),
    ("med_exact", lambda: all(abs(a - b) < 1e-12 for a, b in zip(TokenLoss().run([(float(i), float(i) + 0.1, i % 2) for i in range(40)]), _ref([(float(i), float(i) + 0.1, i % 2) for i in range(40)])))),
    ("all_masked", lambda: all(abs(a - b) < 1e-12 for a, b in zip(TokenLoss().run([(1.0, 2.0, 0)]), [0.0]))),
    ("known_value", lambda: abs(TokenLoss().run([(0.5, 0.4, 1)])[0] - 0.01) < 1e-12),
    ("mask_respected", lambda: abs(TokenLoss().run([(1.0, 0.0, 1), (9.0, 0.0, 0)])[0] - 1.0) < 1e-12),
    ("single", lambda: all(abs(a - b) < 1e-12 for a, b in zip(TokenLoss().run([(2.0, 1.0, 1)]), _ref([(2.0, 1.0, 1)])))),
    ("batch_repeat", lambda: all(abs(a - b) < 1e-12 for a, b in zip(TokenLoss().run([(float(i), float(i) + 0.1, i % 2) for i in range(40)]), _ref([(float(i), float(i) + 0.1, i % 2) for i in range(40)])))),
    ("empty_raises", lambda: _raises(lambda: TokenLoss().run([]), ValueError)),
    ("bad_mask", lambda: _raises(lambda: TokenLoss().run([(1.0, 1.0, 2)]), ValueError)),
    ("cost_small", lambda: (TokenLoss().run([(0.5, 0.4, 1), (1.5, 1.4, 0), (2.0, 2.3, 1)]), TokenLoss().cost())[1] <= 6 * len([(0.5, 0.4, 1), (1.5, 1.4, 0), (2.0, 2.3, 1)])),
    ("cost_med", lambda: (TokenLoss().run([(float(i), float(i) + 0.1, i % 2) for i in range(40)]), TokenLoss().cost())[1] <= 6 * len([(float(i), float(i) + 0.1, i % 2) for i in range(40)])),
    ("mem_med", lambda: _peak(lambda: TokenLoss().run([(float(i), float(i) + 0.1, i % 2) for i in range(40)])) <= 512 * 1024),
    ("deterministic", lambda: TokenLoss().run([(0.5, 0.4, 1), (1.5, 1.4, 0), (2.0, 2.3, 1)]) == TokenLoss().run([(0.5, 0.4, 1), (1.5, 1.4, 0), (2.0, 2.3, 1)])),
    ("tradeoff", lambda: (lambda o: (o.run([(float(i), float(i) + 0.1, i % 2) for i in range(40)]), o.cost())[1] <= 6 * len([(float(i), float(i) + 0.1, i % 2) for i in range(40)]) and all(abs(a - b) < 1e-12 for a, b in zip(o.run([(float(i), float(i) + 0.1, i % 2) for i in range(40)]), _ref([(float(i), float(i) + 0.1, i % 2) for i in range(40)]))))(TokenLoss())),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
