import math
import os
import random
import sys
import tracemalloc

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from globnorm import GradClip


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


def _ref(xs, clip=1.0):
    total = 0.0
    for x in xs:
        total += x * x
    norm = math.sqrt(total)
    s = 1.0 if norm <= clip else clip / norm
    return [x * s for x in xs]


CASES = [
    ("shape", lambda: isinstance(GradClip(1.0).run([1.0, 2.0, 3.0, 4.0]), list)),
    ("small_exact", lambda: all(abs(a - b) < 1e-12 for a, b in zip(GradClip(1.0).run([1.0, 2.0, 3.0, 4.0]), _ref([1.0, 2.0, 3.0, 4.0])))),
    ("med_exact", lambda: all(abs(a - b) < 1e-12 for a, b in zip(GradClip(1.0).run([float((i * 7) % 23) - 11.0 for i in range(64)]), _ref([float((i * 7) % 23) - 11.0 for i in range(64)])))),
    ("clip_two", lambda: all(abs(a - b) < 1e-12 for a, b in zip(GradClip(2.0).run([float((i * 7) % 23) - 11.0 for i in range(64)]), _ref([float((i * 7) % 23) - 11.0 for i in range(64)], 2.0)))),
    ("no_clip", lambda: all(abs(a - b) < 1e-12 for a, b in zip(GradClip(100.0).run([1.0, 2.0, 3.0, 4.0]), [1.0, 2.0, 3.0, 4.0]))),
    ("single", lambda: all(abs(a - b) < 1e-12 for a, b in zip(GradClip(1.0).run([5.0]), _ref([5.0])))),
    ("prefix", lambda: all(abs(a - b) < 1e-12 for a, b in zip(GradClip(1.0).run([float((i * 7) % 23) - 11.0 for i in range(64)])[:8], _ref([float((i * 7) % 23) - 11.0 for i in range(64)])[:8]))),
    ("empty_raises", lambda: _raises(lambda: GradClip(1.0).run([]), ValueError)),
    ("type_raises", lambda: _raises(lambda: GradClip(1.0).run('bad'), ValueError)),
    ("cost_small", lambda: (GradClip(1.0).run([1.0, 2.0, 3.0, 4.0]), GradClip(1.0).cost())[1] <= 4 * len([1.0, 2.0, 3.0, 4.0])),
    ("cost_med", lambda: (GradClip(1.0).run([float((i * 7) % 23) - 11.0 for i in range(64)]), GradClip(1.0).cost())[1] <= 4 * len([float((i * 7) % 23) - 11.0 for i in range(64)])),
    ("mem_med", lambda: _peak(lambda: GradClip(1.0).run([float((i * 7) % 23) - 11.0 for i in range(64)])) <= 512 * 1024),
    ("deterministic", lambda: GradClip(1.0).run([1.0, 2.0, 3.0, 4.0]) == GradClip(1.0).run([1.0, 2.0, 3.0, 4.0])),
    ("fuzz", lambda: all(all(abs(a - b) < 1e-12 for a, b in zip(GradClip(1.0).run(v), _ref(v))) for v in [random.Random(s).sample(range(1, 40), 12) for s in range(5)])),
    ("tradeoff", lambda: (lambda o: (o.run([float((i * 7) % 23) - 11.0 for i in range(64)]), o.cost())[1] <= 4 * len([float((i * 7) % 23) - 11.0 for i in range(64)]) and all(abs(a - b) < 1e-12 for a, b in zip(o.run([float((i * 7) % 23) - 11.0 for i in range(64)]), _ref([float((i * 7) % 23) - 11.0 for i in range(64)]))))(GradClip(1.0))),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
