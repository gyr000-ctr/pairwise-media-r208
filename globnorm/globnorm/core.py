"""globnorm

Batch-invariant global-norm gradient clipping.

The naive failure modes this module avoids:

* Computing a norm per small batch and recombining them introduces extra
  ``sqrt``/square round trips and order-dependent float accumulation, so the
  same gradient clipped as one batch or as two batches gives different
  results (and small batches systematically undercount the norm).
* Sequential ``total += x * x`` is order dependent: regrouping the additions
  changes which low-order bits are dropped.

Design: a single two-pass, streaming algorithm.

1. Pass one sums every squared element with ``math.fsum``, whose result is the
   correctly rounded exact sum and therefore independent of iteration order or
   of how the stream is partitioned into batches -- any split of the input
   feeds the same multiset of squared terms into the same summation, so the
   global norm is bit-for-bit identical.  No per-batch ``sqrt`` is ever taken.
2. A single global norm yields one scale factor, applied in pass two.

Each input element is read exactly twice (once per pass), i.e. ``2 * n`` reads
for ``n`` elements, and nothing beyond the returned list and ``fsum``'s small
partial-sum table is allocated.
"""

import math


class GradClip:
    def __init__(self, clip):
        self.clip = float(clip)
        # Number of element reads charged to the most recent run().
        # A fresh instance has read nothing, so cost() reports 0.
        self._reads = 0

    def run(self, xs):
        # Explicit validation: a string (or any non-sequence) must raise
        # ValueError rather than failing later with a TypeError.
        if not isinstance(xs, (list, tuple)):
            raise ValueError("xs must be a list (or tuple) of numbers")
        n = len(xs)
        if n == 0:
            raise ValueError("xs must not be empty")

        # Pass 1: global sum of squares.
        #
        # math.fsum is order independent (correct rounding of the exact sum),
        # so chunking this generator into arbitrarily many batches would not
        # change the result.  Each element is read once here; its square is
        # the same rounded term no matter which batch it belongs to.
        total = math.fsum(xs[i] * xs[i] for i in range(n))
        norm = math.sqrt(total)
        scale = 1.0 if norm <= self.clip else self.clip / norm

        # Pass 2: apply the single global scale.  Second read of each element.
        out = [xs[i] * scale for i in range(n)]

        # Two streaming passes, one read per element per pass -> 2n reads.
        self._reads = 2 * n
        return out

    def cost(self):
        """Element reads charged to the last run() (0 before any run)."""
        return self._reads
