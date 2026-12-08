"""Ring all-reduce over a list of shards.

``RingReduce(rings)`` simulates a ring of ``rings`` processes.  ``run(parts)``
partitions the shards in ``parts`` over the ring, performs a ring reduction
(sum) followed by a ring broadcast of the result, and returns one copy of the
global sum per shard -- the all-reduced value visible at every output position.

The communication is simulated explicitly: every hop moves one scalar
element (the accumulator token), and :meth:`cost` reports the number of scalar
elements transmitted by the most recent ``run``.

Correctness / resource notes
----------------------------
* Shard -> rank assignment uses balanced contiguous segments computed with
  integer boundary formulas, so every shard is owned by exactly one rank for
  *any* positive ring size (no off-by-one drops when ``rings`` changes).
* Each rank reduces its segment with :func:`math.fsum`; the only remaining
  rounding is combining at most ``rings`` accurate local partials along the
  ring, which stays far inside the required relative tolerance.
* No per-shard copies or chunk lists are allocated: extra memory is O(1)
  apart from the returned result list.
* Traffic of the reduce + broadcast sweeps is exactly ``2 * (rings - 1)``
  scalar elements, independent of the shard count (each rank contributes one
  aggregated partial).
"""

import math


class RingReduce:
    def __init__(self, rings):
        if isinstance(rings, bool) or not isinstance(rings, int) or rings <= 0:
            raise ValueError("rings must be a positive integer")
        self.rings = rings
        # Scalar elements transmitted by the latest run() (0 before the first
        # run).  The two ring sweeps each traverse rings - 1 edges.
        self._transmitted = 0

    def run(self, parts):
        # Validate the container first: a bare string is iterable but is not a
        # shard list and must surface as ValueError.
        if isinstance(parts, (str, bytes)) or not isinstance(parts, (list, tuple)):
            raise ValueError("parts must be a list of numeric shards")
        n = len(parts)
        if n == 0:
            raise ValueError("parts must not be empty")
        for value in parts:
            # bool is a subclass of int and is accepted as 0/1.
            if not isinstance(value, (int, float)):
                raise ValueError("every shard must be a real number")

        r = self.rings
        q, rem = divmod(n, r)

        def segment_bounds(rank):
            """Half-open ``[start, end)`` of ``rank``'s balanced segment.

            Ranks ``0..rem-1`` own ``q + 1`` shards, the remaining ranks own
            ``q``.  The formulas are exact for every ``r >= 1``, including
            ``r > n`` where trailing ranks own empty segments.
            """
            start = rank * q + min(rank, rem)
            end = (rank + 1) * q + min(rank + 1, rem)
            return start, end

        def local_sum(rank):
            start, end = segment_bounds(rank)
            # fsum over a generator avoids slicing/copying the segment.
            return math.fsum(parts[i] for i in range(start, end))

        transmitted = 0

        # Simulated per-rank view of the result token.
        views = [None] * r

        # ---- Reduce sweep: accumulator token walks 0 -> 1 -> ... -> r-1 ----
        # Rank 0's local partial seeds the token.  On every hop the receiver
        # adds its own accurate local partial; after r-1 hops rank r-1 holds
        # the global sum.
        token = local_sum(0)
        views[0] = token
        for rank in range(1, r):
            transmitted += 1  # one scalar element sent over edge rank-1 -> rank
            token += local_sum(rank)
            views[rank] = token
        total = token
        views[r - 1] = total

        # ---- Broadcast sweep: total walks r-1 -> 0 -> 1 -> ... -> r-2 -------
        # The reduction holder already has the total; forwarding it around the
        # ring delivers it to every other rank in r-1 more scalar hops.
        for hop in range(r - 1):
            transmitted += 1
            receiver = (r - 1 + hop + 1) % r
            views[receiver] = total

        self._transmitted = transmitted

        # Every shard position observes the all-reduced global sum.
        return [total] * n

    def cost(self):
        """Number of scalar elements transmitted by the latest :meth:`run`.

        Returns 0 before the first run on this instance.  For the reduce +
        broadcast ring protocol the per-run count is ``2 * (rings - 1)``.
        """
        return self._transmitted
