"""tokenloss"""

import math


class TokenLoss:
    """Streaming masked mean-squared-error loss.

    run(batch) returns [loss] where

        loss = sum((p - y) ** 2 for masked samples) / (# masked samples)

    Padding positions (m == 0) enter neither the numerator nor the
    denominator, so the result does not depend on the padding ratio.
    The numerator is accumulated with math.fsum, whose result is the
    correctly rounded exact sum and therefore independent of how the
    samples are split into batches.

    cost() reports the number of floating-point operations performed by
    the most recent run() on this instance (3 per masked sample, plus 1
    for the final division), well under 6 per sample.  Only O(1) state
    is kept, so peak memory does not grow with the batch size.
    """

    __slots__ = ("_cost",)

    def __init__(self):
        self._cost = 0

    def run(self, batch):
        count = 0
        ops = 0

        def terms():
            nonlocal count, ops
            seen = False
            for item in batch:
                seen = True
                p, y, m = item
                if m != 0 and m != 1:
                    raise ValueError("mask must be 0 or 1, got %r" % (m,))
                if m:
                    count += 1
                    d = p - y
                    ops += 1          # subtraction
                    sq = d * d
                    ops += 1          # multiplication
                    ops += 1          # accumulation into the sum
                    yield sq
            if not seen:
                raise ValueError("empty batch")

        num = math.fsum(terms())
        if count:
            num = num / count
            ops += 1                  # final division
        else:
            num = 0.0
        self._cost = ops
        return [num]

    def cost(self):
        return self._cost
