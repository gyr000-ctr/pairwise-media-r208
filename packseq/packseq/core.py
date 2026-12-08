"""packseq"""


class PackSeq:
    def __init__(self):
        self._moves = 0

    def run(self, seqs):
        if not isinstance(seqs, list) or len(seqs) == 0:
            raise ValueError("seqs must be a non-empty list of sequences")

        out = []
        moves = 0
        for s in seqs:
            if not isinstance(s, list):
                raise ValueError("each item in seqs must be a list")
            # One pointer copy per element: each element is moved exactly once,
            # so total moves equal the total element count (<= 3x required).
            out.extend(s)
            moves += len(s)

        self._moves = moves
        return out

    def cost(self):
        return self._moves
