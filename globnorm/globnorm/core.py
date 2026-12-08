"""globnorm"""

import math


class GradClip:
    def __init__(self, clip):
        raise NotImplementedError

    def run(self, xs):
        raise NotImplementedError

    def cost(self):
        raise NotImplementedError
