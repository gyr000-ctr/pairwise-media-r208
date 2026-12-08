"""tokenloss"""

import math


class TokenLoss:
    def __init__(self):
        raise NotImplementedError

    def run(self, batch):
        raise NotImplementedError

    def cost(self):
        raise NotImplementedError
