"""A small source with the shapes a one-edge-per-pair graph cannot hold."""
from store import Ledger, total


class Base:
    def close(self):
        return 0


class Shop(Base):
    def __init__(self):
        self.ledger = Ledger()

    def close(self):
        def settle(x):
            return total(x)
        a = settle(1)
        b = settle(2)
        return a + b


def run():
    shop = Shop()
    return shop.close()


def unused():
    return None
