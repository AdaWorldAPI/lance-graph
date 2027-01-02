class Ledger:
    def add(self, n):
        return total(n)


def total(n):
    if n > 0:
        return total(n - 1)
    return n
