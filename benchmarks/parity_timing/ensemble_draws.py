"""Reproduce the specified MT19937-64 ensemble draws for independent fits."""

from collections.abc import Iterator


def _mt19937_64(seed: int) -> Iterator[int]:
    """Yield the standard 64-bit Mersenne Twister word stream."""
    mask = (1 << 64) - 1
    lower = (1 << 31) - 1
    upper = mask ^ lower
    state = [seed & mask]
    for i in range(1, 312):
        previous = state[-1]
        state.append((6364136223846793005 * (previous ^ (previous >> 62)) + i) & mask)
    while True:
        for i in range(312):
            pair = (state[i] & upper) | (state[(i + 1) % 312] & lower)
            twist = (pair >> 1) ^ (0xB5026F5AA96619E9 if pair & 1 else 0)
            state[i] = state[(i + 156) % 312] ^ twist
            word = state[i]
            word ^= (word >> 29) & 0x5555555555555555
            word ^= (word << 17) & 0x71D67FFFEDA60000
            word ^= (word << 37) & 0xFFF7EEE000000000
            yield word ^ (word >> 43)


def ensemble_draws(size: int, width: int, members: int, seed: int,
                   *, subspace: bool) -> Iterator[list[int]]:
    """Yield row bootstraps or feature subsets from a carried permutation."""
    stream = _mt19937_64(seed)

    def bounded(span: int) -> int:
        threshold = (1 << 64) % span
        for word in stream:
            if word >= threshold:
                return word % span
        raise RuntimeError("ensemble draw stream ended")

    population = list(range(size))
    for _ in range(members):
        if subspace:
            for i in range(size - 1, 0, -1):
                j = bounded(i + 1)
                population[i], population[j] = population[j], population[i]
            yield population[:width]
        else:
            yield [bounded(size) for _ in range(width)]
