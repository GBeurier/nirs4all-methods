# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Independent oracle for the specified fANOVA forest draws.

Pure-Python MT19937-64 (Matsumoto and Nishimura's reference tempering, as fixed
by C++ [rand.predef]) and the draw algorithms of
cpp/src/core/component_analysis/fanova_random.hpp. It shares no code with the
C++ implementation. cpp/tests/test_fanova.cpp embeds the values printed here.

    python benchmarks/cross_binding/qualification_drivers/fanova_draw_oracle.py
"""
from __future__ import annotations

import struct

MASK = (1 << 64) - 1


class MT19937_64:
    n, m = 312, 156

    def __init__(self, seed: int) -> None:
        self.mt = [seed & MASK]
        for i in range(1, self.n):
            prev = self.mt[-1]
            self.mt.append((6364136223846793005 * (prev ^ (prev >> 62)) + i) & MASK)
        self.index = self.n

    def _twist(self) -> None:
        upper, lower = 0xFFFFFFFF80000000, 0x7FFFFFFF
        for i in range(self.n):
            x = (self.mt[i] & upper) | (self.mt[(i + 1) % self.n] & lower)
            xa = x >> 1
            if x & 1:
                xa ^= 0xB5026F5AA96619E9
            self.mt[i] = self.mt[(i + self.m) % self.n] ^ xa
        self.index = 0

    def __call__(self) -> int:
        if self.index >= self.n:
            self._twist()
        y = self.mt[self.index]
        self.index += 1
        y ^= (y >> 29) & 0x5555555555555555
        y ^= (y << 17) & 0x71D67FFFEDA60000
        y ^= (y << 37) & 0xFFF7EEE000000000
        y ^= y >> 43
        return y & MASK


class Specified:
    def __init__(self, seed: int) -> None:
        self.engine = MT19937_64(seed)

    def uniform_index(self, n: int) -> int:
        threshold = (1 << 64) % n
        while True:
            x = self.engine()
            if x >= threshold:
                return x % n

    def shuffle(self, values: list) -> None:
        for i in range(len(values), 1, -1):
            j = self.uniform_index(i)
            values[i - 1], values[j] = values[j], values[i - 1]

    def uniform_unit(self) -> float:
        return (self.engine() >> 11) * 2.0 ** -53  # exact in binary64

    def fair_coin(self) -> bool:
        return self.uniform_unit() < 0.5


def bits(value: float) -> str:
    return format(struct.unpack("<Q", struct.pack("<d", value))[0], "016x")


def main() -> None:
    check = MT19937_64(5489)
    for _ in range(9999):
        check()
    assert check() == 9981545732273789042, "C++ [rand.predef] mt19937_64 check value"
    seed = 9007199254740993  # 2^53 + 1, the witness seed
    engine = MT19937_64(seed)
    print("ENGINE", " ".join(format(engine(), "016x") for _ in range(4)))
    rng = Specified(seed)
    print("BOOTSTRAP", " ".join(str(rng.uniform_index(32)) for _ in range(32)))
    features = list(range(8))
    rng.shuffle(features)
    print("SHUFFLE", " ".join(map(str, features)))
    pairs = []
    for _ in range(4):
        u = rng.uniform_unit()
        pairs.append(f"{bits(u)}:{int(rng.fair_coin())}")
    print("UNIFORM_REAL_BERNOULLI", " ".join(pairs))
    # 2^64 mod (2^63 + 1) = 2^63 - 1: about half of the words are rejected.
    wide = Specified(seed)
    print("REJECTION", " ".join(str(wide.uniform_index((1 << 63) + 1)) for _ in range(4)))


if __name__ == "__main__":
    main()
