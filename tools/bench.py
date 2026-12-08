"""Замер скорости рендера: песня 16 тактов в каждом стиле + все пресеты SFX. python tools/bench.py [--repeat N]"""
import argparse
import time

import lostwave as lw


def best(fn, repeat):
    t = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        t.append(time.perf_counter() - t0)
    return min(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--sfx", action="store_true")
    a = ap.parse_args()
    total = 0.0
    for st in lw.STYLES:
        s = best(lambda st=st: lw.compose(st, seed=1, bars=16).render(), a.repeat)
        total += s
        print(f"song {st:20s} {s:6.2f} s")
    print(f"song total             {total:6.2f} s")
    if a.sfx:
        tot = 0.0
        for n in sorted(lw.REGISTRY):
            s = best(lambda n=n: lw.make(n, seed=1), a.repeat)
            tot += s
            print(f"sfx  {n:20s} {s:6.3f} s")
        print(f"sfx total              {tot:6.2f} s")


if __name__ == "__main__":
    main()
