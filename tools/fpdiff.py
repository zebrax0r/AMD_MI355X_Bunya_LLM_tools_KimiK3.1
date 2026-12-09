#!/usr/bin/env python3
"""Compare two tensor-fingerprint directories written by FINGERPRINT_DIR.

    tools/fpdiff.py <dir A> <dir B>

Each run writes fp-<ModelClass>-rank<N>.json per rank: tensor name ->
[shape, dtype, stride, byte sum, position-weighted byte sum]. A presharded load
is only trusted when every tensor of the normal load is present with the same
shape, dtype and contents. Stride-only differences are listed separately (same
bytes, different layout). Exit status 0 means identical contents.
"""
import json
import sys
from pathlib import Path


def main(a_dir, b_dir):
    a_files = {p.name: p for p in Path(a_dir).glob("fp-*.json")}
    b_files = {p.name: p for p in Path(b_dir).glob("fp-*.json")}
    if not a_files or not b_files:
        print(f"no fingerprints in {a_dir if not a_files else b_dir}")
        return 2
    bad = 0
    for name in sorted(set(a_files) | set(b_files)):
        if name not in a_files or name not in b_files:
            print(f"{name}: only in {'A' if name in a_files else 'B'}")
            bad += 1
            continue
        a, b = json.loads(a_files[name].read_text()), json.loads(b_files[name].read_text())
        only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
        differ, layout = [], []
        for k in sorted(set(a) & set(b)):
            (sa, da, ta, xa, ya), (sb, db, tb, xb, yb) = a[k], b[k]
            if sa != sb or da != db or (xa, ya) != (xb, yb):
                differ.append(k)
            elif ta != tb:
                layout.append(k)
        status = "IDENTICAL" if not (only_a or only_b or differ) else "DIFFERENT"
        print(f"{name}: {status} — {len(set(a) & set(b))} common, {len(differ)} differ, "
              f"{len(layout)} layout-only, {len(only_a)} only in A, {len(only_b)} only in B")
        for label, keys in (("differ", differ), ("only in A", only_a), ("only in B", only_b),
                            ("layout-only", layout)):
            for k in keys[:15]:
                print(f"    {label}: {k}  A={a.get(k, '-')[:3] if k in a else '-'}  B={b.get(k, '-')[:3] if k in b else '-'}")
            if len(keys) > 15:
                print(f"    ... {len(keys) - 15} more {label}")
        bad += status != "IDENTICAL"
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2]))
