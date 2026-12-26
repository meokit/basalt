"""Build a Flash 1214 Halo preload list from a complete Basalt expert profile."""
import argparse
import struct
from pathlib import Path


def preload(data, local, skip, slots):
    layers, experts = 40, 384
    size = layers * experts
    if len(data) != 20 + 4 * size or struct.unpack_from("<5I", data) != (1, layers, experts, size, size):
        raise ValueError("expected a complete v1 40x384 profile")
    if slots > 10800 or slots % layers or not 0 <= skip <= local <= experts:
        raise ValueError("invalid per-layer coverage or slot count")
    extra = slots // layers - (experts - local)
    if not 0 <= extra <= local - skip:
        raise ValueError("cannot cover the file tier and requested overlap")
    ranks = [[] for _ in range(layers)]
    for layer, expert in struct.iter_unpack("<HH", data[20:]):
        if layer >= layers or expert >= experts or expert in ranks[layer]:
            raise ValueError("invalid or duplicate profile entry")
        ranks[layer].append(expert)
    for layer, row in enumerate(ranks):
        for expert in sorted(row[local:] + row[skip:skip + extra]):
            yield layer, expert


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--local", type=int, required=True, help="distinct local homes per layer, including peer GPU")
    parser.add_argument("--skip", type=int, required=True, help="skip this many top ranks when duplicating")
    parser.add_argument("--slots", type=int, default=10800)
    args = parser.parse_args()
    for pair in preload(args.profile.read_bytes(), args.local, args.skip, args.slots):
        print(*pair)
