"""Stage only the expert section and its layout over an exclusive tbstream."""

import hashlib
import os
import struct
import sys
from pathlib import Path


def read(f, b):
    while b:
        n = f.readinto(b)
        if not n:
            raise EOFError
        b = b[n:]


def write(f, b):
    while b:
        n = f.write(b)
        if not n:
            raise EOFError
        b = b[n:]


def section(header, name):
    for i in range(64, len(header) - 127, 128):
        if header[i : i + 64].rstrip(b"\0") == name:
            return struct.unpack_from("<QQ32s", header, i + 64)
    raise ValueError(name)


def send(dev, path):
    with open(path, "rb") as f:
        h = f.read(65536)
        if h[:12] != b"BASALTMF\x02\0\0\0":
            raise ValueError("expected Basalt v2")
        for name in (b"experts.layout", b"experts"):
            off, size, digest = section(h, name)
            f.seek(off)
            write(dev, struct.pack("<8sQ32s", b"HALOEXP1", size, digest))
            for pos in range(0, size, chunk):
                b = memoryview(bytearray(min(size - pos, chunk)))
                read(f, b)
                write(dev, b)
                ack = memoryview(bytearray(8))
                read(dev, ack)
                if struct.unpack("<Q", ack)[0] != pos:
                    raise IOError("bad acknowledgement")
            print(name, size, digest.hex(), flush=True)


def receive(dev):
    for name, limit in [("experts.layout", 65536), ("experts", 170 << 30)]:
        h = memoryview(bytearray(48))
        read(dev, h)
        tag, size, digest = struct.unpack("<8sQ32s", h)
        if tag != b"HALOEXP1" or not 0 < size <= limit:
            raise ValueError("bad header")
        sha = hashlib.sha256()
        tmp = Path(name + ".part")
        with tmp.open("xb") as f:
            for pos in range(0, size, chunk):
                b = memoryview(bytearray(min(size - pos, chunk)))
                read(dev, b)
                write(f, b)
                sha.update(b)
                write(dev, struct.pack("<Q", pos))
                if pos % (8 << 30) == 0:
                    print(name, pos, size, flush=True)
            f.flush()
            os.fsync(f.fileno())
        if sha.digest() != digest:
            raise IOError("section checksum mismatch")
        os.link(tmp, name)
        tmp.unlink()
        if name == "experts":
            with open("experts.id", "xb") as identity:
                identity.write(digest)
        print("verified", name, digest.hex(), flush=True)


chunk = 2 << 20
if __name__ == "__main__":
    with open("/dev/tbstream0", "r+b", buffering=0) as dev:
        if sys.argv[1:] == ["receive"]:
            receive(dev)
        elif len(sys.argv) == 3 and sys.argv[1] == "send":
            send(dev, sys.argv[2])
        else:
            sys.exit("stage.py receive | send MODEL.basalt")
