"""BLAKE3 wrapper using native `blake3` when installed and a bit-exact fallback otherwise."""

from __future__ import annotations

import struct

try:
    import blake3 as _native_blake3  # type: ignore[import-not-found]
except ImportError:
    _native_blake3 = None

_IV = (
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
    0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
)
_MSG_PERM = (2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8)
_CHUNK_START = 1 << 0
_CHUNK_END = 1 << 1
_PARENT = 1 << 2
_ROOT = 1 << 3
_BLOCK_LEN = 64
_CHUNK_LEN = 1024


def _rotr32(x: int, n: int) -> int:
    return ((x >> n) | ((x << (32 - n)) & 0xFFFFFFFF)) & 0xFFFFFFFF


def _g(s: list[int], a: int, b: int, c: int, d: int, mx: int, my: int) -> None:
    s[a] = (s[a] + s[b] + mx) & 0xFFFFFFFF
    s[d] = _rotr32(s[d] ^ s[a], 16)
    s[c] = (s[c] + s[d]) & 0xFFFFFFFF
    s[b] = _rotr32(s[b] ^ s[c], 12)
    s[a] = (s[a] + s[b] + my) & 0xFFFFFFFF
    s[d] = _rotr32(s[d] ^ s[a], 8)
    s[c] = (s[c] + s[d]) & 0xFFFFFFFF
    s[b] = _rotr32(s[b] ^ s[c], 7)


def _round(s: list[int], m: list[int]) -> None:
    _g(s, 0, 4, 8, 12, m[0], m[1])
    _g(s, 1, 5, 9, 13, m[2], m[3])
    _g(s, 2, 6, 10, 14, m[4], m[5])
    _g(s, 3, 7, 11, 15, m[6], m[7])
    _g(s, 0, 5, 10, 15, m[8], m[9])
    _g(s, 1, 6, 11, 12, m[10], m[11])
    _g(s, 2, 7, 8, 13, m[12], m[13])
    _g(s, 3, 4, 9, 14, m[14], m[15])


def _compress(cv: list[int], block_words: list[int], counter: int, block_len: int, flags: int) -> list[int]:
    s = [
        cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
        _IV[0], _IV[1], _IV[2], _IV[3],
        counter & 0xFFFFFFFF, (counter >> 32) & 0xFFFFFFFF,
        block_len, flags,
    ]
    m = list(block_words)
    for r in range(7):
        _round(s, m)
        if r < 6:
            m = [m[i] for i in _MSG_PERM]
    for i in range(8):
        s[i] ^= s[i + 8]
        s[i + 8] ^= cv[i]
    return s


class _PureBlake3Hasher:
    """Bit-exact BLAKE3 fallback matching Rust `blake3` crate output."""

    def __init__(self, data: bytes = b"") -> None:
        self._buf = bytearray()
        if data:
            self._buf.extend(data)

    def update(self, data: bytes) -> _PureBlake3Hasher:
        self._buf.extend(data)
        return self

    def digest(self) -> bytes:
        data = bytes(self._buf)
        n = len(data)
        if n == 0:
            out = _compress(list(_IV), [0] * 16, 0, 0, _CHUNK_START | _CHUNK_END | _ROOT)
            return struct.pack("<8I", *out[:8])
        cv_stack: list[list[int]] = []
        num_chunks = (n + _CHUNK_LEN - 1) // _CHUNK_LEN
        for chunk_idx in range(num_chunks):
            chunk = data[chunk_idx * _CHUNK_LEN : (chunk_idx + 1) * _CHUNK_LEN]
            is_single = num_chunks == 1
            cv = list(_IV)
            num_blocks = (len(chunk) + _BLOCK_LEN - 1) // _BLOCK_LEN
            for b_idx in range(num_blocks):
                blk = chunk[b_idx * _BLOCK_LEN : (b_idx + 1) * _BLOCK_LEN]
                blk_len = len(blk)
                padded = blk + b"\x00" * (_BLOCK_LEN - blk_len)
                words = list(struct.unpack("<16I", padded))
                flags = 0
                if b_idx == 0:
                    flags |= _CHUNK_START
                if b_idx == num_blocks - 1:
                    flags |= _CHUNK_END
                    if is_single:
                        flags |= _ROOT
                out = _compress(cv, words, chunk_idx, blk_len, flags)
                if is_single and b_idx == num_blocks - 1:
                    return struct.pack("<8I", *out[:8])
                cv = out[:8]
            total_chunks = chunk_idx + 1
            while (total_chunks & 1) == 0:
                left = cv_stack.pop()
                is_final_root = (chunk_idx == num_chunks - 1) and (len(cv_stack) == 0)
                flags = _PARENT | (_ROOT if is_final_root else 0)
                out = _compress(list(_IV), left + cv, 0, _BLOCK_LEN, flags)
                if is_final_root:
                    return struct.pack("<8I", *out[:8])
                cv = out[:8]
                total_chunks >>= 1
            cv_stack.append(cv)
        right = cv_stack.pop()
        while cv_stack:
            left = cv_stack.pop()
            flags = _PARENT | (_ROOT if not cv_stack else 0)
            out = _compress(list(_IV), left + right, 0, _BLOCK_LEN, flags)
            if not cv_stack:
                return struct.pack("<8I", *out[:8])
            right = out[:8]
        raise AssertionError("unreachable")

    def hexdigest(self) -> str:
        return self.digest().hex()


def new_blake3(data: bytes = b""):
    if _native_blake3 is not None:
        return _native_blake3.blake3(data)
    return _PureBlake3Hasher(data)


def blake3_hex(data: bytes) -> str:
    return "0x" + new_blake3(data).hexdigest()


def blake3_bytes(data: bytes) -> bytes:
    return new_blake3(data).digest()


def merkle_root_hex(leaf_hexes: list[str]) -> str:
    """Canonical BLAKE3 binary Merkle root over 32-byte hex leaf digests."""
    if not leaf_hexes:
        return blake3_hex(b"pknt-empty-merkle")
    nodes = [bytes.fromhex(h[2:] if h.startswith("0x") else h) for h in leaf_hexes]
    while len(nodes) > 1:
        next_level: list[bytes] = []
        for i in range(0, len(nodes), 2):
            left = nodes[i]
            right = nodes[i + 1] if i + 1 < len(nodes) else nodes[i]
            next_level.append(blake3_bytes(b"pknt-merkle-node" + left + right))
        nodes = next_level
    return "0x" + nodes[0].hex()
