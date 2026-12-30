# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Generator of the assembler loop of `prefill_attention_long_gfx1250`: six tiles of 16 queries a
wave, 128 keys a round, FP8 keys and values."""

from collections.abc import Iterable
from dataclasses import dataclass, field

from vllm.model_executor.layers.rocm_replay_gfx1250 import MOVER_ROOM

TILES = 6
WAVES = 4
_PHASE = 8 * TILES
_ROUND = 8 * _PHASE

_KEY, _VALUE, _RAW = 272, 288, 272
_KEYS, _VALUES, _RAWS = 0, 128 * _KEY, 128 * (_KEY + _VALUE)
_SET = 0x20000
LOCAL_BYTES = _SET + _RAWS + 128 * _RAW

PART_FLOATS = 2112
PIECE_BYTES = 4 * PART_FLOATS * WAVES * TILES


def _score(c: int, j: int) -> int:
    return c % 2 * 16 * TILES + 16 * j


def _value(d: int) -> int:
    return 1016 if d == 7 else 32 * TILES + 8 * d


def _query(j: int, k: int) -> int:
    return 256 + 32 * j + 8 * k


def _raw(block: int) -> int:
    return 256 + 32 * TILES + 4 * (block % 4)


def _wide(block: int) -> int:
    return 256 + 32 * TILES + 16 + 8 * (block % 6)


def _output(j: int, d: int) -> int:
    return 512 + 256 * (d // 4) + 32 * j + 8 * (d % 4)


def _key(i: int) -> int:
    return 512 + 256 * (i // 4) + 32 * TILES + 8 * (i % 4)


_REFERENCE = (740, 748, 756, 764, 996, 1004)
_CHUNK_SUM = (736, 738, 744, 746, 752, 754)
_SUMS = (
    (1000, 995, 992, 1003, 1008, 1011),
    (994, 993, 1002, 1001, 1010, 1009),
)
_TOP = (761, 763)
_KEY_AT, _VALUE_AT, _VALUE_AT2 = 248, 760, 1012
_KEY_TO, _VALUE_TO, _RAW_AT = 1013, 1014, 1015
_TEMP = range(249, 256)


def _chunk_sum(c: int, j: int) -> int:
    return _CHUNK_SUM[j] + (j + c) % 2


def _sum(c: int, j: int) -> int:
    return _SUMS[c % 2][j]


_SCALARS = {
    "args": (0, 2),
    "wave": (2, 1),
    "t0": (3, 1),
    "mover": (4, 4),
    "a": (8, 2),
    "entry": (10, 2),
    "shape": (12, 8),
    "q": (20, 2),
    "kv": (22, 2),
    "table": (24, 2),
    "part": (26, 2),
    "r0": (28, 1),
    "r1": (29, 1),
    "limit": (30, 1),
    "seq": (31, 1),
    "rows": (32, 1),
    "scale": (33, 1),
    "more": (34, 1),
    "block": (40, 2),
    "token": (42, 1),
    "page": (43, 1),
    "shift": (44, 1),
    "qrow": (45, 1),
    "row": (48, 1),
    "last": (49, 1),
    "to": (
        51,
        1,
    ),
    "to_sum": (52, 1),
    "flag": (53, 1),
    "over": (54, 1),
    "limit16": (55, 1),
    "round": (56, 1),
    "cut_round": (
        57,
        1,
    ),
    "force": (58, 1),
    "first_end": (60, 1),
    "last_end": (61, 1),
    "k0": (62, 1),
    "cut": (64, 1),
    "tries": (65, 1),
    "m0": (66, 1),
    "m1": (67, 1),
    "identity": (70, 2),
    "t1": (72, 1),
    "segments": (96, 2),
}


def _s(name: str, part: slice | int | None = None) -> str:
    first, count = _SCALARS[name]
    if isinstance(part, int):
        first, count = first + part, 1
    elif part is not None:
        first, count = first + part.start, part.stop - part.start
    return f"s{first}" if count == 1 else f"s[{first}:{first + count - 1}]"


@dataclass(eq=False)
class _Op:
    name: str
    dst: tuple[int, int] | None = None
    src: list = field(default_factory=list)
    mod: str = ""
    kind: str = "vector"
    scalar_dst: str = ""
    tag: tuple[str, int] | None = None

    def registers(self) -> tuple[list[int], list[int]]:
        if self.name == "add_sums":
            (new, _), (a, b, new2, c, d) = self.dst, [x[0] for x in self.src]
            return [new, new2], [a, b, c, d]
        read = [r for x in self.src if isinstance(x, tuple) for r in _span(*x)]
        return list(_span(*self.dst)) if self.dst else [], read

    def banks(self) -> list[int | None]:
        high = [x[0] >> 8 if isinstance(x, tuple) else None for x in self.src]
        if self.name == "scale":
            high = [None, *high]
        elif self.name == "add_sums":
            high = high[:2]
        high += [None] * (3 - len(high))
        return [*high, self.dst[0] >> 8 if self.dst else None]


def _span(first: int, count: int) -> range:
    return range(first, first + count)


def _text(*lines: str) -> _Op:
    return _Op("\n".join(lines), kind="text")


_GAP, _LANDED, _BANK0, _SIGNAL, _WAIT, _STORED = (
    _text(x) for x in ("GAP", "LANDED", "BANK0", "SIGNAL", "WAIT", "STORED")
)


def _v(name: str, dst: int | None, *src, mod="", to="", kind="vector") -> _Op:
    src = [(x, 1) if isinstance(x, int) else x for x in src]
    return _Op(name, None if dst is None else (dst, 1), src, mod, kind, to)


def _load(dst: int, at: int, offset: int, name="ds_load_b128") -> _Op:
    return _Op(name, (dst, 4), [(at, 1)], f"offset:{offset}" if offset else "", "load")


def _store(at: int, src: int, offset: int) -> _Op:
    mod = f"offset:{offset}" if offset else ""
    return _Op("ds_store_b128", None, [(at, 1), (src, 4)], mod, "store")


def _global(name: str, dst: int | None, src: list, mod: str) -> _Op:
    return _Op(name, None if dst is None else (dst, 4), src, mod, "global")


def _matmul(dst: int, a: int, b: int, first: bool = False) -> _Op:
    src = [(a, 8), (b, 8), "0" if first else (dst, 8)]
    return _Op("v_wmma_f32_16x16x32_f16", (dst, 8), src, kind="matrix")


def _scale(x: int, j: int) -> _Op:
    copy = 2 if x % 8 == 4 else 0
    return _Op("scale", (x, 2), [(x, 2), (_REFERENCE[j] + copy, 2)])


def _add2(dst: int, a: int, b: int) -> _Op:
    return _Op("add2", (dst, 2), [(a, 2), (b, 2)])


def _add_sums(c: int) -> list[_Op]:
    ops = []
    for j in range(0, TILES, 2):
        x, y = ((_sum(c - 1, i), _chunk_sum(c, i)) for i in (j, j + 1))
        src = [(r, 1) for r in (*x, _sum(c, j + 1), *y)]
        ops.append(_Op("add_sums", (_sum(c, j), 1), src))
    return ops


def _other_set(at: int) -> _Op:
    return _v("v_xor_b32", at, hex(_SET), at)


def _scores(c: int, key=_key) -> list[_Op]:
    return [
        _matmul(_score(c, j) + 8 * half, key(4 * half + k), _query(j, k), k == 0)
        for half in range(2)
        for k in range(4)
        for j in range(TILES)
    ]


def _outputs(c: int) -> list[_Op]:
    return [
        _matmul(_output(j, d), _value(d), _score(c, j))
        for d in range(8)
        for j in range(TILES)
    ]


def _load_values(c: int) -> list[_Op]:
    at = c % 4 * 32 * _VALUE
    return [
        _load(
            _value(i // 2) + 4 * (i % 2),
            _VALUE_AT if i < 8 else _VALUE_AT2,
            at + i // 2 * 32 + i % 2 * 16 * _VALUE,
            "ds_load_tr_b128",
        )
        for i in range(16)
    ]


def _load_keys(c: int, to=_key, at: int = _KEY_AT) -> list[_Op]:
    first = c % 4 * 32 * _KEY
    return [
        _load(
            to(i // 2) + 4 * (i % 2),
            at,
            first + i // 8 * 16 * _KEY + i // 2 % 4 * 64 + i % 2 * 32,
        )
        for i in range(16)
    ]


def _load_raw(block: int) -> _Op:
    return _load(_raw(block), _RAW_AT, block % 2 * 16 * _RAW + block // 2 * 32)


def _widen(block: int) -> list[_Op]:
    to, raw = _wide(block), _raw(block)
    return [
        _v(
            "v_cvt_pk_f16_fp8",
            to + e,
            raw + e // 2,
            mod="op_sel:[1,0]" if e % 2 else "",
        )
        for e in range(8)
    ]


def _store_wide(block: int, half: int) -> _Op:
    at, row = (_KEY_TO, _KEY) if block < 8 else (_VALUE_TO, _VALUE)
    offset = block % 2 * 16 * row + block // 2 % 4 * 64 + half * 16
    return _store(at, _wide(block) + 4 * half, offset)


def _next_rows() -> list[str]:
    a, a_low, a_high, entry, t = _s("a"), _s("a", 0), _s("a", 1), _s("entry"), _s("t0")
    row = _s("row")
    return [
        f"s_add_u32 {row}, {row}, 128",
        f"s_min_u32 {a_low}, {row}, {_s('last')}",
        f"s_lshr_b32 {a_low}, {a_low}, {_s('shift')}",
        f"s_lshl_b32 {a_low}, {a_low}, 2",
        f"s_load_b32 {_s('entry', 0)}, {_s('table')}, {a_low}",
        "",
        "s_wait_kmcnt 0",
        f"s_mul_u64 {a}, {entry}, {_s('block')}",
        f"s_and_b32 {t}, {row}, {_s('page')}",
        f"s_mul_i32 {t}, {t}, {_s('token')}",
        f"s_add_u32 {a_low}, {a_low}, {t}\ns_addc_u32 {a_high}, {a_high}, 0",
        f"s_add_nc_u64 {_s('mover', slice(2, 4))}, {a}, {_s('kv')}",
        f"s_or_b32 {_s('mover', 3)}, {_s('mover', 3)}, 0x80000000",
        f"s_sub_i32 {t}, {_s('seq')}, {row}",
        f"s_max_i32 {t}, {t}, 0",
        f"s_min_i32 {t}, {t}, 32",
        f"s_lshl_b32 {_s('shape', 2)}, {t}, 16",
    ]


_MOVE = (
    f"s_mov_b32 {_s('mover', 1)}, {_s('to')}",
    MOVER_ROOM.replace(r"\n\t", "\n") + f"tensor_load_to_lds {_s('mover')}, {_s('shape')}",
    "v_nop\nv_nop",
    f"s_sub_u32 {_s('to')}, {_s('to_sum')}, {_s('to')}",
)


def _softmax(c: int) -> list[list[_Op]]:
    pairs: list[list[_Op]] = []
    for half in range(2):
        x = [_score(c, j) + 8 * half for j in range(TILES)]
        scale = [_scale(x[0] + e, 0) for e in range(0, 8, 2)]
        pairs += [scale[:2], scale[2:]]
        for t in range(TILES + 2):
            exps = []
            if t < TILES:
                exps = [
                    _v("v_exp_f32", x[t] + e, x[t] + e, kind="exp") for e in range(8)
                ]
            scale = pack = add = [None] * 4
            if t + 1 < TILES:
                scale = [_scale(x[t + 1] + e, t + 1) for e in range(0, 8, 2)]
            if t >= 2:
                y, to = x[t - 2], _score(c, t - 2) + 4 * half
                pack = [
                    _v("v_cvt_pk_f16_f32", to + e, y + 2 * e, y + 2 * e + 1)
                    for e in range(4)
                ]
            if half == 0:
                if 1 <= t <= TILES:
                    y, total = x[t - 1], _CHUNK_SUM[t - 1]
                    add = [
                        _add2(total, y, y + 2),
                        _add2(total, total, y + 4),
                        _add2(total, total, y + 6),
                    ]
                rest = [
                    (scale[0], add[0]),
                    (pack[0], pack[1]),
                    (scale[1], add[1]),
                    (pack[2], pack[3]),
                    (scale[2], add[2]),
                    (scale[3],),
                ]
            else:
                if t >= 2:
                    total = _CHUNK_SUM[t - 2]
                    add = [
                        _add2(y + 4, y + 4, y),
                        _add2(y + 6, y + 6, y + 2),
                        _add2(y + 4, y + 4, y + 6),
                        _add2(total, total, y + 4),
                    ]
                rest = [
                    (scale[0], pack[0]),
                    (pack[1], pack[2]),
                    (pack[3], scale[1]),
                    (add[0], add[1]),
                    (scale[2], add[2]),
                    (scale[3], add[3]),
                ]
            rest = [q for q in ([op for op in p if op] for p in rest) if q]
            while exps or rest:
                if exps:
                    pairs.append([exps.pop(0)])
                if rest and (len(rest) * 8 >= len(exps) * 6 or not exps):
                    pairs.append(rest.pop(0))
    total, top = [_chunk_sum(c, j) for j in range(TILES)], _TOP[c % 2]
    ends = [
        _v("v_add_f32", total[j], _CHUNK_SUM[j], _CHUNK_SUM[j] + 1)
        for j in range(TILES)
    ]
    ends.append(_v("v_max_num_f32", top, total[0], total[1]))
    ends += [_v("v_max3_num_f32", top, top, total[j], total[j + 1]) for j in (2, 4)]
    ends.append(_v("v_cmp_ge_f32_e64", None, top, _s("limit16"), to=_s("over")))
    ends += _add_sums(c)
    pairs += [ends[i : i + 2] for i in range(0, len(ends), 2)]
    _fill_pairs(pairs)
    for pair in pairs:
        for op in pair:
            op.tag = ("softmax", c)
    return pairs


def _fill_pairs(pairs: list[list[_Op]]) -> None:

    def single(pair):
        return len(pair) == 1 and pair[0].kind != "exp"

    i = 0
    while i < len(pairs):
        if single(pairs[i]):
            wrote, read = map(set, pairs[i][0].registers())
            for k in range(i + 1, min(i + 40, len(pairs))):
                if single(pairs[k]):
                    w, r = map(set, pairs[k][0].registers())
                    if not (r & wrote or w & (wrote | read)):
                        pairs[i] += pairs.pop(k)
                        break
                for op in pairs[k]:
                    w, r = op.registers()
                    wrote |= set(w)
                    read |= set(r)
        i += 1


def _trip_place(c: int) -> int:
    return (2 * c + 3) * _PHASE % _ROUND


class _Round:

    def __init__(self) -> None:
        self.matrix = [op for c in range(4) for op in _scores(c) + _outputs(c - 1)]
        self.front: list[list[_Op]] = [[] for _ in range(_ROUND)]
        self.loads: list[list[_Op]] = [[] for _ in range(_ROUND)]
        self.behind: list[list[_Op]] = [[] for _ in range(_ROUND)]
        self.work: list[tuple[float, int, list[_Op]]] = []
        for c in range(4):
            pairs = _softmax(c)
            at = 2 * _PHASE * c + _PHASE / 2 + 1
            for i, pair in enumerate(pairs):
                self.work.append((at + (2 * _PHASE - 2) * i / len(pairs), c, pair))
        for c in range(4):
            at = 2 * _PHASE * c
            for i, op in enumerate(_load_values(c - 1)):
                self.loads[at + i * TILES // 2].append(op)
            at += _PHASE
            for i, op in enumerate(_load_keys(c + 1)):
                late = 4 * TILES + (i - 8) * 3 * TILES // 8
                self.loads[at + (i * TILES // 2 if i < 8 else late)].append(op)
        self._switch(_PHASE + 0.5, _VALUE_AT, _VALUE_AT2)
        self._switch(6 * _PHASE - 1, _KEY_AT)
        stores = self._widening()
        self.front[_PHASE + 1].insert(0, _text("s_wait_tensorcnt 1"))
        self.front[_PHASE + 7 * TILES + 1].append(_SIGNAL)
        self.front[int(2.2 * _PHASE)].append(_WAIT)
        self.front[7 * _PHASE - 1] += [_STORED, _SIGNAL]
        self.front[7 * _PHASE].insert(0, _WAIT)
        self._switch(7 * _PHASE + 3, _KEY_TO, _VALUE_TO)
        self._switch(7 * _PHASE + 4, _RAW_AT)
        self.front[0].insert(0, _text(*_MOVE))
        for i, line in enumerate(_next_rows()):
            if line:
                at = 2 + 2 * i + (2 * _PHASE if i > 5 else 0)
                self.front[at].append(_text(line))
        self.front[_PHASE + _PHASE // 2].append(
            _text(
                f"s_cmp_ge_u32 {_s('round')}, {_s('cut_round')}",
                f"s_cselect_b32 {_s('force')}, -1, 0",
            )
        )
        self._place_work(stores)
        for c in range(4):
            leave = _text(
                f"s_or_b32 {_s('flag')}, {_s('over')}, {_s('force')}",
                f"s_cbranch_scc1 .Ltrip{c}",
            )
            self.front[_trip_place(c)][:0] = [leave, _text(f"BACK {c}")]
        leave = _text(
            f"s_cmp_eq_u32 {_s('round')}, {_s('r1')}", "s_cbranch_scc1 .Lsegment_end"
        )
        self.front[2 * _PHASE].insert(0, leave)

    def _switch(self, at: float, *addresses: int) -> None:
        self.work.append((at, 8, [_other_set(a) for a in addresses]))

    def _widening(self) -> list[tuple[list[int], int]]:
        stores = []
        start = _PHASE + 2
        for at, blocks in (
            (int(2.5 * _PHASE), range(5)),
            (int(4.5 * _PHASE), range(5, 11)),
            (int(6.5 * _PHASE), range(11, 16)),
        ):
            step = (at - 3 - start) / len(blocks)
            free = [
                m
                for m in range(at, at + 4 * TILES - (2 if at > 6 * _PHASE else 0))
                if not self.loads[m]
            ]
            assert len(free) >= 2 * len(blocks)
            for i, block in enumerate(blocks):
                t = start + i * step
                self.front[int(t)].append(_load_raw(block))
                numbers = range(len(self.work), len(self.work) + 4)
                ops = _widen(block)
                for e in range(0, 8, 2):
                    place = t + step * 0.35 + e * step * 0.08
                    self.work.append((place, 9, ops[e : e + 2]))
                for half in range(2):
                    self.loads[free[2 * i + half]].append(_store_wide(block, half))
                stores.append((numbers, free[2 * i]))
            start = at + 2
        return stores

    def _place_work(self, stores) -> None:
        rate = len(self.work) / _ROUND + 0.02
        queue = sorted(
            (at + r * _ROUND, order, k, r)
            for r in range(5)
            for k, (at, order, _) in enumerate(self.work)
        )
        slot, place = 0.0, {}
        for at, _, k, r in queue:
            slot = max(slot, int(at) * rate)
            m = int(slot / rate + 1e-9) - 3 * _ROUND
            slot += 1
            if r == 3:
                place[k] = m
            if 0 <= m < _ROUND:
                self.behind[m] += self.work[k][2]
        for k, (_, order, _) in enumerate(self.work):
            if order < 4:
                assert place[k] < (2 * order + 3) * _PHASE - 7, "softmax ends late"
        for numbers, first in stores:
            assert max(place[k] for k in numbers) < first, "store before conversion"

    def begun(self, c: int) -> list[_Op]:
        end = _trip_place(c)
        ops = [op for m in range(end - _PHASE, end) for op in self.behind[m]]
        return [op for op in ops if op.tag == ("softmax", (c + 1) % 4)]

    def ops(self) -> list[_Op]:
        return [
            op
            for m in range(_ROUND)
            for op in (
                *self.front[m],
                *self.loads[m],
                self.matrix[m],
                *self.behind[m],
            )
        ]


class _Writer:

    def __init__(self, expert: bool = False) -> None:
        self.expert = expert
        self.banks = 0
        self.memory = self.vector = self.matrix = self.slots = self.stored = 0
        self.loading: dict[int, int] = {}
        self.written: dict[int, int] = {}
        self.memory_reads: dict[int, int] = {}
        self.matrix_reads: dict[int, int] = {}
        self.matrix_wrote: dict[int, int] = {}
        self.matrix_read_at: dict[int, int] = {}
        self.back: dict[int, int] = {}
        self.lines: list[str] = []

    def write(self, ops: Iterable[_Op]) -> str:
        self.lines, ops = [], list(ops)
        for i, op in enumerate(ops):
            if op.kind == "text":
                self._write_text(op.name)
                continue
            self._wait(op)
            self._check_gap(op)
            banks = op.banks()
            if op.kind in ("load", "store"):
                follows = (x for x in ops[i + 1 : i + 4] if x.kind == "matrix")
                if after := next(follows, None):
                    both = zip(banks, after.banks())
                    banks = [b if a is None else a for a, b in both]
            self._select(banks)
            self.lines.append(self._format(op))
            self._count(op)
        return "\n".join(self.lines)

    def _select(self, banks) -> None:
        new = self.banks
        for i, bank in enumerate(banks):
            if bank is not None:
                new = new & ~(3 << 2 * i) | bank << 2 * i
        if new != self.banks:
            self.lines.append(f"s_set_vgpr_msb {new}")
            self.banks = new

    def _write_text(self, text: str) -> None:
        if text == "SIGNAL":
            self.lines.append("s_barrier_signal -1")
        elif text == "WAIT":
            self.lines.append("s_barrier_wait -1")
        elif text == "STORED":
            self._landed(self.stored)
        elif text == "LANDED":
            self._landed(self.memory)
        elif text == "BANK0":
            self._select([0] * 4)
        elif text == "GAP":
            self.lines += ["v_nop"] * 5
            self.slots += 5
            self.vector += 5
        elif text.startswith("BACK"):
            self.back[int(text[5:])] = self.banks
            self.lines.append(f".Lback{text[5:]}:")
        elif text.startswith("BANKS"):
            self.banks = int(text[6:])
            self.lines.append(f"s_set_vgpr_msb {self.banks}")
        else:
            self.lines.append(text)
            self.slots += text.count("v_nop")

    def _landed(self, number: int) -> None:
        self.lines.append(f"s_wait_dscnt {self.memory - number}")
        self.loading = {r: n for r, n in self.loading.items() if n > number}

    def _wait(self, op: _Op) -> None:
        writes, reads = op.registers()
        if need := [self.loading[r] for r in {*writes, *reads} if r in self.loading]:
            behind = self.memory - max(need)
            if self.lines and self.lines[-1].startswith("ds_") and behind:
                self.lines.insert(-1, f"s_wait_dscnt {behind - 1}")
            else:
                self.lines.append(f"s_wait_dscnt {behind}")
            self.loading = {r: n for r, n in self.loading.items() if n > max(need)}
        if not self.expert:
            return
        if op.kind in ("load", "store", "global"):
            ages = [
                self.vector - self.written[r]
                for r in reads + writes
                if r in self.written
            ]
            ages += [
                self.matrix - self.matrix_reads[r]
                for r in writes
                if r in self.matrix_reads
            ]
            if ages and min(ages) < 31:
                self.lines.append(f"s_wait_alu depctr_va_vdst({min(*ages, 14)})")
        else:
            ages = [
                self.memory - self.memory_reads[r]
                for r in writes
                if r in self.memory_reads
            ]
            if ages and min(ages) < 15:
                self.lines.append(f"s_wait_alu depctr_vm_vsrc({min(*ages, 6)})")

    def _check_gap(self, op: _Op) -> None:
        writes, reads = op.registers()
        if op.kind == "matrix":
            fed = [r for x in op.src[:2] for r in _span(*x)]
            near = [r for r in fed if self.slots - self.matrix_wrote.get(r, -9) < 5]
        else:
            near = [
                r
                for r in reads + writes
                if self.slots - self.matrix_wrote.get(r, -9) < 4
            ]
            near += [
                r for r in writes if self.slots - self.matrix_read_at.get(r, -9) < 4
            ]
        assert not near, f"{op}: distance to {near}"

    def _count(self, op: _Op) -> None:
        writes, reads = op.registers()
        if op.kind in ("load", "store"):
            self.memory += 1
            if op.kind == "store":
                self.stored = self.memory
            self.memory_reads.update(dict.fromkeys(reads, self.memory))
            if op.kind == "load":
                self.loading.update(dict.fromkeys(writes, self.memory))
        elif op.kind == "matrix":
            self.matrix += 1
            for r in writes:
                self.matrix_wrote[r] = self.slots
                self.written.pop(r, None)
            for r in (r for x in op.src[:2] for r in _span(*x)):
                self.matrix_reads[r] = self.matrix
                self.matrix_read_at[r] = self.slots
        elif op.kind != "global":
            self.slots += 1
            self.vector += op.kind != "exp"
            for r in writes:
                self.written[r] = self.vector
                self.matrix_wrote.pop(r, None)

    @staticmethod
    def _format(op: _Op) -> str:
        def v(first: int, count: int = 1) -> str:
            low = first % 256
            return f"v{low}" if count == 1 else f"v[{low}:{low + count - 1}]"

        def dual(name: str, *operands) -> str:
            halves = (f"v_dual_{name} {', '.join(x)}" for x in operands)
            return " :: ".join(halves)

        if op.name == "add_sums":
            new, a, b, *second = (v(x[0]) for x in (op.dst, *op.src))
            return dual("add_f32", (new, a, b), second)
        if op.name in ("scale", "add2"):
            to, a, b = op.dst[0], op.src[0][0], op.src[1][0]
            assert (a - b) % 8, "two sources in one register bank"
            if op.name == "add2":
                x, y = ((v(to + i), v(a + i), v(b + i)) for i in range(2))
                return dual("add_f32", x, y)
            x, y = ((v(a + i), _s("scale"), v(a + i), v(b + i)) for i in (1, 0))
            return dual("fma_f32", x, y)
        operands = [op.scalar_dst] if op.scalar_dst else []
        operands += [v(*op.dst)] if op.dst else []
        operands += [x if isinstance(x, str) else v(*x) for x in op.src]
        return f"{op.name} {', '.join(operands)} {op.mod}".rstrip()


_NORMAL_MODE = "s_setreg_imm32_b32 hwreg(26, 0, 2), 0"
_REST = "s_wait_alu depctr_va_vdst(0) depctr_vm_vsrc(0)"


def _enter_round(banks: int, c: int) -> _Op:
    expert = "s_setreg_imm32_b32 hwreg(26, 0, 2), 2"
    return _text(f"s_set_vgpr_msb {banks}", _REST, expert, f"s_branch .Lback{c}")


def _row_ends() -> list[_Op]:
    s0, s1, t = _s("t0"), _s("t1"), _TEMP
    return [
        _text(
            f"s_sub_i32 {s0}, {_s('limit')}, {_s('k0')}",
            f"s_mul_i32 {s1}, {_s('wave')}, {2 * TILES}",
            f"s_add_i32 {s0}, {s0}, {s1}",
            f"s_sub_i32 {s1}, {_s('last')}, {_s('k0')}",
        ),
        _v("v_mbcnt_lo_u32_b32", t[0], "-1", "0"),
        _v("v_lshrrev_b32", t[1], "4", t[0]),
        _v("v_lshlrev_b32", t[1], "3", t[1]),
        _v("v_and_b32", t[0], "15", t[0]),
        _v("v_lshrrev_b32", t[0], "3", t[0]),
        _v("v_add_nc_u32", t[0], s0, t[0]),
    ]


def _row_end(j: int) -> list[_Op]:
    end = _TEMP[2]
    return [
        _v("v_add_nc_u32", end, f"{2 * j}", _TEMP[0]),
        _v("v_min_i32", end, _s("t1"), end),
        _v("v_sub_nc_u32", end, end, _TEMP[1]),
    ]


def _first_reference() -> list[_Op]:
    ops: list[_Op] = []
    t, top, m0 = _TEMP, _CHUNK_SUM, _s("m0")
    for j in range(TILES):
        ops.append(_v("v_mov_b32", top[j], "0xff800000"))
    number, at = _s("m1"), t[3]
    ops += [_text(f"s_mov_b32 {number}, 0"), _v("v_xor_b32", at, hex(_SET), _KEY_AT)]
    ops += [_GAP, _BANK0, _text(".Lsample:"), *_load_keys(0, at=at), _LANDED]
    ops += [*_scores(0), _GAP, _text(*_sample_row(number, "k0")), *_row_ends()]
    for j in range(TILES):
        ops += _row_end(j)
        for half in range(2):
            x = _score(0, j) + 8 * half
            ops += [_scale(x + e, j) for e in range(0, 8, 2)]
            for e in range(8):
                ops += [
                    _v("v_cmp_le_i32_e64", None, f"{16 * half + e}", t[2], to=m0),
                    _v("v_cndmask_b32_e64", x + e, "0xff800000", x + e, m0),
                    _v("v_max_num_f32", top[j], top[j], x + e),
                ]
    ops += [_v("v_add_nc_u32", at, f"{32 * _KEY}", at), _GAP, _BANK0]
    ops.append(
        _text(
            f"s_add_u32 {number}, {number}, 1",
            f"s_cmp_lg_u32 {number}, {WAVES}",
            "s_cbranch_scc1 .Lsample",
        )
    )
    for j in range(TILES):
        ref = _REFERENCE[j]
        ops += [
            _v("v_mov_b32", t[0], top[j]),
            _v("v_permlanex16_b32", t[0], t[0], _s("identity", 0), _s("identity", 1)),
            _v("v_max_num_f32", t[0], t[0], top[j]),
            _v("v_floor_f32", t[0], t[0]),
            _v("v_sub_f32", ref, "0x40c00000", t[0]),
            *(_v("v_mov_b32", ref + i, ref) for i in (1, 2, 3)),
        ]
    return ops


def _sample_row(number: str, to: str) -> list[str]:
    s1, first = _s("t1"), _s(to)
    return [
        f"s_lshr_b32 {first}, {_s('limit')}, 5",
        f"s_add_i32 {first}, {first}, {number}",
        f"s_sub_i32 {first}, {first}, 2",
        f"s_max_i32 {first}, {first}, 0",
        f"s_lshr_b32 {s1}, {_s('last')}, 5",
        f"s_min_i32 {first}, {first}, {s1}",
        f"s_cmp_eq_u32 {number}, 0",
        f"s_cselect_b32 {first}, 0, {first}",
        f"s_lshl_b32 {first}, {first}, 5",
    ]


def _side_trip(c: int, loop: _Round, banks: int) -> list[_Op]:
    ops: list[_Op] = []
    t = _TEMP

    def add(name, dst, *src, **more) -> None:
        ops.append(_v(name, dst, *src, **more))

    def text(*lines) -> None:
        ops.append(_text(*lines))

    def label(name) -> None:
        ops.extend([_GAP, _LANDED, _BANK0, _text(f".Lt{c}_{name}:")])

    def go(name, how="s_branch") -> None:
        ops.extend([_BANK0, _text(f"{how} .Lt{c}_{name}")])

    k0, cut, over = _s("k0"), _s("cut"), _s("over")
    s0, m0 = _s("t0"), _s("m0")

    text(f".Ltrip{c}:", "s_wait_dscnt 0", _REST)
    ops.append(_GAP)
    text(_NORMAL_MODE)
    text(f"BANKS {banks}")
    text(
        f"s_lshl_b32 {k0}, {_s('round')}, 7",
        f"s_add_i32 {k0}, {k0}, {32 * c if c < 3 else -32}",
        f"s_add_i32 {s0}, {k0}, 31",
        f"s_cmp_gt_i32 {s0}, {_s('first_end')}",
        f"s_cselect_b32 {cut}, -1, 0",
        f"s_or_b32 {s0}, {over}, {cut}",
    )
    text(f"s_cbranch_scc0 .Lt{c}_nothing", f"s_cmp_gt_i32 {k0}, {_s('last_end')}")
    go("unseen", "s_cbranch_scc1")
    if c in (2, 3):
        add("v_xor_b32", t[0], hex(_SET), _KEY_AT)
    else:
        add("v_mov_b32", t[0], _KEY_AT)
    ops += _load_keys(c, _value, t[0])
    ops.append(_LANDED)
    text(f"s_mov_b32 {_s('tries')}, 10", f"s_cmp_lg_u32 {cut}, 0")
    go("weights", "s_cbranch_scc1")
    for j in range(TILES):
        add("v_sub_f32", _chunk_sum(c, j), _sum(c, j), _sum(c - 1, j))

    label("reference")
    for j in range(TILES):
        total, up, part = t[1], t[2], _chunk_sum(c, j)
        add("v_mov_b32", total, part)
        add("v_permlanex16_b32", total, total, _s("identity", 0), _s("identity", 1))
        add("v_add_f32", total, total, part)
        add("v_frexp_exp_i32_f32", up, total)
        add("v_add_nc_u32", up, "-9", up)
        add("v_cmp_ge_f32_e64", None, total, _s("limit16"), to=m0)
        add("v_cndmask_b32_e64", up, "0", up, m0)
        add("v_cmp_eq_f32_e64", None, total, "0x7f800000", to=m0)
        add("v_cndmask_b32_e64", up, up, "0x60", m0)
        add("v_cvt_f32_i32", t[3], up)
        ref = _REFERENCE[j]
        add("v_sub_f32", ref, ref, t[3])
        for i in (1, 2, 3):
            add("v_mov_b32", ref + i, ref)
        add("v_sub_nc_u32", up, "0", up)
        add("v_ldexp_f32", _sum(c - 1, j), _sum(c - 1, j), up)
        for r in (r for d in range(8) for r in _span(_output(j, d), 8)):
            add("v_ldexp_f32", r, r, up)

    label("weights")
    ops += _scores(c, _value)
    ops.append(_GAP)
    ops += _row_ends()
    text(f"s_mov_b32 {over}, 0")
    for j in range(TILES):
        end, total = t[2], t[3]
        ops += _row_end(j)
        add("v_mov_b32", total, "0")
        for half in range(2):
            x = _score(c, j) + 8 * half
            ops += [_scale(x + e, j) for e in range(0, 8, 2)]
            for e in range(8):
                add("v_exp_f32", x + e, x + e, kind="exp")
                add("v_cmp_le_i32_e64", None, f"{16 * half + e}", end, to=m0)
                add("v_cndmask_b32_e64", x + e, "0", x + e, m0)
                add("v_add_f32", total, total, x + e)
            for e in range(4):
                to = _score(c, j) + 4 * half + e
                add("v_cvt_pk_f16_f32", to, x + 2 * e, x + 2 * e + 1)
        add("v_mov_b32", _chunk_sum(c, j), total)
        add("v_cmp_ge_f32_e64", None, total, _s("limit16"), to=m0)
        text(f"s_or_b32 {over}, {over}, {m0}")
    text(f"s_sub_u32 {_s('tries')}, {_s('tries')}, 1", f"s_cmp_eq_u32 {_s('tries')}, 0")
    go("done", "s_cbranch_scc1")
    text(f"s_cmp_lg_u32 {over}, 0")
    go("reference", "s_cbranch_scc1")
    label("done")
    ops += _add_sums(c)

    label("next")
    ops += [
        *_scores(c + 1),
        _GAP,
        *loop.begun(c),
        *_load_values(c),
        _LANDED,
        _GAP,
        _BANK0,
    ]
    text(f".Lt{c}_nothing:", f"s_mov_b32 {over}, 0")
    ops.append(_enter_round(banks, c))

    text("BANKS 0")
    text(f".Lt{c}_unseen:")
    for j in range(TILES):
        add("v_mov_b32", _sum(c, j), _sum(c - 1, j))
        for r in _span(_score(c, j), 8):
            add("v_mov_b32", r, "0")
    go("next")
    return ops


def _segment_start(loop: _Round, banks: int) -> list[_Op]:
    ops: list[_Op] = []
    t = _TEMP

    def add(name, dst, *src, **more) -> None:
        ops.append(_v(name, dst, *src, **more))

    def text(*lines) -> None:
        ops.append(_text(*lines))

    s1, wave, shape = _s("t1"), _s("wave"), 0x07510000
    text(".Lsegment:", "s_mov_b32 exec_lo, -1", _NORMAL_MODE)
    text("BANKS 0")
    add("v_mbcnt_lo_u32_b32", t[0], "-1", "0")
    add("v_mov_b32", t[1], "0")
    for i in range(0, 16, 4):
        mod = f"offset:{4 * i} scope:SCOPE_DEV"
        ops.append(_global("global_load_b128", i, [(t[1], 1), _s("segments")], mod))
    text("s_wait_loadcnt 0")
    for i in range(15):
        add("v_readfirstlane_b32", None, i, to=f"s{_SCALARS['q'][0] + i}")
    text(
        f"s_add_u32 {_s('segments', 0)}, {_s('segments', 0)}, {PIECE_BYTES}",
        f"s_addc_u32 {_s('segments', 1)}, {_s('segments', 1)}, 0",
        f"s_mov_b32 {_s('mover', 0)}, 1",
        f"s_mov_b32 {_s('shape', 0)}, {shape:#010x}",
        f"s_mov_b32 {_s('shape', 1)}, 0x00800000",
        f"s_mov_b32 {_s('shape', 3)}, 0x00800000",
        f"s_mov_b32 {_s('shape', 4)}, 32",
        f"s_lshr_b32 {_s('shape', 5)}, {_s('token')}, 1",
        f"s_mov_b64 {_s('shape', slice(6, 8))}, 0",
        f"s_mov_b32 {_s('entry', 1)}, 0",
        f"s_mov_b32 {_s('limit16')}, 0x47000000",
        f"s_mov_b32 {_s('identity', 0)}, 0x76543210",
        f"s_mov_b32 {_s('identity', 1)}, 0xfedcba98",
        f"s_mov_b32 {_s('over')}, 0",
        f"s_mov_b32 {_s('force')}, 0",
        f"s_mov_b32 {_s('round')}, {_s('r0')}",
        f"s_sub_u32 {_s('last')}, {_s('seq')}, 1",
        f"s_mul_i32 {s1}, {wave}, {2 * TILES}",
        f"s_add_u32 {_s('first_end')}, {_s('limit')}, {s1}",
        f"s_add_u32 {_s('last_end')}, {_s('first_end')}, {2 * TILES - 1}",
        f"s_min_u32 {_s('first_end')}, {_s('first_end')}, {_s('last')}",
        f"s_min_u32 {_s('last_end')}, {_s('last_end')}, {_s('last')}",
        f"s_add_u32 {_s('cut_round')}, {_s('first_end')}, 1",
        f"s_lshr_b32 {_s('cut_round')}, {_s('cut_round')}, 7",
        f"s_mul_i32 {_s('to')}, {wave}, {32 * _RAW}",
        f"s_add_u32 {_s('to')}, {_s('to')}, {_RAWS}",
        f"s_lshl_b32 {_s('to_sum')}, {_s('to')}, 1",
        f"s_add_u32 {_s('to_sum')}, {_s('to_sum')}, {_SET}",
        f"s_add_u32 {_s('to')}, {_s('to')}, {_SET}",
    )
    rows = [line for line in _next_rows() if line]
    text(*_sample_row(wave, "row"), f"s_sub_u32 {_s('row')}, {_s('row')}, 128")
    text(*rows, *_MOVE)
    text(
        f"s_lshl_b32 {_s('row')}, {_s('r0')}, 7",
        f"s_lshl_b32 {s1}, {wave}, 5",
        f"s_add_u32 {_s('row')}, {_s('row')}, {s1}",
        f"s_sub_u32 {_s('row')}, {_s('row')}, 128",
    )
    text(*rows, *_MOVE, *rows)

    text(f"s_mul_i32 {s1}, {wave}, {2 * TILES}")
    add("v_and_b32", t[1], "15", t[0])
    add("v_lshrrev_b32", t[2], "3", t[1])
    add("v_lshrrev_b32", t[3], "4", t[0])
    add("v_and_b32", t[1], "7", t[1])
    add("v_lshlrev_b32", t[1], "8", t[1])
    add("v_lshlrev_b32", t[3], "4", t[3])
    add("v_add_nc_u32", t[1], t[1], t[3])
    add("v_add_nc_u32", t[2], s1, t[2])
    for j in range(TILES):
        add("v_add_nc_u32", t[4], f"{2 * j}", t[2])
        for r in _span(_query(j, 0), 32):
            add("v_mov_b32", r, "0")
        add("v_mul_lo_u32", t[5], t[4], _s("qrow"))
        add("v_add_nc_u32", t[5], t[5], t[1])
        add("v_cmp_gt_u32_e64", None, _s("rows"), t[4], to=_s("m0"))
        text(f"s_mov_b32 exec_lo, {_s('m0')}")
        for i in range(8):
            src = [(t[5], 1), _s("q")]
            to = _query(j, 0) + 4 * i
            ops.append(_global("global_load_b128", to, src, f"offset:{32 * i}"))
        text("s_mov_b32 exec_lo, -1")
    text("s_wait_loadcnt 0")
    for r in _span(_query(0, 0), 32 * TILES):
        add("v_lshlrev_b32", t[1], "16", r)
        add("v_and_b32", t[2], "0xffff0000", r)
        for half in (t[1], t[2]):
            add("v_mul_f32", half, "0x42800000", half)
        add("v_cvt_pk_f16_f32", r, t[1], t[2])
    for j in range(TILES):
        for r in (
            _sum(0, j),
            _sum(1, j),
            *_span(_CHUNK_SUM[j], 2),
            *_span(_REFERENCE[j], 4),
            *(r for d in range(8) for r in _span(_output(j, d), 8)),
        ):
            add("v_mov_b32", r, "0")

    def address(row: int, base: int, *to: int, wide=16, own=0) -> None:
        add("v_and_b32", t[1], "15", t[0])
        add("v_lshrrev_b32", t[2], "4", t[0])
        add("v_mul_u32_u24", t[1], t[1], f"{row}")
        add("v_lshlrev_b32", t[2], f"{wide.bit_length() - 1}", t[2])
        place(base, own, to)

    def place(base: int, own: int, to: Iterable[int]) -> None:
        add("v_add_nc_u32", t[3], t[1], t[2])
        text(f"s_mul_i32 {s1}, {wave}, {own}", f"s_add_u32 {s1}, {s1}, {base}")
        for r in to:
            add("v_add_nc_u32", r, s1, t[3])

    address(_KEY, _KEYS, _KEY_AT)
    add("v_and_b32", t[1], "7", t[0])
    add("v_and_b32", t[2], "16", t[0])
    add("v_lshrrev_b32", t[2], "1", t[2])
    add("v_or_b32", t[1], t[1], t[2])
    add("v_mul_u32_u24", t[1], t[1], f"{_VALUE}")
    add("v_and_b32", t[2], "8", t[0])
    add("v_lshlrev_b32", t[2], "1", t[2])
    place(_VALUES + _SET, 0, (_VALUE_AT, _VALUE_AT2))
    address(_KEY, _KEYS, _KEY_TO, wide=32, own=32 * _KEY)
    address(_VALUE, _VALUES, _VALUE_TO, wide=32, own=32 * _VALUE)
    address(_RAW, _RAWS, _RAW_AT, own=32 * _RAW)

    here = (_KEY_TO, _VALUE_TO, _RAW_AT)
    for sample in (True, False):
        if sample:
            ops += [_other_set(at) for at in here]
        text("s_wait_tensorcnt 1")
        for first in range(0, 8 if sample else 16, 4):
            blocks = range(first, first + 4)
            ops += [_load_raw(block) for block in blocks]
            for block in blocks:
                ops += [*_widen(block), _store_wide(block, 0), _store_wide(block, 1)]
        ops.append(_LANDED)
        if sample:
            text(*_MOVE, *rows)
        ops += [_other_set(at) for at in here]
    ops += [_SIGNAL, _WAIT, *_first_reference()]
    ops += _load_keys(0)
    zeros = [*_span(_score(1, 0), 16 * TILES)]
    zeros += [r for d in range(8) for r in _span(_value(d), 8)]
    for r in zeros:
        add("v_mov_b32", r, "0")
    ops.append(_LANDED)
    ops += [op for m in range(_PHASE) for op in loop.front[m]]
    ops += [*_scores(0), _GAP, *loop.begun(3), _LANDED, _GAP, _BANK0]
    ops.append(_enter_round(banks, 3))
    return ops


def _segment_end() -> list[_Op]:
    ops: list[_Op] = []
    t, s1 = _TEMP, _s("t1")

    def add(name, dst, *src) -> None:
        ops.append(_v(name, dst, *src))

    def text(*lines) -> None:
        ops.append(_text(*lines))

    def store(name: str, at: int, src: int, count: int, offset: int) -> None:
        src = [(at, 1), (src, count), _s("part")]
        ops.append(_global(name, None, src, f"offset:{offset}"))

    tile = 4 * PART_FLOATS
    text(".Lsegment_end:", "s_wait_dscnt 0", _REST)
    ops.append(_GAP)
    text(_NORMAL_MODE, "s_barrier_wait -1", "s_wait_kmcnt 0")
    text("BANKS 0")
    add("v_mbcnt_lo_u32_b32", t[0], "-1", "0")
    add("v_lshlrev_b32", t[1], "4", t[0])
    add("v_lshlrev_b32", t[2], "3", t[0])
    text(
        f"s_mul_i32 {s1}, {_s('wave')}, {TILES * tile}",
        f"s_add_u32 {_s('part', 0)}, {_s('part', 0)}, {s1}",
        f"s_addc_u32 {_s('part', 1)}, {_s('part', 1)}, 0",
    )
    for j in range(TILES):
        for i in range(16):
            src = _output(j, i // 2) + 4 * (i % 2)
            store("global_store_b128", t[1], src, 4, j * tile + 512 * i)
    for j in range(TILES):
        add("v_mov_b32", t[3], _sum(3, j))
        add("v_permlanex16_b32", t[4], t[3], _s("identity", 0), _s("identity", 1))
        add("v_add_f32", t[3], t[3], t[4])
        add("v_sub_f32", t[4], "0", _REFERENCE[j])
        text("s_mov_b32 exec_lo, 0xffff")
        store("global_store_b64", t[2], t[3], 2, j * tile + 8192)
        text("s_mov_b32 exec_lo, -1")
    text(
        "s_wait_tensorcnt 0",
        "s_barrier_signal -1",
        "s_barrier_wait -1",
        f"s_cmp_lg_u32 {_s('more')}, 0",
        "s_cbranch_scc1 .Lsegment",
        "s_endpgm",
    )
    return ops


def loop_source(args: dict[str, int]) -> str:
    loop = _Round()
    writer = _Writer(expert=True)
    writer.write(loop.ops())
    banks = writer.banks
    body = writer.write(loop.ops())
    assert writer.banks == banks

    def outside(ops: list[_Op]) -> str:
        return _Writer().write(ops)

    load = [
        f"s_load_b{64 if name == 'block' else 32} {_s(name)}, {_s('args')}, {offset}"
        for name, offset in args.items()
    ]
    return "\n".join(
        [
            "s_set_vgpr_msb 0",
            *load,
            "s_wait_kmcnt 0",
            f"s_sub_u32 {_s('page')}, {_s('page')}, 1",
            outside(_segment_start(loop, writer.back[3])),
            ".p2align 6, , 32",
            ".Lround:",
            body,
            f"s_add_u32 {_s('round')}, {_s('round')}, 1",
            "s_branch .Lround",
            outside(_segment_end()),
            ".Lside_trips:",
            *(outside(_side_trip(c, loop, writer.back[c])) for c in range(4)),
        ]
    )
