"""Frontend helpers used only while constructing the private replay kernel."""

from contextvars import ContextVar

from ..emitters.thread_domains import predicate as source_thread
from ..emitters.unified import geometry
from ..frontend.access import operands, region
from ..frontend.geometry import block_extents
from ..runtime.parameters import expression, evaluate
from ..runtime.writebacks import bind

session = ContextVar("targeted_session")


def register(original, decorator):
    def build(fn):
        replay = session.get()
        build_id = (
            original.attrs["tldbg_build_id"]
            if original.attrs and "tldbg_build_id" in original.attrs
            else None
        )
        if build_id is None or int(build_id) != replay.build_id:
            return None
        if replay.private is not None:
            raise ValueError("duplicate private replay build")
        replay.public = original
        replay.private = decorator(fn)
        points = replay.plan["points"]
        bind(points, replay.buffers, replay.private)
        for point in points:
            if point["writeback"]["binding"] != dict(
                status="exact", parameter=replay.plan["parameter"]
            ):
                raise ValueError("unresolved or inactive writeback destination")
        return replay.private

    return build


def counter():
    import tilelang.language as T

    @T.macro
    def init():
        visits = T.alloc_local((1,), "int64")
        visits[0] = T.int64(0)
        return visits

    return init()


def _resolve(value):
    if type(value) is int:
        return value
    return evaluate(expression(value), session.get().symbols)


def begin(control):
    import tilelang.language as T

    replay = session.get()
    frame, dims, xyz, tid, block = geometry()
    grid = [_resolve(n) for n in block_extents(frame)]
    replay.domain = dict(grid=grid, threads=[int(n) for n in dims])
    token = replay.token
    first = source_thread(xyz, dims)
    for v in (*block, tid):
        first = T.And(first, v == 0)

    @T.macro
    def enter():
        if first:
            control[0] = T.int64(token)

    enter()


def uniform(values, blocks):
    """Only accept expressions built from constants and CTA indices."""
    from tvm import tirx

    for value in values:
        if type(value) in (bool, int):
            continue
        unsafe = []

        def check(n):
            if isinstance(n, tirx.Var):
                if not any(n.same_as(b) for b in blocks if isinstance(b, tirx.Var)):
                    unsafe.append(n)
            elif not isinstance(
                n,
                (
                    tirx.IntImm,
                    tirx.Cast,
                    tirx.Add,
                    tirx.Sub,
                    tirx.Mul,
                    tirx.FloorDiv,
                    tirx.FloorMod,
                ),
            ):
                unsafe.append(n)

        tirx.stmt_functor.post_order_visit(value, check)
        if unsafe:
            return False
    return True


def observe(control, records, visits, index, selected, other, predicate, *loops):
    import tilelang.language as T

    replay = session.get()
    plan = replay.plan
    point = plan["points"][index]
    pid = point["id"]
    if pid in replay.buffers:
        raise ValueError("repeated construction of a writeback site")
    metadata, values = operands(selected, other, predicate, point["access_spec"])
    rank = metadata["rank"]
    if rank != len(plan["query"]) or metadata["memory_scope"] != "global":
        raise ValueError("writeback is outside the target coordinate space")
    replay.buffers[pid] = region(selected)[0]
    shape = [_resolve(v) for v in values[1 + 2 * rank : 1 + 3 * rank]]
    strides = [_resolve(v) for v in values[1 + 3 * rank : -1]]
    origin = values[1 : 1 + rank]
    extent = [_resolve(v) for v in values[1 + rank : 1 + 2 * rank]]
    if any(x <= 0 or x >= 2**63 for x in extent):
        raise ValueError("invalid or unbounded write extent")
    frame, dims, xyz, tid, block = geometry()
    representative = (
        metadata["kind"] == "copy"
        and not point["scopes"]
        and uniform(values[: 1 + rank], frame.get_block_bindings())
    )
    replay.sites[pid] = dict(
        shape=shape,
        stride=strides,
        offset=_resolve(values[-1]),
        extent=extent,
        representative=representative,
    )
    condition = T.And(source_thread(xyz, dims), predicate)
    if representative:
        condition = T.And(condition, tid == 0)
    # Equivalent to start <= q < start + size, without signed end overflow.
    for q, start, size in zip(plan["query"], origin, extent):
        v = T.cast(start, "int64")
        condition = T.And(condition, T.And(v <= T.int64(q), v > T.int64(q - size)))
    cap = plan["capacity"]
    fields = [index, *block, *xyz, visits[0], *origin, *extent, *loops]

    def save(slot):
        for i, v in enumerate(fields, 1):

            @T.macro
            def field():
                records[slot[0], i] = T.cast(v, "int64")

            field()

    @T.macro
    def record():
        if condition:
            slot = T.alloc_local((1,), "int64")
            slot[0] = T.atomic_add(control[1], T.int64(1), return_prev=True)
            if (slot[0] >= 0) & (slot[0] < cap):
                save(slot)
                records[slot[0], 0] = 1
            else:
                T.atomic_max(control[2], T.int64(1))
        visits[0] = visits[0] + 1

    record()
