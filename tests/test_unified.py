import ast
import unittest

from tilelynx.source_analysis.control_flow import prepare
from tilelynx.instrumentation.unified import inject
from tilelynx.protocols.unified import parse


SOURCE = """import tilelang.language as T
def build():
    @T.prim_func
    def main(x: T.Tensor((32,), "int32")):
        with T.Kernel(1, threads=32):
            for k in T.serial(2, 8, step=2):
                v = k + 1
    return main
"""


def configuration(source=SOURCE):
    return dict(
        schema=3,
        source="kernel.py",
        points=[
            dict(
                id="p",
                line=next(i for i, line in enumerate(source.splitlines(), 1) if "v =" in line),
                when="after",
                buffer="v",
                block=[0, 0, 0],
                loops=[],
            )
        ],
    )


def contract():
    p = prepare(SOURCE, configuration())[0]
    p.update(
        bound=True,
        thread_extents=[2, 1, 1],
        threads=2,
        dtype="int64",
        indices=[0, 1],
        elements=2,
        shape=[2],
        scope="local",
        capacity=3,
        reader=None,
    )
    return p


def packet(kind, tid=0, visit=0, index=0, bits=0, coords=(), ordinals=()):
    words = []
    for coordinate in (*coords, *ordinals):
        bits64 = coordinate % 2**64
        words += [bits64 & 0xFFFFFFFF, bits64 >> 32]
    return "|".join(
        map(
            str,
            (
                "TLDBG3",
                "p",
                kind,
                0,
                0,
                0,
                tid,
                0,
                0,
                visit,
                index,
                bits & 0xFFFFFFFF,
                bits >> 32,
                *words,
                "Z",
            ),
        )
    )


def log(count=2):
    return [
        packet("D", 0, v, i, 9007199254740993 + i, [2 + v * 2], [v + 1])
        for v in range(min(count, 3))
        for i in range(2)
    ] + [packet("E", 0, count, min(count, 3)), packet("E", 1)]


class UnifiedTests(unittest.TestCase):
    def test_region_checks_largest_selected_index_before_packet_narrowing(self):
        from tilelynx.emitters.unified import region_indices
        from tilelynx.runtime.point_bindings import resolve

        shape = [65537, 65536]
        self.assertEqual(region_indices(shape, [[65535, 65537, 2], [65535, 65536, 1]]), [2**32 - 1])
        region = [[65536, 65537, 1], [0, 1, 1]]
        with self.assertRaisesRegex(ValueError, "4294967296.*uint32"):
            region_indices(shape, region)
        p = dict(
            contract(),
            grid=[1, 1, 1],
            budget=256,
            region=region,
            shape=[65537, dict(var="n", dtype="int64")],
            allowance=64,
            emitters=1,
        )
        self.assertEqual(resolve([p], {"n": 2})[0]["indices"], [131072])
        with self.assertRaisesRegex(ValueError, "4294967296.*uint32"):
            resolve([p], {"n": 65536})

    def test_cluster_launch_preserves_cta_observation(self):
        source = SOURCE.replace(
            "T.Kernel(1, threads=32)", "T.ClusterKernel(2, cluster_dims=2, threads=32)"
        )
        points = prepare(source, configuration(source))
        text = inject(source, points)
        self.assertIn("T.ClusterKernel(2, cluster_dims=2, threads=32, prelude=", text)
        self.assertIn("_building(T.prim_func", text)

    def test_keyword_loop_and_original_evaluation_once(self):
        source = SOURCE.replace("T.serial(2, 8, step=2)", "T.serial(start(), stop(), step=step())")
        points = prepare(source, configuration(source))
        text = inject(source, points)
        for call in ("start()", "stop()", "step()"):
            self.assertEqual(text.count(call), 1)
        self.assertIn("_kw0", points[0]["scopes"][0]["ordinal"])
        ast.parse(text)

    def test_unordered_exact_roundtrip(self):
        rows, coverage = parse("\n".join(reversed(log())), [contract()])
        self.assertEqual(rows[0]["bits"], 9007199254740993)
        self.assertEqual(coverage["p"]["capture_integrity"], "complete")

    def test_zero_attempts_are_legitimate(self):
        _, coverage = parse("\n".join(log(0)), [contract()])
        self.assertEqual(coverage["p"]["point_execution"], "no_selected_visit")

    def test_budget_truncation_distinct_from_missing_data(self):
        rows, coverage = parse("\n".join(log(7)), [contract()])
        self.assertEqual(len(rows), 6)
        self.assertEqual(coverage["p"]["capture_integrity"], "truncated")
        with self.assertRaisesRegex(ValueError, "missing/unexpected"):
            parse("\n".join(log(7)[:4] + log(7)[5:]), [contract()])

    def test_missing_entire_thread_or_visit_fails(self):
        rows = log()
        for changed in (
            [r for r in rows if r != packet("E", 1)],
            [r for r in rows if not ("|D|" in r and "|4|0|2|0|Z" in r)],
        ):
            with self.assertRaises(ValueError):
                parse("\n".join(changed), [contract()])

    def test_duplicate_truncated_and_bad_counter(self):
        rows = log()
        for changed in (
            rows + [rows[0]],
            rows[:-1] + [rows[-1][:-2]],
            rows[:-2] + [packet("E", 0, 3, 3), packet("E", 1)],
        ):
            with self.assertRaises(ValueError):
                parse("\n".join(changed), [contract()])
