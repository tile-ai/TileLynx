import ast
import copy
import unittest
import tempfile
from pathlib import Path

from tilelynx.source_analysis.control_flow import prepare
from tilelynx.instrumentation.unified import inject
from tilelynx.instrument import Unsupported
from tilelynx.protocols.unified import parse
from tilelynx.output_analysis.writebacks import Matcher
from tilelynx.runtime.point_bindings import resolve

SOURCE = """import tilelang.language as T
def build():
    @T.prim_func
    def main(C: T.Tensor((9,), 'int32')):
        with T.Kernel(3, threads=32) as bx:
            for k in T.serial(2):
                if bx != 1:
                    C[bx * 3 + k] = k
                else:
                    T.atomic_add(C[k], 1)
    return main
"""


def config():
    return dict(
        schema=3, source="kernel.py", points=[], writebacks=[dict(kernel="main", buffer="C")]
    )


def point():
    return dict(
        id="p",
        block="all",
        writeback={},
        grid=[2, 1, 1],
        threads=1,
        thread_extents=[1, 1, 1],
        budget=16,
        bound=True,
        dtype="int64",
        indices=[0],
        elements=1,
        shape=[1],
        scope="local",
        capacity=2,
        allowance=2,
        emitters=1,
        thread=None,
        reader=None,
        scopes=[],
        coordinate_count=0,
        ordinal_count=0,
    )


def packet(block, kind="E", visit=0, index=0, low=0):
    return f"TLDBG3|p|{kind}|{block}|0|0|0|0|0|{visit}|{index}|{low}|0|Z"


def matcher(events=None, incomplete=False, alias=False, dtype="int32"):
    target = dict(launch=0, compile=0, parameter=0, shape=[9], dtype=dtype, alias_group=0)
    p = dict(
        launch=0,
        compile=0,
        point="p",
        bound=True,
        target=dict(
            parameter_hint=0,
            discovery="complete",
            gaps=[],
            binding=dict(status="exact", parameter=0),
        ),
        coverage=dict(capture_integrity="truncated" if incomplete else "complete"),
    )
    row = dict(
        launch=0,
        compile=0,
        point="p",
        parameter=0,
        shape=[9],
        dtype="int32",
        memory_scope="global",
        active=True,
        kind="copy",
        origin=[6],
        extent=[4],
        stop=[10],
        in_bounds_region=[[6, 9]],
        source="kernel.py",
        line=8,
        block=[2, 0, 0],
        thread=0,
        visit=0,
        coordinates=[1],
        ordinals=[2],
        writer_kind="store",
    )
    return Matcher(
        dict(points=[p]),
        events if events is not None else [row],
        target,
        [target, target] if alias else [target],
    )


class WritebackTests(unittest.TestCase):
    def test_capture_limit_counts_discovered_writers_and_explicit_points(self):
        from tilelynx.source_analysis.writebacks import discover

        def writes(n):
            return SOURCE.split("            for k")[0] + "            C[bx] = bx\n" * n

        self.assertEqual(len(prepare(writes(8), config())), 8)
        self.assertEqual(len(discover(writes(9), config())), 9)
        with self.assertRaisesRegex(Unsupported, "9 points.*maximum is 8"):
            prepare(writes(9), config())
        ordinary = dict(id="value", buffer="C[0]", line=6, when="before", block=[0, 0, 0], loops=[])
        with self.assertRaisesRegex(Unsupported, "9 points.*maximum is 8"):
            prepare(writes(8), dict(config(), points=[ordinary]))

    def test_fp8_writer_and_output_must_have_equivalent_encodings(self):
        rows = [dict(matcher().events[0], dtype="float8_e4m3")]
        self.assertEqual(matcher(rows, dtype="float8_e4m3fn").match([8])["status"], "unique_cta")
        for other in ("float8_e5m2", "float8_e4m3fnuz"):
            self.assertEqual(matcher(rows, dtype=other).match([8])["status"], "incomplete")

    def test_only_omitted_or_empty_list_means_no_ordinary_points(self):
        request = config()
        expected = prepare(SOURCE, request)
        del request["points"]
        self.assertEqual(prepare(SOURCE, request), expected)
        for invalid in (None, {}, "", False):
            with self.assertRaises(Unsupported):
                prepare(SOURCE, dict(request, points=invalid))

    def test_discovery_nested_control_flow_preserved(self):
        ps = prepare(SOURCE, config())
        self.assertEqual(len(ps), 2)
        self.assertTrue(all(p["writeback"]["discovery"] == "complete" for p in ps))
        self.assertEqual([p["access_spec"]["operation"] for p in ps], ["write", "read_write"])
        text = inject(SOURCE, ps)
        self.assertEqual(text.count("if bx != 1"), 1)
        self.assertEqual(text.count("T.atomic_add(C[k], 1)"), 1)
        tree = ast.parse(text)
        branch = next(n for n in ast.walk(tree) if isinstance(n, ast.If))
        for arm, body in ((1, branch.body), (0, branch.orelse)):
            witness = body[0].value
            self.assertTrue(witness.func.id.endswith("_branch_arm"))
            self.assertEqual(ast.literal_eval(witness.args[0]), [p["id"] for p in ps])
            self.assertEqual(ast.literal_eval(witness.args[1]), 7)
            self.assertEqual(ast.literal_eval(witness.args[2]), arm)
            self.assertIn("_observe_access", ast.unparse(body[1]))
        self.assertNotIn("_branch_arm(", inject(SOURCE, ps, enabled=False))

    def test_unobserved_calls_cannot_claim_complete_discovery(self):
        for statement in (
            "if T.atomic_add(C[0], 1, return_prev=True) == 0:\n                C[1] = 2",
            "T.copy(A, C[0], **kw)",
            "T.copy(*(A, C))",
            "T.atomic_add(C[0], **kw)",
            "T.copy(**kw)",
            "T.atomic_add(*args)",
        ):
            with self.subTest(statement=statement):
                source = (
                    SOURCE.split("            for k")[0]
                    + "            C[0] = 1\n            "
                    + statement
                    + "\n"
                )
                points = prepare(source, config())
                self.assertTrue(points)
                for p in points:
                    self.assertEqual(p["writeback"]["discovery"], "incomplete")
                    self.assertIn(7, [g["line"] for g in p["writeback"]["gaps"]])

    def test_inventory_distinguishes_reads_and_explicit_keyword_writes(self):
        source = SOURCE.split("            for k")[0] + (
            "            T.copy(dst=C, src=A)\n"
            "            T.copy(src=C, dst=A)\n"
            "            T.atomic_add(value=1, dst=C[0])\n"
            "            C[1] += C[2]\n"
        )
        points = prepare(source, config())
        self.assertEqual([p["line"] for p in points], [6, 8, 9])
        self.assertTrue(all(p["writeback"]["discovery"] == "complete" for p in points))

    def test_extracted_buffer_handles_leave_a_gap(self):
        for alias in ("C[0].buffer", "load.buffer"):
            for write in ("p[0] = 2", "T.atomic_add(p[0], 1)"):
                with self.subTest(alias=alias, write=write):
                    source = SOURCE.split("            for k")[0] + (
                        "            if bx == 0:\n                C[0] = 1\n"
                        "            load = C[0]\n"
                        f"            p = {alias}\n"
                        f"            if bx == 1:\n                {write}\n"
                    )
                    (point,) = prepare(source, config())
                    self.assertEqual(point["writeback"]["discovery"], "incomplete")
                    self.assertIn(9, [g["line"] for g in point["writeback"]["gaps"]])

    def test_branch_witness_requires_only_opposite_arm(self):
        from tilelynx.runtime.writebacks import excluded_branch

        for arm in (0, 1):
            for mask in (0, 1, 2, 3):
                with self.subTest(arm=arm, mask=mask):
                    site = dict(
                        bound=False,
                        scopes=[dict(kind="branch", line=7, arm=arm)],
                        writeback={"binding": {"frontend_branch_arms": {"7": mask}}},
                    )
                    expected = (
                        dict(line=7, built_arm=1 - arm, point_arm=arm)
                        if mask == 1 << (1 - arm)
                        else None
                    )
                    self.assertEqual(excluded_branch(site), expected)
                    self.assertIsNone(excluded_branch(dict(site, bound=True)))
        site["writeback"]["binding"] = {}
        self.assertIsNone(excluded_branch(site))

    def test_branch_observations_are_per_build_and_accumulate_both_arms(self):
        from unittest.mock import patch
        from tilelynx import capture_state
        from tilelynx.runtime.builds import branch_arm, building, session

        class Function:
            def with_attr(self, name, value):
                return self

        def frontend(function):
            capture_state._active["p"]["root_built"] = True
            for arm in function():
                branch_arm(["p"], 7, arm)
            return Function()

        with patch.object(capture_state, "buffer_bindings", return_value={}):
            with session([dict(id="p")], True) as registry:
                for arms in ((1,), (0,), (1, 0)):
                    building(frontend, ["p"])(lambda: arms)
        self.assertEqual(
            [build[0]["frontend_branch_arms"] for build in registry["builds"].values()],
            [{"7": 2}, {"7": 1}, {"7": 3}],
        )
        self.assertIsNone(capture_state._active)

    def test_exclusion_preserves_incomplete_evidence(self):
        m = matcher()
        active = copy.deepcopy(m.points[0])
        active["target"]["target"] = 0
        inactive = copy.deepcopy(active)
        inactive.update(
            point="sibling",
            bound=False,
            excluded_branch={"line": 7, "point_arm": 0, "built_arm": 1},
        )
        inactive["target"]["binding"] = {"status": "unresolved", "parameter": None}

        def check(points, events=None, catalog=None):
            return Matcher(
                {"points": points},
                m.events if events is None else events,
                m.target,
                [m.target] if catalog is None else catalog,
            ).match([8])["coverage"]

        self.assertEqual(check([active, inactive]), "complete")
        self.assertEqual(check([inactive]), "incomplete")
        self.assertEqual(check([active, inactive], catalog=[m.target, m.target]), "incomplete")
        self.assertEqual(
            check([active, inactive], events=m.events + [dict(m.events[0], point="sibling")]),
            "incomplete",
        )
        for change in (
            "legacy",
            "truncated",
            "unknown_call",
            "unresolved_sibling",
            "other_compile",
            "other_target",
        ):
            with self.subTest(change=change):
                a, b = copy.deepcopy([active, inactive])
                if change == "legacy":
                    b.pop("excluded_branch")
                if change == "truncated":
                    b["coverage"]["capture_integrity"] = "truncated"
                if change == "unknown_call":
                    b["target"].update(
                        discovery="incomplete", gaps=[dict(line=9, reason="unknown call")]
                    )
                if change == "unresolved_sibling":
                    a["target"]["binding"]["status"] = "unresolved"
                if change == "other_compile":
                    a["compile"] = 1
                if change == "other_target":
                    a["target"]["target"] = 1
                self.assertEqual(check([a, b]), "incomplete")

    def test_branch_exclusion_is_derived_from_compile_bindings(self):
        from tilelynx.runtime.writebacks import derive, verify_static

        planned = prepare(SOURCE, config())
        site = copy.deepcopy(planned[0])
        site.update(bound=False)
        site["writeback"]["binding"] = dict(
            status="unresolved", parameter=None, frontend_branch_arms={"7": 1}
        )
        verify_static([site], planned)
        summary, events = derive(
            [],
            [dict(launch=0, compile=0, points=[site])],
            {"0": {site["id"]: dict(capture_integrity="complete")}},
        )
        self.assertEqual(
            summary["points"][0]["excluded_branch"], dict(line=7, built_arm=0, point_arm=1)
        )
        self.assertEqual(events, [])

    def test_gaps_cover_alias_before_kernel_closure_and_unknown_call(self):
        additions = [
            "alias = C",
            "C = alias",
            "helper()",
            "T.fill(C, 0)",
            "def inner():\n            C[0] = 1",
        ]
        for addition in additions:
            with self.subTest(addition=addition):
                s = SOURCE.replace(
                    "        with T.Kernel", "        " + addition + "\n        with T.Kernel"
                )
                self.assertTrue(all(p["writeback"]["gaps"] for p in prepare(s, config())))

    def test_same_name_functions_and_no_supported_write(self):
        with self.assertRaisesRegex(Unsupported, "exactly one"):
            prepare(SOURCE + "\ndef main(): pass\n", config())
        with self.assertRaisesRegex(Unsupported, "no supported writeback"):
            prepare(
                SOURCE.replace("C[bx * 3 + k] = k", "v = C[k]").replace(
                    "T.atomic_add(C[k], 1)", "v = C[k]"
                ),
                config(),
            )

    def test_keyword_copy_target_is_not_an_escape(self):
        for target in ("C", "C[0:9]"):
            s = SOURCE.replace("C[bx * 3 + k] = k", f"T.copy(src=A, dst={target})")
            self.assertTrue(
                all(p["writeback"]["discovery"] == "complete" for p in prepare(s, config()))
            )

    def test_all_blocks_not_public_value_selector(self):
        c = config()
        c.pop("writebacks")
        c["points"] = [dict(id="p", line=8, buffer="C", when="before", block="all", loops=[])]
        with self.assertRaisesRegex(Unsupported, "block requires"):
            prepare(SOURCE, c)

    def test_whole_grid_keys_do_not_collide_and_zero_visits(self):
        lines = [
            packet(0, "D", low=3),
            packet(1, "D", low=5),
            packet(0, visit=1, index=1),
            packet(1, visit=1, index=1),
        ]
        rows, coverage = parse("\n".join(reversed(lines)), [point()])
        self.assertEqual([(r["block"], r["bits"]) for r in rows], [([0, 0, 0], 3), ([1, 0, 0], 5)])
        self.assertEqual(coverage["p"]["capture_integrity"], "complete")
        self.assertEqual(
            parse(packet(0) + "\n" + packet(1), [point()])[1]["p"]["point_execution"],
            "no_selected_visit",
        )

    def test_missing_end_duplicate_bad_block_and_total_budget(self):
        for log in [
            packet(0),
            packet(0) + "\n" + packet(0) + "\n" + packet(1),
            packet(0) + "\n" + packet(2),
        ]:
            with self.assertRaises(ValueError):
                parse(log, [point()])
        p = point()
        p["budget"] = 2
        with self.assertRaisesRegex(ValueError, "budget exceeded"):
            parse("\n".join([packet(0), packet(1), packet(0)]), [p])

    def test_truncation_complete_tuple_and_runtime_budget(self):
        p = point()
        p["capacity"] = 1
        rows, states = parse(
            "\n".join([packet(0, "D"), packet(0, visit=2, index=1), packet(1)]), [p]
        )
        self.assertEqual(states["p"]["capture_integrity"], "truncated")
        p = point()
        p["grid"] = [100, 1, 1]
        with self.assertRaisesRegex(ValueError, "budget"):
            resolve([p], {})

    def test_tail_unique_multiple_atomic_and_no_writer(self):
        m = matcher()
        self.assertEqual(m.match([8])["status"], "unique_cta")
        self.assertEqual(m.match([9])["status"], "no_observed_writer")
        rows = m.events + [dict(m.events[0], block=[1, 0, 0])]
        self.assertEqual(matcher(rows).match([8])["status"], "multiple_ctas")
        rows[0] = dict(rows[0], writer_kind="atomic", kind="atomic")
        self.assertEqual(matcher(rows).match([8])["status"], "atomic_contributors")
        self.assertEqual(matcher(rows, incomplete=True).match([8])["status"], "incomplete")

    def test_partial_alias_and_cross_launch_never_unique(self):
        for m in [matcher(incomplete=True), matcher(alias=True)]:
            self.assertEqual(m.match([8])["status"], "incomplete")
        rows = [dict(matcher().events[0], launch=1)]
        self.assertEqual(matcher(rows).match([8])["status"], "no_observed_writer")

    def test_inactive_and_coordinate_mismatch(self):
        m = matcher([dict(matcher().events[0], shape=[10])])
        self.assertEqual(m.match([8])["status"], "incomplete")
        self.assertEqual(m.match([8])["candidates"], [])

    def test_sidecars_cannot_opt_an_old_capture_into_attribution(self):
        from tilelynx.output_analysis.writebacks import load

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "writebacks.json").write_text('{"points": [{"forged": true}]}')
            self.assertIsNone(load(path, {}, []))

    def test_coordinate_mapping_stride_and_relative_offset(self):
        m = matcher()
        target = dict(m.target, stride=[1], storage_offset=10)
        p = m.points[0]
        row = dict(m.events[0], stride=[1], elem_offset=0)
        self.assertEqual(
            Matcher(dict(points=[p]), [row], target, [target]).match([8])["status"], "unique_cta"
        )
        for invalid in [dict(row, stride=[2]), dict(row, elem_offset=1)]:
            result = Matcher(dict(points=[p]), [invalid], target, [target]).match([8])
            self.assertEqual(result["status"], "incomplete")
            self.assertEqual(result["candidates"], [])

    def test_compiled_static_fields_cannot_change(self):
        from tilelynx.runtime.writebacks import verify_static

        planned = prepare(SOURCE, config())
        for key, value in [
            ("line", 999),
            ("source_path", "else.py"),
            ("block", [0, 0, 0]),
            ("access_spec", {}),
            ("scopes", []),
        ]:
            mutated = copy.deepcopy(planned)
            mutated[0][key] = value
            with self.assertRaisesRegex(ValueError, "source field differs"):
                verify_static(mutated, planned)

    def test_internal_overlap_is_not_a_unique_logical_owner(self):
        from tilelynx.output_analysis.writebacks import nonoverlapping

        for shape, strides in [([9], [0]), ([2, 2], [1, 1])]:
            self.assertFalse(nonoverlapping(shape, strides))
        for shape, strides in [([2, 3], [1, 2]), ([2, 3], [5, 1]), ([1, 9], [0, 1])]:
            self.assertTrue(nonoverlapping(shape, strides))
        m = matcher()
        target = dict(m.target, stride=[0])
        row = dict(m.events[0], stride=[0])
        self.assertEqual(
            Matcher(dict(points=m.points), [row], target, [target]).match([8])["status"],
            "incomplete",
        )

    def test_symbolic_geometry_preserves_expression_and_checks_binding(self):
        from types import SimpleNamespace
        from tilelynx.frontend.geometry import block_extents

        class Var:
            def same_as(self, other):
                return self is other

        var, expr = Var(), object()

        class Frame:
            def get_block_bindings(self):
                return [var]

            def get_block_extent(self, i):
                raise TypeError("symbolic int")

        frame = Frame()
        frame.frames = [SimpleNamespace(vars=[var], doms=[SimpleNamespace(min=0, extent=expr)])]
        self.assertEqual(block_extents(frame), [expr, 1, 1])
        frame.frames[0].vars = [Var()]
        with self.assertRaisesRegex(ValueError, "symbolic frontend"):
            block_extents(frame)

    def test_inactive_point_has_no_access_metadata(self):
        from tilelynx.runtime.writebacks import derive

        p = prepare(SOURCE, config())[0]
        p.update(bound=False)
        p["writeback"]["binding"] = dict(status="unresolved", parameter=None)
        summary, events = derive(
            [],
            [dict(launch=0, compile=0, points=[p])],
            {"0": {p["id"]: dict(capture_integrity="complete")}},
        )
        self.assertIsNone(summary["points"][0]["access"])
        self.assertEqual(events, [])
        m = matcher()
        summary["points"][0]["target"]["parameter_hint"] = 0
        self.assertEqual(
            Matcher(summary, [], m.target, [m.target]).match([8])["status"], "incomplete"
        )


if __name__ == "__main__":
    unittest.main()
