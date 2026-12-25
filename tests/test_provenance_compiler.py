"""Actual TVM metadata and final-IR checks in supported TileLang environments."""

import tempfile
import unittest
from pathlib import Path

import tilelang
from tilelang import tvm
from tilelynx.compiler_analysis.provenance.regions import tir
from tilelynx.compiler_analysis.provenance.frontend import operation, identity
from tilelynx.compiler_analysis.provenance.device import analyze
from tilelynx.compiler_analysis.provenance.capture import capture
from tilelynx.compiler_analysis.provenance.names import tag_buffers, erase_names


class ProvenanceCompilerTests(unittest.TestCase):
    def test_source_metadata_preserves_call_annotations(self):
        call = tir.call_extern("int32", "sentinel", 1)
        tagged = operation(call, "s" + "1" * 20)
        self.assertEqual(identity(tagged), "s" + "1" * 20)
        self.assertTrue(tvm.ir.structural_equal(call.args, tagged.args))
        self.assertEqual(call.op, tagged.op)
        self.assertEqual(operation(None, "unused"), None)

    def test_names_roundtrip_keeps_external_binding_identity(self):
        b = tir.decl_buffer((4,), "float32", name="x")
        f = tir.PrimFunc([], tir.BufferStore(b, tir.FloatImm("float32", 1), [0]))
        packed = tvm.runtime.convert([tvm.IRModule({"f": f}), b])
        tagged, _ = tag_buffers(packed)
        stores = []
        tir.stmt_functor.post_order_visit(
            tagged[0]["f"].body,
            lambda n: stores.append(n) if isinstance(n, tir.BufferStore) else None,
        )
        self.assertTrue(stores[0].buffer.same_as(tagged[1]))
        self.assertTrue(tvm.ir.structural_equal(erase_names(tagged), packed, map_free_vars=True))

    def test_equal_names_are_not_same_storage_and_shared_pairs_stay_ambiguous(self):
        a = tir.decl_buffer((4,), "float32", name="same")
        other = tir.decl_buffer((4,), "float32", name="same")
        x = tir.decl_buffer((4,), "float32", name="x")
        store = tir.BufferStore(x, tir.BufferLoad(a, [0]), [0])
        mod = tvm.IRModule({"f": tir.PrimFunc([], store)})
        wrong = [dict(source_id="wrong", source=other.data, destination=x.data)]
        self.assertEqual(analyze(mod, wrong)["related"], [])
        copies = [dict(source_id=s, source=a.data, destination=x.data) for s in ("first", "second")]
        self.assertEqual(analyze(mod, copies)["related"][0]["source_ids"], ["first", "second"])

    def test_hook_exception_restores_both_factories(self):
        originals = {n: getattr(tilelang.transform, n) for n in ("LayoutInference", "LowerTileOp")}
        f = tir.PrimFunc([], tir.Evaluate(0))
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(RuntimeError, "sentinel"):
                with capture(Path(temp) / "ir", f, [], [], True):
                    raise RuntimeError("sentinel")
        for name, original in originals.items():
            self.assertIs(getattr(tilelang.transform, name), original)

    def test_print_slice_retains_conditional_writer_alternatives(self):
        a = tir.decl_buffer((4,), "float32", name="a")
        b = tir.decl_buffer((4,), "float32", name="b")
        x = tir.decl_buffer((4,), "float32", name="x")
        condition = tir.Var("condition", "bool")
        branch = tir.IfThenElse(
            condition, tir.BufferStore(x, a[0], [0]), tir.BufferStore(x, b[0], [0])
        )
        output = tir.Evaluate(
            tir.call_extern("int32", "printf", "TLDBG3|p|D|", *([0] * 8), x[0], 0)
        )
        mod = tvm.IRModule({"f": tir.PrimFunc([], tir.SeqStmt([branch, output]))})
        observations = analyze(mod)["observations"]
        self.assertEqual(len(observations), 1)
        chains = observations[0]["chains"]
        self.assertEqual(len(chains), 2)
        self.assertEqual({c["producers"][0]["context"][0]["arm"] for c in chains}, {"then", "else"})


if __name__ == "__main__":
    unittest.main()
