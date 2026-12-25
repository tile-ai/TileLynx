"""Tests with actual TIR identities; run in the TileLang compatibility environments."""

import unittest

try:
    import tilelang
    import tvm
    from tvm import tirx
except ImportError:
    tilelang = None

from tilelynx.compiler_analysis.capture import _same_buffer
from tilelynx.compiler_analysis.expressions import encode, evaluate


@unittest.skipIf(tilelang is None, "requires TileLang")
class LayoutContractTests(unittest.TestCase):
    def test_same_name_is_not_identity_and_changed_view_is_not_identity(self):
        a = tirx.decl_buffer((4, 8), "float32", name="same", scope="shared")
        b = tirx.decl_buffer((4, 8), "float32", name="same", scope="shared")
        reshaped = tirx.decl_buffer((8, 4), "float32", name="same", data=a.data)
        alias = tirx.decl_buffer((4, 8), "float32", name="alias", data=a.data)
        offset = tirx.decl_buffer((4, 8), "float32", data=a.data, elem_offset=1)
        self.assertFalse(_same_buffer(a, b))
        self.assertFalse(_same_buffer(a, reshaped))
        self.assertFalse(_same_buffer(a, offset))
        self.assertTrue(_same_buffer(a, alias))

    def test_codec_matches_native_mapping_for_padding_and_swizzle(self):
        from tilelang.layout import Layout

        for layout in (
            Layout((8, 16), lambda i, j: (i, j + i)),
            Layout((8, 16), lambda i, j: (i, j ^ (i % 4))),
        ):
            variables = [getattr(v, "var", v) for v in layout.get_forward_vars()]
            encoded = [encode(v, variables) for v in layout.get_forward_index()]
            for i in range(8):
                for j in range(16):
                    actual = [
                        int(tvm.arith.Analyzer().simplify(v))
                        for v in layout.map_forward_index([i, j])
                    ]
                    self.assertEqual(actual, [evaluate(v, [i, j]) for v in encoded])
        with self.assertRaises(ValueError):
            encode(tirx.Var("unbound", "int32"), [])


if __name__ == "__main__":
    unittest.main()
