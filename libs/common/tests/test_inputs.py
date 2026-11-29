import unittest

from fasopulse_common import InputVersion, build_input, build_inputs, index_by_id, normalize_text

from .fixtures import POST_FLAT, POST_NESTED, flat_comments, nested_comments


class InputsTests(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize_text("  a\n b\t c  "), "a b c")

    def test_v1(self):
        inp = build_input(POST_NESTED, nested_comments()[2], "v1")
        self.assertIs(inp.version, InputVersion.V1)
        self.assertEqual(inp.context(), "Titre synthétique A")
        self.assertEqual(inp.target, "Réponse niveau un")
        self.assertFalse(inp.has_parent)

    def test_v2_with_parent(self):
        comments = nested_comments()
        inp = build_input(POST_NESTED, comments[2], InputVersion.V2, index_by_id(comments))
        self.assertTrue(inp.has_parent)
        self.assertEqual(inp.context_parts, ("Titre synthétique A", "Commentaire racine un"))
        self.assertEqual(inp.context(sep=" </s> "), "Titre synthétique A </s> Commentaire racine un")

    def test_v2_root(self):
        inp = build_input(POST_NESTED, nested_comments()[1], "v2")
        self.assertFalse(inp.has_parent)

    def test_v2_requires_index(self):
        with self.assertRaisesRegex(ValueError, "parent introuvable"):
            build_input(POST_NESTED, nested_comments()[2], "v2")

    def test_v2_refused_on_flat(self):
        with self.assertRaisesRegex(ValueError, "filiation perdue"):
            build_inputs(POST_FLAT, flat_comments(), "v2")
        self.assertEqual(len(build_inputs(POST_FLAT, flat_comments(), "v1")), 3)

    def test_wrong_post(self):
        with self.assertRaises(ValueError):
            build_input(POST_FLAT, nested_comments()[0], "v1")

    def test_build_inputs_order(self):
        inputs = build_inputs(POST_NESTED, nested_comments(), "v2")
        self.assertEqual([i.has_parent for i in inputs], [True, False, True, False])


if __name__ == "__main__":
    unittest.main()
