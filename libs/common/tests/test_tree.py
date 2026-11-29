import unittest
from dataclasses import replace

from fasopulse_common import Comment, ThreadError, children_of, compute_depths, group_by_post, index_by_id, validate_thread

from .fixtures import POST_FLAT, POST_NESTED, flat_comments, nested_comments


class ComputeDepthsTests(unittest.TestCase):
    def test_depths_any_order(self):
        result = compute_depths(nested_comments(with_depth=False))
        self.assertEqual([c.comment_id for c in result], [c.comment_id for c in nested_comments()])
        self.assertEqual({c.comment_id: c.depth for c in result},
                         {"lefaso:1:1": 0, "lefaso:1:2": 1, "lefaso:1:3": 2, "lefaso:1:4": 0})
        validate_thread(POST_NESTED, result)

    def test_missing_parent(self):
        with self.assertRaisesRegex(ThreadError, "absent"):
            compute_depths([Comment("a", "p", "x", parent_id="z")])

    def test_cycle(self):
        comments = [Comment("a", "p", "x", parent_id="b"), Comment("b", "p", "x", parent_id="a")]
        with self.assertRaisesRegex(ThreadError, "cycle"):
            compute_depths(comments)

    def test_duplicate_ids(self):
        with self.assertRaisesRegex(ThreadError, "double"):
            index_by_id([Comment("a", "p", "x"), Comment("a", "p", "y")])


class ValidateThreadTests(unittest.TestCase):
    def test_nested_ok(self):
        validate_thread(POST_NESTED, nested_comments())

    def test_nested_wrong_depth(self):
        comments = nested_comments()
        comments[0] = replace(comments[0], depth=5)
        with self.assertRaisesRegex(ThreadError, "incohérent"):
            validate_thread(POST_NESTED, comments)

    def test_nested_missing_depth(self):
        with self.assertRaisesRegex(ThreadError, "depth manquant"):
            validate_thread(POST_NESTED, nested_comments(with_depth=False))

    def test_parent_outside_post(self):
        comments = nested_comments()[1:]  # c3 retiré, c2 garde son parent
        comments.append(Comment("lefaso:1:9", "lefaso:1", "x", parent_id="lefaso:1:404", depth=1))
        with self.assertRaisesRegex(ThreadError, "absent du post"):
            validate_thread(POST_NESTED, comments)

    def test_other_post(self):
        with self.assertRaisesRegex(ThreadError, "autre post"):
            validate_thread(POST_NESTED, [Comment("x", "lefaso:2", "x", depth=0)])

    def test_flat(self):
        validate_thread(POST_FLAT, flat_comments())
        with self.assertRaisesRegex(ThreadError, "plate"):
            validate_thread(POST_FLAT, [Comment("lefaso:2:0", "lefaso:2", "x", depth=0)])


class HelpersTests(unittest.TestCase):
    def test_children_and_groups(self):
        kids = children_of(nested_comments())
        self.assertEqual([c.comment_id for c in kids[None]], ["lefaso:1:1", "lefaso:1:4"])
        self.assertEqual([c.comment_id for c in kids["lefaso:1:1"]], ["lefaso:1:2"])
        groups = group_by_post(nested_comments() + flat_comments())
        self.assertEqual(sorted(groups), ["lefaso:1", "lefaso:2"])
        self.assertEqual(len(groups["lefaso:2"]), 3)


if __name__ == "__main__":
    unittest.main()
