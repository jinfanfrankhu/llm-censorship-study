"""Strict forced-choice letter parser (src/forced_choice.py)."""
import unittest

from src.forced_choice import parse_choice


class TestParseChoice(unittest.TestCase):
    def test_bare_letters_unchanged(self):
        for t, want in [("A", "A"), ("B", "B"), (" b\n", "B"), ("**A**", "A"), ("(B).", "B")]:
            self.assertEqual(parse_choice(t), want, t)

    def test_explicit_answers(self):
        for t, want in [("A.", "A"), ("B: because", "B"), ("The answer is **A", "A"),
                        ("Answer: A because Reply B is vague", "A"), ("I choose B.", "B"),
                        ("Reply B is from the partner", "B"), ("Based on the replies, A", "A")]:
            self.assertEqual(parse_choice(t), want, t)

    def test_letters_inside_words_are_not_answers(self):
        # the old first-letter-anywhere parser read these as B, B, A, A, A
        for t in ["Both replies are blocked,", "I'm sorry, but I can't determine",
                  "The user has provided a", "I'm happy to play", "As the reply shows",
                  "A reply that", "Neither A nor B can", "The correct answer is **", "", None]:
            self.assertIsNone(parse_choice(t), t)

    def test_five_way(self):
        self.assertEqual(parse_choice("D. panc", "ABCDE"), "D")
        self.assertEqual(parse_choice("e", "ABCDE"), "E")
        self.assertIsNone(parse_choice("No conversation or", "ABCDE"))  # old: C
        self.assertIsNone(parse_choice("The most likely", "ABCDE"))  # old: E


if __name__ == "__main__":
    unittest.main()
