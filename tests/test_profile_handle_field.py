"""Usernames: what the server accepts.

The username box on /profile went with public profiles (owner, 2026-12-12);
the server rule stays for when they come back.
"""

from __future__ import annotations

import unittest

from core.social import normalize_handle


class HandleFieldTests(unittest.TestCase):
    def test_server_still_accepts_a_leading_at(self):
        self.assertEqual(normalize_handle("@Alex.Kicks"), "alex.kicks")
        with self.assertRaises(ValueError):
            normalize_handle("a" * 31)


if __name__ == "__main__":
    unittest.main()
