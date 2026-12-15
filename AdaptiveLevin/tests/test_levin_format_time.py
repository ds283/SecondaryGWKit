"""
`handover` prompt 20 §2.2: ``levin_quadrature._format_time``, the private copy that replaced
AdaptiveLevin's one import of project code (``from utilities import format_time``). It must format
every interval exactly as ``utilities.format_time`` does, so that the progress messages are
unchanged character for character.

The expected strings are ``utilities.format_time``'s, taken at b3ec00810 (prompt 20's commit) and
written out here, so that this test imports no module of this repository but AdaptiveLevin
(``[20-adaptivelevins-tests-still-import-utilities]``, closed). Prompt 20's review compared the
two functions directly on these intervals.
"""

import unittest

from AdaptiveLevin import levin_quadrature as lq

#: (interval in seconds, utilities.format_time's string for it). The intervals cross every branch
#: of the function: under a minute; at and either side of each threshold (60 s, 3600 s, 86400 s),
#: which the function tests with a strict >; several units at once; fractional and integral
#: values; zero and a negative interval.
EXPECTED = (
    (0.0, "0s"),
    (1e-07, "1e-07s"),
    (0.5, "0.5s"),
    (1.234, "1.23s"),
    (9.9996, "10s"),
    (59.9, "59.9s"),
    (60.0, "60s"),
    (60.0004, "60s"),
    (60.5, "60.5s"),
    (61.0, "1m 1s"),
    (119.7, "1m 59.7s"),
    (3599.999, "59m 60s"),
    (3600.0, "60m 0s"),
    (3600.5, "60m 0.5s"),
    (3601.0, "1h 1s"),
    (3661.25, "1h 1m 1.25s"),
    (7322.999, "2h 2m 3s"),
    (86399.0, "23h 59m 59s"),
    (86400.0, "24h 0s"),
    (86400.7, "24h 0.7s"),
    (86401.0, "1d 1s"),
    (90061.5, "1d 1h 1m 1.5s"),
    (172861.03, "2d 1m 1.03s"),
    (1000000.123, "11d 13h 46m 40.1s"),
    (30000000.0, "347d 5h 20m 0s"),
    (-1.5, "-1.5s"),
)


class TestFormatTime(unittest.TestCase):
    def test_the_private_copy_formats_as_utilities_does(self):
        for interval, expected in EXPECTED:
            with self.subTest(interval=interval):
                self.assertEqual(lq._format_time(interval), expected)

    def test_every_branch_is_crossed(self):
        """The list reaches the days, hours and minutes branches and the seconds-only one."""
        outs = [expected for _, expected in EXPECTED]
        self.assertTrue(any("d" in o for o in outs))
        self.assertTrue(any("h" in o and "d" not in o for o in outs))
        self.assertTrue(any("m" in o and "h" not in o for o in outs))
        self.assertTrue(any(o.endswith("s") and " " not in o for o in outs))

    def test_the_constants_are_utilities(self):
        """utilities.SECONDS_PER_MINUTE, _HOUR and _DAY: 60, 3600 and 86400."""
        self.assertEqual(lq._SECONDS_PER_MINUTE, 60)
        self.assertEqual(lq._SECONDS_PER_HOUR, 3600)
        self.assertEqual(lq._SECONDS_PER_DAY, 86400)


if __name__ == "__main__":
    unittest.main()
