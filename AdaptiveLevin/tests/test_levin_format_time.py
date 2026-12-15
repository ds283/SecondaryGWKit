"""
`handover` prompt 20 §2.2: ``levin_quadrature._format_time``, the private copy that replaced
AdaptiveLevin's one import of project code (``from utilities import format_time``). It must format
every interval exactly as ``utilities.format_time`` does, so that the progress messages are
unchanged character for character. This test may import ``utilities``: a test is not part of the
library, and the boundary test (``test_levin_import_boundary.py``) excludes ``tests/``.
"""

import unittest

import utilities
from AdaptiveLevin import levin_quadrature as lq

#: intervals in seconds crossing every branch of the function: under a minute; at and either side
#: of each threshold (60 s, 3600 s, 86400 s), which the function tests with a strict >; several
#: units at once; fractional and integral values; zero and a negative interval
INTERVALS = (
    0.0,
    1e-7,
    0.5,
    1.234,
    9.9996,
    59.9,
    60.0,
    60.0004,
    60.5,
    61.0,
    119.7,
    3599.999,
    3600.0,
    3600.5,
    3601.0,
    3661.25,
    7322.999,
    86399.0,
    86400.0,
    86400.7,
    86401.0,
    90061.5,
    172861.03,
    1.0e6 + 0.123,
    3.0e7,
    -1.5,
)


class TestFormatTime(unittest.TestCase):
    def test_the_private_copy_formats_as_utilities_does(self):
        for interval in INTERVALS:
            with self.subTest(interval=interval):
                self.assertEqual(
                    lq._format_time(interval), utilities.format_time(interval)
                )

    def test_every_branch_is_crossed(self):
        """The list reaches the days, hours and minutes branches and the seconds-only one."""
        outs = [utilities.format_time(i) for i in INTERVALS]
        self.assertTrue(any("d" in o for o in outs))
        self.assertTrue(any("h" in o and "d" not in o for o in outs))
        self.assertTrue(any("m" in o and "h" not in o for o in outs))
        self.assertTrue(any(o.endswith("s") and " " not in o for o in outs))

    def test_the_constants_are_utilities(self):
        self.assertEqual(lq._SECONDS_PER_MINUTE, utilities.SECONDS_PER_MINUTE)
        self.assertEqual(lq._SECONDS_PER_HOUR, utilities.SECONDS_PER_HOUR)
        self.assertEqual(lq._SECONDS_PER_DAY, utilities.SECONDS_PER_DAY)


if __name__ == "__main__":
    unittest.main()
