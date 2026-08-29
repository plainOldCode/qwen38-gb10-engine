from __future__ import annotations

import unittest

from engine.q38_gb10.network import LinkSample, mtu_check, parse_mtu


class NetworkTests(unittest.TestCase):
    def test_parse_sysfs_and_ip_link_forms(self):
        self.assertEqual(parse_mtu("9000\n", interface="cx7").mtu, 9000)
        self.assertEqual(parse_mtu("4: cx7: <UP> mtu 9000 qdisc", interface="cx7").mtu, 9000)

    def test_mtu_check_fails_closed(self):
        self.assertTrue(mtu_check([LinkSample("head", 9000), LinkSample("worker", 9001)])["passed"])
        self.assertFalse(mtu_check([LinkSample("worker", 1500)])["passed"])
        self.assertFalse(mtu_check([LinkSample("worker", None)])["passed"])


if __name__ == "__main__":
    unittest.main()
