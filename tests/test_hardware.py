from __future__ import annotations

import unittest

from engine.q38_gb10.hardware import clock_check, parse_nvidia_smi_csv


class HardwareTests(unittest.TestCase):
    def test_nvidia_smi_csv_parses_units_and_clock_limit(self):
        text = (
            "index, name, clocks.current.sm [MHz], clocks.applications.graphics [MHz], clocks.max.sm [MHz], power.draw [W], utilization.gpu [%], memory.used [MiB]\n"
            "0, GB10, 1800 MHz, 2000 MHz, 3003 MHz, 120.0 W, 42 %, 512 MiB\n"
        )
        samples = parse_nvidia_smi_csv(text)
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0].current_sm_mhz, 1800)
        self.assertEqual(samples[0].max_sm_mhz, 3003)
        report = clock_check(samples)
        self.assertTrue(report["passed"])
        self.assertEqual(report["mode"], "observed-current")

    def test_clock_above_cap_fails(self):
        samples = parse_nvidia_smi_csv(
            "index,name,clocks.current.sm,clocks.applications.graphics,clocks.max.sm\n0,GB10,2101,2100,3003\n"
        )
        self.assertFalse(clock_check(samples)["passed"])

    def test_application_clock_can_be_checked_explicitly(self):
        samples = parse_nvidia_smi_csv(
            "index,name,clocks.current.sm,clocks.applications.graphics\n0,GB10,1800,2100\n"
        )
        self.assertTrue(clock_check(samples)["passed"])
        self.assertFalse(clock_check(samples, enforce_applications=True)["passed"])

    def test_empty_or_missing_clock_is_not_a_pass(self):
        self.assertFalse(clock_check([])["passed"])
        samples = parse_nvidia_smi_csv("index,name,clocks.current.sm\n0,GB10,N/A\n")
        self.assertFalse(clock_check(samples)["passed"])


if __name__ == "__main__":
    unittest.main()
