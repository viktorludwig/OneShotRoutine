"""Stop and the servo load watch inside the hardware process."""

import unittest
from unittest.mock import patch

from backend.errors import MotionStopped, ServoOverloadError
from backend.robots.so101.constants import ALL_NAMES, LOAD_STOP_COMMANDS
from backend.robots.so101.hardware import load_percent, SO101Hardware
from backend.tests.helpers import patch_everywhere


class FakeBus:
    """Feetech registers as LeRobot returns them with normalize=False."""

    def __init__(self, load_raw: int = 100, temperature: int = 35):
        self.motors = {name: None for name in ALL_NAMES}
        self.load_raw = load_raw
        self.temperature = temperature

    def sync_read(self, register, motors, normalize=True):
        values = {"Overload_Torque": 80, "Max_Temperature_Limit": 70,
                  "Present_Load": self.load_raw, "Present_Temperature": self.temperature}
        return {name: values[register] for name in motors}


class Servo:
    def __init__(self, bus: FakeBus):
        self.bus = bus
        self.goal = [0.0, -80.0, 78.0, 35.0, -17.0, 25.0]
        self.sent = 0

    def get_observation(self):
        return {f"{name}.pos": value for name, value in zip(ALL_NAMES, self.goal)}

    def send_action(self, action):
        self.goal = [action[f"{name}.pos"] for name in ALL_NAMES]
        self.sent += 1
        return action


def hardware(bus: FakeBus) -> SO101Hardware:
    worker = SO101Hardware()
    worker.robot = Servo(bus)
    worker._reset_command_state()
    worker._init_load_watch()
    return worker


class ServoSafetyTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch_everywhere("record_motion"))
        self.enterContext(patch("time.sleep"))

    def test_stop_refuses_the_next_command_but_allows_holding(self):
        worker = hardware(FakeBus())
        worker.request_stop()
        with self.assertRaises(MotionStopped):
            worker.send_action([0.0, -79.0, 78.0, 35.0, -17.0, 25.0])
        self.assertEqual(worker.robot.sent, 0)
        worker.hold_position()  # Holding the pose stays possible after Stop.
        self.assertEqual(worker.robot.sent, 1)
        worker.clear_stop()
        worker.send_action([0.0, -79.0, 78.0, 35.0, -17.0, 25.0])

    def test_limits_come_from_the_servos_own_settings(self):
        worker = hardware(FakeBus())
        self.assertNotIn("gripper", worker.load_watch["motors"])
        self.assertAlmostEqual(worker.load_watch["loadLimitPct"]["shoulder_lift"], 72.0)
        self.assertAlmostEqual(worker.load_watch["temperatureLimitC"]["shoulder_lift"], 65.0)

    def test_sustained_load_near_the_cut_off_stops_the_motion(self):
        bus = FakeBus(load_raw=750)  # 75 %, the servo cuts off at 80 %
        worker = hardware(bus)
        target = [0.0, -80.0, 78.0, 35.0, -17.0, 25.0]
        for _ in range(LOAD_STOP_COMMANDS - 1):
            worker.send_action(target)  # A short peak is tolerated.
        with self.assertRaises(ServoOverloadError):
            worker.send_action(target)

    def test_load_direction_bit_is_ignored_and_normal_load_passes(self):
        bus = FakeBus(load_raw=1024 + 300)  # 30 % in the other direction
        worker = hardware(bus)
        for _ in range(LOAD_STOP_COMMANDS + 2):
            worker.send_action([0.0, -80.0, 78.0, 35.0, -17.0, 25.0])

    def test_signed_load_from_the_bus_is_read_as_its_magnitude(self):
        bus = FakeBus(load_raw=-20)  # 2 % in the other direction, already signed by the reader.
        worker = hardware(bus)
        for _ in range(LOAD_STOP_COMMANDS + 2):
            worker.send_action([0.0, -80.0, 78.0, 35.0, -17.0, 25.0])
        self.assertEqual(load_percent(-20), 2.0)
        self.assertEqual(load_percent(1024 + 300), 30.0)
        self.assertEqual(load_percent(-950), 95.0)

    def test_single_corrupt_temperature_read_is_ignored(self):
        class GlitchBus(FakeBus):
            temperature_reads = 0
            def sync_read(self, register, motors, normalize=True):
                if register == "Present_Temperature":
                    self.temperature_reads += 1
                    return {name: 150 if self.temperature_reads == 1 else 35 for name in motors}
                return super().sync_read(register, motors, normalize)

        bus = GlitchBus()
        worker = hardware(bus)
        with patch("backend.robots.so101.hardware.record_motion"):
            worker.send_action([0.0, -80.0, 78.0, 35.0, -17.0, 25.0])
        self.assertEqual(bus.temperature_reads, 2)  # The hot value was read again, then discarded.

    def test_hot_servo_stops_the_motion(self):
        worker = hardware(FakeBus(temperature=66))
        with self.assertRaises(ServoOverloadError):
            worker.send_action([0.0, -80.0, 78.0, 35.0, -17.0, 25.0])


if __name__ == "__main__":
    unittest.main()
