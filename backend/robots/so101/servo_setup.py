"""Servo register setup and calibration-derived joint limits of the SO-101 follower."""

from __future__ import annotations

from backend.robots.so101.constants import BODY_LIMITS_DEG, CALIBRATION_MARGIN_DEG, JOINT_NAMES


def follower_settings(robot) -> dict[str, dict[str, int]]:
    """Register values ``SOFollower.configure()`` writes, per motor (raw values)."""
    bus, config = robot.bus, robot.config
    settings: dict[str, dict[str, int]] = {}
    for motor in bus.motors:
        wanted = {"Return_Delay_Time": 0, "Operating_Mode": 0,  # 0 = position mode on the STS3215
                  "P_Coefficient": config.position_p_coefficient,
                  "I_Coefficient": config.position_i_coefficient,
                  "D_Coefficient": config.position_d_coefficient}
        for register in ("Maximum_Acceleration", "Acceleration"):
            if bus._has_register(motor, register):
                wanted[register] = 254
        if motor == "gripper":
            wanted.update(Max_Torque_Limit=500, Protection_Current=250, Overload_Torque=25)
        settings[motor] = wanted
    return settings


def configure_without_torque_drop(robot) -> bool:
    """Run ``SOFollower.configure()`` only if a register differs from its target.

    configure() switches the torque off for all motors while it writes, so the
    arm sagged every time the app (e.g. RoboCrew's kata tool) took it over,
    although the servos keep these values. Returns whether it had to configure.
    """
    bus = robot.bus
    for motor, wanted in follower_settings(robot).items():
        for register, value in wanted.items():
            if bus.read(register, motor, normalize=False, num_retry=2) != value:
                robot.configure()
                return True
        if bus.motors[motor].model == "sts3215" and bus.read("Phase", motor, normalize=False, num_retry=2) & 0x10:
            robot.configure()
            return True
    bus.enable_torque(num_retry=2)  # configure() ends with torque on; keep that state
    return False


def calibrated_body_limits(
    calibration: dict, base_limits=BODY_LIMITS_DEG, *, resolution: int = 4096,
    margin_deg: float = CALIBRATION_MARGIN_DEG,
) -> list[tuple[float, float]]:
    """Joint limits in LeRobot degrees from a follower's recorded servo range.

    LeRobot maps a raw position to ``(raw - mid) * 360 / (resolution - 1)``
    with ``mid`` halfway between ``range_min`` and ``range_max``. The servo's
    Min/Max_Position_Limit registers hold exactly that range, so a goal
    outside it is clamped by the motor (the SO-101 shoulder reached only
    -89.4° while the URDF allows -100°).
    """
    limits = [tuple(map(float, pair)) for pair in base_limits]
    for joint, name in enumerate(JOINT_NAMES):
        entry = calibration.get(name)
        if entry is None:
            continue
        low_raw = getattr(entry, "range_min", None)
        high_raw = getattr(entry, "range_max", None)
        if low_raw is None and isinstance(entry, dict):
            low_raw, high_raw = entry.get("range_min"), entry.get("range_max")
        if low_raw is None or high_raw is None or high_raw <= low_raw:
            continue
        half = (float(high_raw) - float(low_raw)) / 2 * 360 / (resolution - 1)
        if half >= 179:  # A full-turn joint (wrist roll) has no useful stop.
            continue
        lower = max(limits[joint][0], -half + margin_deg)
        upper = min(limits[joint][1], half - margin_deg)
        if lower < upper:
            limits[joint] = (lower, upper)
    return limits
