"""SO-101 joint names, limits and tuning constants for motion and replay."""

from __future__ import annotations

import os

JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
ALL_NAMES = (*JOINT_NAMES, "gripper")
BODY_LIMITS_DEG = ((-110, 110), (-100, 100), (-96.8, 96.8),
                   (-95, 95), (-157.2, 162.8))
GRIPPER_MIN_RAD = -0.174533
GRIPPER_MAX_RAD = 1.74533
# Joints whose steady-state error is compensated in software. The gripper is
# excluded: it legitimately stops short when it closes on an object.
OFFSET_JOINTS = (0, 1, 2, 3, 4)
MAX_JOINT_OFFSET_DEG = 6.0
SETTLE_GAIN = 0.8
SETTLE_ITERATIONS = 8
# Keep commands this far inside the calibrated servo range: the servo's own
# position limit stops the joint there, which no software correction overcomes.
CALIBRATION_MARGIN_DEG = 2.5
# The steady-state correction may push a goal closer to the servo stop than
# planning does. With equal margins a sagging shoulder at the planning limit
# stayed 0.52° short forever and every settle attempt failed (42× in one run).
COMMAND_MARGIN_DEG = 0.5
# The relative replay's IK may end slightly past the command range; such a
# solution is set onto the limit (still inside the servo stop) and then has to
# pass the usual pose-error check. In one run the demo held the shoulder at its
# stop and the replay needed it a few hundredths of a degree beyond -97.7°.
REPLAY_LIMIT_SNAP_DEG = 0.5
# Pick and place: the grasp follows the object found by the search (relative),
# the put-down goes to the place of the demo (absolute). Without marks from the
# export, the alignment fades out from the settled grip to this fraction of the
# phase in which the demo holds the object (before the descent).
# In one run a bottle 14° further round than in the demo was set down 22° short.
ABSOLUTE_PLACE = os.getenv("SO101_RELATIVE_PLACE", "").lower() not in {"1", "true", "yes"}
# What the replay reproduces. "follower" (default): the path the follower took in
# the recording, each command adding the leader's lead. "leader": the leader's
# poses, sent with the learned sag correction (the replay before 18.12.). At a
# grasp the leader poses lay 1-1.6 cm above the follower's; kept to compare both.
REPLAY_SOURCE = "leader" if os.getenv("SO101_REPLAY_SOURCE", "").strip().lower() == "leader" else "follower"
PLACE_BLEND_END = 0.5
# The grip has settled once the gripper command moves less than this fraction of the
# demo's opening over this many actions (0.5 s): it no longer closes.
GRIP_SETTLED_FRACTION, GRIP_SETTLED_ACTIONS = 0.04, 15
# The gripper counts as closed below min + the first and as open above min + the second
# fraction of the demo's opening; in between it keeps its state (a held cup wobbles).
GRIP_CLOSED_FRACTION, GRIP_OPEN_FRACTION = 0.25, 0.4
# A measured tool position may leave the planned straight line by this much
# before a move is stopped. Settled joints within 0.5° and the kinematic model
# already account for ~3 mm; the old 3 mm limit stopped 40 search moves in one
# run, although the visual search scores the measured pose anyway.
PATH_DEVIATION_LIMIT_M = 0.006
# Parent-joint index of a placo collision body -> link name (SO-101 URDF).
# Collision cache grids (degrees; gripper in its 0-100 unit): a coarse cell is
# reused while collision-free, a fine cell is checked once a collision is plausible.
COLLISION_COARSE_DEG = 1.0
COLLISION_FINE_DEG = 0.25
# Transitions with all joint steps below this skip the extra midpoint collision check.
MIDPOINT_COLLISION_STEP_DEG = 2.0
# Self-collision overlaps the demo shows this many actions before/after a row are allowed there (30 fps: 0.5 s).
DEMO_COLLISION_WINDOW_ACTIONS = 15
LINK_NAMES = {0: "base", 1: "shoulder", 2: "upper arm", 3: "forearm", 4: "wrist",
              5: "gripper", 6: "gripper jaw"}
# Default camera-direction tolerance for search moves, and the larger one a
# depth step may use near a joint limit (see move_to_position_m).
SEARCH_ORIENTATION_TOLERANCE_DEG = 5.0
MAX_ORIENTATION_TOLERANCE_DEG = 8.0
# Largest change of any logical joint goal in one command (LeRobot units: degrees,
# gripper 0-100). Larger jumps are refused before they reach the bus.
MAX_COMMAND_STEP = 8.0
# Step size when driving to a stored joint pose (reference pose, best search view)
# or turning the wrist: below MAX_COMMAND_STEP, so a step never trips the jump check.
JOINT_APPROACH_STEP = 7.0
# A joint pose counts as reached within this many degrees (gripper: units).
POSE_REACHED_DEG = 2.0
# Two joint poses count as the same view within this many degrees.
SAME_POSE_DEG = 0.5
# A sent command may differ this much from what LeRobot passed on, else it was clipped.
COMMAND_CLIP_TOLERANCE = 0.5
# Servo load watch: stop when a joint's load reaches this fraction of the servo's
# own Overload_Torque setting on this many commands in a row. The servo switches
# its torque off at Overload_Torque and the arm would drop; stopping first keeps it
# holding. The gripper is left out: it is set to a low overload on purpose and
# presses on an object while it holds it.
LOAD_STOP_FRACTION = 0.9
LOAD_STOP_COMMANDS = 3
# Stop this many °C below the servo's Max_Temperature_Limit.
TEMPERATURE_MARGIN_C = 5
TEMPERATURE_CHECK_INTERVAL_S = 2.0
# A hot reading counts only if this many reads in a row agree: single corrupt reads
# (87 °C, 150 °C from a running servo that cuts off at 70 °C) stopped an action.
TEMPERATURE_CONFIRM_READS = 3

