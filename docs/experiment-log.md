# Experiment log

Observations from logged runs on the real SO-101 / XLeRobot (Raspberry Pi 5, 2026) that led to a default value or a design decision. The code keeps the reason next to the value; this page keeps when and where it was seen. Values live in `backend/robots/so101/constants.py`, `backend/search/staged_search.py` (`SearchLimits`) and `backend/search/visual_servo.py`.

| Date | Observation | Consequence | Code |
|---|---|---|---|
| 29.11. | The base azimuth was measured about the world origin, 3.9 cm from the pan axis; "sideways" moves drifted inwards and hit the shoulder stop. | Angles about the real pan axis. | `robots/so101/geometry.py` `base_azimuth` |
| 29.11. | Centring by the minimum-norm step: the arm rose 4.5 cm instead of turning sideways, until the joint limits stopped it. | Focus stage centres by lateral motion only. | `search/visual_servo.py` |
| 29.11. | The reference pose sat at the shoulder stop; every step also asked for "down and inwards" and was refused. | Steps are split; the part about the base stays possible. | `search/visual_servo.py` |
| 29.11. | A 1 cm retreat per cropped view overshot the depth (size 0.94 → 0.88). | `retreat_m = 6 mm`. | `search/visual_servo.py` |
| 29.11. | Eight views and ~40 s lost to roll steps; 20+ measurements orbiting an off-centre object without gain. | No roll in the perspective stage; orbit only near the reference position. | `search/staged_search.py` |
| 29.11. | A spray closer to the base needed the shoulder 0.1° beyond the planning limit while grasping. | The replay may use the command range. | `robots/so101/replay_planning.py` |
| 30.11. | Two mask blobs: the centroid lay between them, IoU near zero, no convergence. | Keep the largest blob only. | `vision/segmentation.py` |
| 30.11. | A Jacobian learned while the mask jumped mapped large errors to sub-mm steps; every search stopped at once. | Such a Jacobian is learned again. | `search/visual_servo.py` |
| 30.11. | The leader pushed the shoulder to -110° while the follower stopped at -96°; the relative path reached a self-collision one action earlier than the demo. | Commands are clamped to the follower's limits; demo overlaps within ±0.5 s are allowed. | `robots/so101/replay_planning.py` |
| 1.12. | "spray" instead of "spray bottle": YOLOE confidence 0.05–0.13; 64 of 90 measurements failed, sometimes 0.5 s after a success at the same pose. | Miss-streak warning; up to 3 extra frames before "not segmented". | `search/measurement.py` |
| 07.12. | The demo held the shoulder at its stop; the replay needed it a few hundredths of a degree beyond -97.7°. | `REPLAY_LIMIT_SNAP_DEG`. | `robots/so101/constants.py` |
| 07.12. | A bottle 14° further round than in the demo was set down 22° short. | Absolute put-down by default. | `robots/so101/constants.py` |
| 07.12. | The XLeRobot elbow lagged 3.1–3.2° on loaded reference waypoints. | `REFERENCE_WAYPOINT_TOLERANCE_DEG = 4.5`. | `api/robot.py` |
| 07.–11.12. | 80 logged moves: image shift per metre of camera motion (medians 4.7 / 3.5) and the image directions (76 of 80 agreed with the gripper's −X/−Y). | `PRIOR_IMAGE_GAINS`, image-axis prior. | `search/visual_servo.py`, `workflow.py` |
| 08.12. | RoboCrew gave up after 30 s during a measurement and lost the arm; a refused disconnect kept the arm with the backend; the arm went limp on hand-over. | Stop is checked per frame; `disconnect?stop_running=true`; `keep_torque`. | `search/measurement.py`, `api/robot.py`, `robots/so101/hardware.py` |
| 11.12. | Mesh tests of neighbouring links took 17 of 17.5 ms per collision check (24 of 27 s of planning). | Adjacent pairs are dropped from the collision model. | `robots/so101/geometry.py` |
| 11.–17.12. | The longest pause before a match was 14 measurements. | `max_without_improvement = 18`. | `search/staged_search.py` |
| 17.12. | Packages with one mark: the change-over took 2 s. | Default for a missing second mark. | `demos/action_package.py` |
| 17.12. | A closed gripper at the start was taken for a grasp; the arm went back to the demo path 0.7 s after the start. | A grasp needs a closing. | `robots/so101/replay_planning.py` |
| 17.12. | A cup 5 cm further out and 4 cm higher than in the demo left the reach 2.4 s after the grasp. | The change-over moves earlier when the path is out of reach. | `robots/so101/replay_planning.py` |
| 17.12. | The arm rested folded at the shoulder stop for the last 22 s of a demo; 7 mm lower that pose was 6 mm out of reach. | Poses at a joint stop are approached as far as the limits allow. | `robots/so101/replay_planning.py` |
| 17.12. | A grinder touching the reference's top left edge counted as clipped at the right view; the search backed away. | Only edges the reference does not touch count. | `vision/visual_matching.py` |
| 17.12. | A view with IoU 0.908 measured 0.889 next time (limit 0.90). | Matches are confirmed with the measured noise. | `search/staged_search.py` |
| 18.12. | An object cut off at the image edge (niche2.41): aligned shape IoU 0.887 where the masks overlapped 0.913. | Shape IoU is never below the raw IoU. | `search/staged_search.py` |
| 18.12. | Roll moves kept for LPIPS gains below the noise; the action then ran turned by 5–10°. | No roll for LPIPS; turn only by the measured image rotation. | `search/staged_search.py` |
| 18.12. | Orbit about the image centre moved an off-centre object 0.08 image heights per 8°; every later orbit turned about a view 12° below the best one (stale locked orientation); cycles 1 and 2 repeated the same moves. | Pivot at the object; re-lock per candidate; skip fruitless poses. | `search/staged_search.py` |
| 18.12. | Orbits kept for a little less LPIPS at the cost of IoU 0.91 → 0.73; IoU 0.91 came at measurement 4 of 35 and was left. | One overall score; each cycle restarts from the best view. | `search/staged_search.py` |
| 18.12. | The follower stood at -97.6° shoulder in the demo, planning stopped at -95.7°: the camera started 5 mm off and 1.9° flatter. | Planning limits widen to the recorded reference pose. | `robots/so101/hardware.py` |
| 18.12. | Leader commands taken as poses lay up to 4 cm from where the follower was (lag in fast moves); a relative replay asked for such a pose 6 mm out of reach. | The path follows the follower's positions; each command adds the leader's lead. | `robots/so101/replay_planning.py` |
| 18.12. | A relative gripper command ran to −0.06 when the follower started more closed than the demo. | Gripper commands are clipped to 0–100. | `robots/so101/replay_planning.py` |
| 18.12. | A glass lid (YOLOE 0.25) was dropped behind an opaque object (0.48) by the half-of-best rule; the search followed that object for nine measurements. | With a reference, up to 4 detections down to a quarter of the best confidence are compared; the choice is logged as `detection_choice`. | `vision/yoloe_remote.py` |
