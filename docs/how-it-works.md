# How it works

This page describes the vision pipeline, the pose search and the replay. It explains why each part works the way it does. The observations behind the defaults, with dates, are in the [experiment log](experiment-log.md).

- [Measuring a view](#measuring-a-view)
- [The staged search](#the-staged-search)
- [Replaying the action](#replaying-the-action)
- [Motion and safety checks](#motion-and-safety-checks)
- [Diagnostics](#diagnostics)

## Measuring a view

### Segmentation

YOLOE segments the object in every camera frame.

- **Prompt:** the text only identifies the object in the reference frame. From then on, a visual prompt embedding computed from the reference mask is used. It recognises the object far more reliably than the text.
- **Several candidates:** if YOLOE finds several plausible objects (confidence at least half of the best), the app picks the one whose normalised crop looks most like the reference object (smallest LPIPS). Without a reference, it picks the largest one.

A measurement takes three frames and uses the median of every metric:
- At a fixed pose, single frames varied by up to 0.08 LPIPS, 0.06 in size and 0.1 IoU (mask flicker). The median removes such outliers without delay.
- If YOLOE misses the object in a frame, the measurement takes up to three extra frames.
- With a GPU, SAM 2.1 Tiny instead carries the last good mask into the missed frame (`SAM2_FALLBACK`).

### Metrics

`backend/vision/visual_matching.py` compares the live mask with the reference mask:

| Metric | Definition |
|---|---|
| `centerDx`, `centerDy` | Live centroid minus reference centroid, in fractions of the image width and height. The target is the object's place in the reference frame, not the image centre. |
| `scaleRatio` | Square root of the mask area ratio: the apparent size. |
| `iou` | IoU of the masks as they lie. |
| `shapeIou` | IoU after moving both masks to the same centroid and area and turning the live mask to its best fit. A sphere and a pear differ here; a pear and a turned pear do not. |
| `uprightShapeIou` | The same without turning. |
| `imageRotationDeg` | The turn that makes the live mask fit best. |
| `lpips` | LPIPS (SqueezeNet) between the size-normalised object crops on a white background: the perspective. |
| `objectClipped` | Contact with an image edge that the object does not touch in the reference frame. An object that is already cut off in the reference may be cut off the same way live. |

## The staged search

`backend/search/staged_search.py` repeats cycles of these stages until the view is within all limits, or the budget is used up.

### 1. Focus and depth: visual servoing

`backend/search/visual_servo.py` computes each step from the image error (centroid offset and size) through an image Jacobian.

On the real arm the image directions of the wrist camera are known from the kinematics. Centring and approaching then run together, and only two things are learned online, also for the next search:
- the image shift per metre of camera motion,
- the object distance.

While the object touches an image edge that it does not touch in the reference, each step also backs away along the viewing axis.

### 2. Perspective: orbit

The camera orbits up and down around the estimated object centre:
- **Pattern search:** steps that improve the view are kept, others are undone. Without improvement, the step size is halved.
- **Pivot:** the estimated object centre lies at the estimated distance along the viewing axis. With known image directions it is shifted sideways to where the object lies in the image.
- **Distance correction:** if the object still moves in the image during an orbit, the pivot lay in front of or behind it. The search corrects its distance estimate from that shift.
- **No repeats:** each orbit starts from the view the arm actually has. Angles already measured in this pass are not repeated. A pose where a whole pass found nothing better does not start another pass.

A horizontal orbit is not possible: with five joints, the viewing axis always lies in the vertical plane through the base. The horizontal viewing angle therefore follows from the object's position and the place where it should appear in the image.

### 3. Turn

The wrist turns only when position and outline already fit (`shapeIou` within the IoU limit) but the overlap does not, and the outline fits better turned than upright.

**How the turn works:**
- The wrist turns once, by the measured image rotation.
- The first turn shows which way a wrist turn rotates the image. That depends on how the camera is mounted. A wrong guess is undone and the turn repeated the other way.
- A turn is kept only if the outline then fits better upright.
- After two turns that did not help, no further turn is tried.
- Round outlines fit equally at every angle, so they are never turned.

The wrist is not turned to improve LPIPS. Such gains were often smaller than the measurement noise, and the action then ran turned by 5–10°.

### Ending the search

**Match:** a view within all limits is confirmed right after the step that found it.
- If the repeated measurement narrowly misses, a third one follows.
- The median of the three must meet the limits, allowing for its standard error. How much this view varies is measured, not assumed.

**No match:**
- **Fresh start per cycle:** each cycle restarts from the best view so far, if the current one is worse by more than 0.02 in the overall score.
- **Stop:** when the best view has not improved for 18 measurements or for two cycles, or the budget is used up. Defaults: 15 cm radius, 60 measurements, 360 s, ±30° orbit, ±45° roll, 8 cycles.
- **Return:** the arm drives back to the best measured view, by its exact joint pose.

The same overall score decides which orbits are kept and which view is best: the sum of all limit excesses.

### Reference pose

**Load reference pose** drives the arm to the joint pose of the reference frame. Planning normally keeps 2.5° from each servo stop.

If the follower stood closer to a stop in the recording, the limit for this reference pose and the following search is where it stood, but at most 0.5° before the stop. Otherwise, with an object that was not moved, the search would start from a different view than the demonstration. In one recording the shoulder stood at −97.6° while planning stopped at −95.7°. The camera started 5 mm off and 1.9° flatter, and the search could not make up for it.

## Replaying the action

**Execute action** replays the recorded joint actions from the reference frame to the action end. Each action is transformed to

```text
T_target = T_found · T_demo_start⁻¹ · T_demo_action
```

and re-solved with IK. The gripper follows its change relative to the start of the demonstration.

**Path and command:** a recording holds two rows per frame: the leader's command (`action`) and the follower's position (`observation.state`). They differ by the gravity sag, by the lag in fast moves (up to 4 cm at the gripper) and by the press against an object or a switch. The replay uses both:

- The **path** is what the follower did. Its poses are moved to the found object (formula above, with the follower's positions) and checked for reach, joint limits and self-collisions. The follower reached these poses, so the check is realistic.
- The **command** at each step is that path plus the leader's lead at the same row (`action − observation.state`). The arm gets the same commands relative to its path as in the recording, without the learned sag correction (the lead already holds the sag). So it sags, lags and presses as it did then and follows the recorded path, including the force on a switch or in a grasp.
- A lead beyond a servo stop only pressed against that stop; the command is clipped to the stop so it does not move the arm elsewhere.
- Every step is split so that neither the path nor the command moves a joint by more than 8°.

**Planning:** `backend/robots/so101/replay_planning.py` plans the whole action before sending anything.
- **Candidate paths:** several IK solutions per frame stay in a beam. The choice considers joint motion over all frames.
- **Checks between frames:** intermediate poses are checked for joint limits, end-effector path and new self-collisions between non-adjacent links.
- **Large transitions:** valid but large transitions are split into commands of at most 8 units and stretched in time.
- **Accuracy:** IK first prefers an exact orientation. If that misses the position by more than 5 mm, it tries lower orientation weights. It keeps only solutions within 5 mm and 20°.

**Commands beyond a servo stop:** the leader arm sometimes commanded a joint past the follower's stop. Such targets are clamped to the follower's limits, which is where the follower actually was in the demonstration. If such a pose cannot be reached exactly from the found position, the planner takes the closest pose within the limits instead of aborting. In these moments the demonstration itself rested at a stop, typically in a parking pose. The largest deviation is logged as `approximated_at_joint_stop`.

**Pick and place:** with an absolute put-down (the default), the arm follows the found object only while grasping. Then it moves over to the demonstration's own path and puts the object down where the demonstration did. Without this, the put-down place moved with the object: a bottle standing 14° further round was set down 22° short. The change-over is controlled by two marks, see [action packages](action-packages.md#what-the-arm-follows).

## Motion and safety checks

**Before the action starts:**
- Unreachable poses, large joint jumps and limit violations abort the plan before the first command.
- The robot must still stand at the found pose. After execution, the match is used up.

**During the search:**
- **Waypoints:** Cartesian moves are split into waypoints of 4 mm (2 or 1 mm if the first waypoint is blocked).
- **Settling:** after each command, the worker waits for the joints to settle.
- **Orientation:** planned and measured camera orientation may differ by at most 5° after settling.
- **Path check:** after each waypoint, the worker checks the measured tool position against the planned direction. If it deviates by more than 3 mm sideways and stays there, the arm holds its measured pose and the search stops with a path error. A correction cannot count as progress while the arm is sagging instead.

**Stop:** the robot worker reads requests in a separate thread, so **Stop** reaches it while a motion is still running. Every joint command checks the stop flag. A long Cartesian move or a replay therefore ends after its current step, and the arm holds its last goal. A new task clears the flag.

**Servo load watch:** at connect the worker reads each servo's own `Overload_Torque` and `Max_Temperature_Limit`. After every command it reads `Present_Load`, and every 2 s `Present_Temperature`. A motion stops when:
- a joint stays at 90 % of its overload setting for 3 commands in a row, or
- a joint comes within 5 °C of its temperature limit.

The point is to stop before the servo switches its torque off, which would drop the arm. The gripper is not watched, because it presses on a held object on purpose.

**Worker watchdog:**
- Every request to the worker carries an ID, and only the reply with that ID counts.
- If a reply does not arrive in time, the backend stops the worker process instead of reading its late answer later. The servos keep their last goal; reconnect to continue.
- If the backend dies, the worker stops the running motion and keeps the torque on, so the arm does not drop.

**Not covered:** the URDF collision check covers only the arm's own links. Table, object and the other arm are not part of it.

**Camera mount:** `SO101_TOOL_TO_CAMERA` can hold a measured rigid 4×4 transform from `gripper_frame_link` to the camera's optical frame (camera +Z forward). Without it, the gripper's approach axis stands in for the viewing direction. The image directions are taken as the gripper frame's −X and −Y; 76 of 80 logged moves agreed with that.

## Diagnostics

Every joint command, settled pose, measurement and search decision is appended to `.runtime/motion-diagnostics.jsonl`. It is also served at `/api/robot/diagnostics`. The events are named after what happened:

| Event | Meaning |
|---|---|
| `search_measurement` | One measurement with all its metrics |
| `search_phase` (`orbit_distance`, `turn`, `confirm`, `back_to_best`) | A search decision |
| `limits_widened_to_recording` | Planning limits widened to the recorded reference pose |
| `approximated_at_joint_stop` | Replay poses taken as close as the joint limits allow |
| `execute_start`, `execute_end` | Start and end of an action |
| `stop_requested`, `servo_overload`, `servo_overheat`, `load_watch` | Stop and the servo load watch |
