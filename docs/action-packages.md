# Action packages

An action package is one action cut out of a LeRobot recording, together with everything the search needs to find its object again. A package is about 100 KB. Search and replay work without the video or the dataset, so packages can be copied to another machine.

## Creating a package

### In the app

1. In **Training frame**, choose **Raw dataset**, select the recording and episode, and click **Load demo video**.
2. Scrub to the reference moment, describe the object and click **Apply object**, or draw a box around it. The frame shown becomes the reference. **← Back to video** returns to the video to pick another frame.
3. Click **Export as action package …**. In the dialog:
   - **▶ Play the action** plays exactly the exported part.
   - The timeline marks the reference frame (green) and the action end (orange).
   - **End action here** ends the action at the current video position. Cut off idle time at the end of the demo this way.
   - Set the search limits: IoU, LPIPS, size error, XYZ radius and roll.
   - Set the marks under **What the arm follows** (see [below](#what-the-arm-follows)).
4. The package is written to `exports/<name>` and is listed under **Action package** right away.

### On the command line

```bash
.app-venv/bin/python -m backend.demos.export_action <dataset-dir> exports/bottle_lift \
    --reference-s 7.42 --prompt "bottle"
```

| Option | Manifest field | Meaning |
|---|---|---|
| `--episode` | – | Episode index (default 0) |
| `--reference-s` | `referenceS` | Time of the reference frame |
| `--end-s` | `endS` | End of the action (default: end of the episode) |
| `--prompt` | `prompt` | Object description |
| `--box X0 Y0 X1 Y1` | `reference.box` | Select the object with a box instead of the text |
| `--arm left\|right` | – | Searching arm in a two-arm recording |
| `--place absolute` (default) | `replay.placeMode` | Grasp relative to the found object, put down where the demo did |
| `--place relative` | `replay.placeMode` | Replay the whole action relative to the found object |
| `--follow-until S` / `--fixed-from S` | `replay.followObjectUntilS` / `replay.fixedPlaceFromS` | The two marks below; only with `--place absolute` |
| `--max-lpips 0.08` | `search.maxLpips` | Search limit LPIPS ≤ |
| `--min-iou 0.85` | `search.minIou` | Search limit mask IoU ≥ |
| `--max-scale-error 0.1` | `search.maxScaleError` | Search limit `\|ln(size ratio)\|` ≤ |
| `--with-frame` | – | Include the reference frame as JPEG |
| `--force` | – | Overwrite a non-empty target folder |

The exporter segments with the same code as the app. It warns when YOLOE's confidence is below 0.25.

## Contents

```text
exports/<name>/
  manifest.json            source, robot, joint names, time range, object, search limits, replay options
  actions.parquet          joint actions and joint states from the reference time to the end
  actions_<arm>.parquet    the other arm's actions (two-arm recordings only)
  reference/frame.jpg      the reference frame
  reference/mask.png       the object mask
  reference/object.png     the object on white, input for LPIPS
```

`manifest.json` → `requires` lists what the exported part needs, e.g. `{"arms": ["right"], "cameras": ["right"]}`. Two-arm packages use the format `oneshot-action/2`.

You can edit `manifest.json` by hand and then reload the package in the app. For example, shorten `endS` to drop idle time; `actions.parquet` stays complete. Another example: `"search": {"minIou": 0.85}`. A package's search limits replace the values in the app when it is loaded; you can still change them there afterwards.

## Text or box

The text only picks the object in the reference frame. From the object's mask, YOLOE computes a visual embedding, and the live view and the search use that embedding.

It is much more stable than the text. For a spray bottle, the text prompt scored 0.05–0.17 confidence, and the embedding 0.84–0.99 on the same frames with the same mask. If the text matches only weakly in the reference frame, the app asks you to check the mask.

For objects that have no good name, such as a transparent lid, draw a box instead:
- The mask is then the filled convex outline of what YOLOE marks. For transparent objects it marks a varying share of the area.
- The package stores the box and the reference frame (`reference.box`), not the embedding. The embedding depends on the model version and is recomputed on load.
- A box only says what the object looks like, not from which side it is seen. Whether the view matches is still decided by the search metrics.

## What the arm follows

For actions that pick something up and put it down at a fixed place, the replay changes its reference partway through. Two marks in the export control this:

| Mark | Default | Meaning |
|---|---|---|
| **Object held from** (`followObjectUntilS`) | when the gripper has settled after closing | Until here, the arm follows the found object |
| **At the fixed place from** (`fixedPlaceFromS`) | middle of the holding phase, only if the demo releases the object | From here, the arm follows the demonstration's own path (absolute) |

Between the two marks, the offset is reduced smoothly over the whole carrying motion.

Without the second mark, the arm follows the object to the end. That is right for lids, drawers or buttons. A gripper that is already closed at the start of the action does not count as a grasp.

If the path between the marks is not reachable from where the object was found, the planner moves the change-over earlier and reports it after the execution.

## Two-arm recordings (XLeRobot)

A two-arm recording (`bi_so_follower`, e.g. made with `scripts/record_switch.py`) is one entry in the dataset list.

**Which arm searches:** when loading a recording, the app checks which arms move in the episode (commanded joints change by more than 2°). It shows the wrist camera of the arm that moves first. If both move, pick the other one under **Search with**.

**When the arms take turns:**
- **Execute action** plays the turns in recorded order.
- Only the searching arm is aligned visually.
- **Load reference pose** drives the other arm to its recorded pose. At execution it must be within 6° of it.
- Collisions between the two arms are not checked.

**When both arms move at the same time,** the app refuses to export or execute.
