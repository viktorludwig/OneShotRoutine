# Labor- und Projektnotizen

## Ports & id

leader: /dev/tty.usbmodem5B140327341 leader
follower: /dev/tty.usbmodem5B141121841 follower
follower_camera: 0
LEADER_PORT=/dev/tty.usbmodem5B140327341
FOLLOWER_PORT=/dev/tty.usbmodem5B141121841
YOLOE_URL=http://192.168.178.30:8000/predict

### calibration leader

lerobot-calibrate \
 --teleop.type=so101_leader \
 --teleop.port=LEADER_PORT \
 --teleop.id=leader

### calibration follower

lerobot-calibrate \
 --robot.type=so101_follower \
 --robot.port=FOLLOWER_PORT \
 --robot.id=follower

## Teleoperate

lerobot-teleoperate \
 --robot.type=so101_follower \
 --robot.port=$FOLLOWER_PORT \
 --robot.id=follower \
 --teleop.type=so101_leader \
 --teleop.port=$LEADER_PORT \
 --teleop.id=leader

## Cameras

lerobot-find-cameras opencv

hier id ist 0

## Record

lerobot-record \
 --robot.type=so101_follower \
 --robot.port=$FOLLOWER_PORT \
 --robot.id=follower \
 --robot.cameras="{ wrist: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" \
 --teleop.type=so101_leader \
 --teleop.port=$LEADER_PORT \
 --teleop.id=leader \
 --display_data=true \
 --dataset.repo_id=bottle1 \
 --dataset.num_episodes=1 \
 --dataset.single_task="Lift a 0.3l bottle and place it in an attached basket." \
--dataset.push_to_hub=False

# Optional: --dataset.rgb_encoder.vcodec=auto

# Plan

1. Segmentation modell finden, das einen beliebigen Gegenstand basierend auf text segmentiert und tracken kann.
2. Basierend auf der Maske den gegenstand auf einen weißen Hintergrund transferieren.
3. Überprüfen, wie gut ein gängiges Modell zur Ähnlichkeitsbewertung funktioniert, um die Perspektive zu beurteilen. Wenn es überhaupt nicht funktioniert, müssen wir ein eigenes Modell trainieren. Dazu könnten wir öffentliche Datensätze für SO-101 nehmen und nach Szenen suchen, wo sich die Perspektive eines Gegenstands ändert.

## Segmentierung und Tracking

Wir bräuchten ein segmentation modell, dass basierend auf texteingabe beliebige gegenstände im bild segmentieren und verfolgen kann. Idealerweise ist ein ein kleines modell, das schnell ausgeführt werden kann. Für das verfolgen wäre vielleicht ein tracking algorithmus aus opencv praktisch. Meanshift oder so ähnlich. Das wäre besser als sich auf eine neue segmentation zu verlassen, weil Gegenstände aus der perspektive der wrist camera im stark verzerrt sein können, wenn man dem Gegenstand näher kommt.

### Versuch mit dem Spray-Datensatz

YOLOE-26n-seg erkannte bei Frame 260 (8,67 s) die Sprayflasche mit Textprompt `spray bottle` und lieferte eine passende Maske. Im Test über spätere Frames fiel die Erkennung bei der starken Annäherung aus; der eingebaute Tracker lieferte dabei keine stabilen Objekt-IDs. Deshalb nutzt die App vorerst eine neue, textgestützte Erkennung pro analysiertem Frame. Ein Tracking-Fallback braucht einen separaten Test mit eng aufeinanderfolgenden Frames und sollte bei Verlust der Maske sichtbar abbrechen, statt falsche Größen- und LPIPS-Werte zu liefern.
