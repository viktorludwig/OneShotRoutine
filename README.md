# OneShot Visual Compare

Kleine lokale React/FastAPI-App für den Vergleich eines Trainingsframes mit der SO-101-Kamera oder einem Testvideo. YOLOE Nano findet den Gegenstand per Textprompt im Startbild; SAM 2.1 Tiny verfolgt seine Maske über die weiteren Frames. Die App zeigt Objektfläche, Bounding Box, normierte Objektansichten, Masken-IoU, LPIPS-Abstand und das Verhältnis der unnormierten Objektgrößen. Nach explizitem Verbinden und Starten kann sie den SO-101 bewegen.

## Starten

Python 3.10+ und Node.js 20+ werden benötigt. Im Projektverzeichnis:

```bash
python3 -m venv .app-venv
source .app-venv/bin/activate
pip install -r backend/requirements.txt
uvicorn backend.app:app --host 127.0.0.1 --port 8000 --timeout-graceful-shutdown 5
```

In einem zweiten Terminal:

```bash
cd frontend
npm install
npm run dev
```

Die Oberfläche ist unter <http://127.0.0.1:5173> erreichbar. Vite und FastAPI lauschen nur auf `127.0.0.1`. Beim ersten Segmentieren lädt YOLOE das Nano-Modell (etwa 11 MB) und für neue Textprompts einen Textencoder (etwa 242 MB). SAM 2.1 Tiny lädt beim ersten Aktivieren seine Gewichte (etwa 149 MB). LPIPS lädt beim ersten Vergleich die SqueezeNet-Gewichte. Die Gewichte liegen in `.model-cache`.

### YOLOE auf einem Server

Mit `YOLOE_URL` läuft die YOLOE-Inferenz auf einem Server statt lokal, zum Beispiel:

```bash
YOLOE_URL=http://192.168.178.30:8000/predict uvicorn backend.app:app --host 127.0.0.1 --port 8000 --timeout-graceful-shutdown 5
```

Der Server muss `POST /predict` mit den Multipart-Feldern `file` (Bild), `prompts` und `conf` anbieten und `{"detections": [{"confidence": …, "segments": {"x": […], "y": […]}}]}` zurückgeben; die Umrisse sind Pixelkoordinaten des gesendeten Bildes. Die Adresse darf auch ohne `/predict` angegeben werden. Ohne `YOLOE_URL` läuft YOLOE lokal. Wo YOLOE gerade läuft, steht in der Oberfläche unter dem SO-101-Bild und in `/api/status` (`segmentation`). Ist der Server nicht erreichbar, antworten die Bild-Endpunkte mit HTTP 503 und einer Meldung. Im Labortest am 1.12. brauchte der Server etwa 1,1–1,4 s pro Bild, das lokale Nano-Modell etwa 35 ms.

Bei Tests mit dem realen Roboter FastAPI ohne `--reload` starten, damit Codeänderungen die Verbindung nicht mitten in einer Bewegung neu starten. Für reine Entwicklungsarbeit kann `--reload` ergänzt werden; der MJPEG-Endpunkt endet spätestens nach zehn Sekunden, damit ein Reload nicht unbegrenzt auf einen alten Stream wartet.

Für denselben macOS-arm64-/Python-3.14-Stand gibt es einen Snapshot der installierten Python-Pakete unter `backend/requirements.macos-arm64-py314.lock`. Er pinnt Versionen, enthält aber keine Wheel-Hashes oder Modellgewichte. Die allgemeine `requirements.txt` bleibt für andere Plattformen offen.

Die App verwendet `.app-venv` für FastAPI und Bildmodelle. Die Roboterkomponente läuft als separater Prozess in `tele-test/.venv` mit LeRobot 0.7 und `placo`:

```bash
uv pip install --python tele-test/.venv/bin/python 'lerobot[feetech,placo-dep]'
```

Das offizielle SO-101-URDF samt Meshes wird beim ersten Verbinden aus [`lerobot/robot-urdfs`](https://huggingface.co/datasets/lerobot/robot-urdfs) in `.model-cache/huggingface` geladen; es ist im aktuellen Projektcache bereits vorhanden. Die bestehende LeRobot-Kalibrierung bleibt am ursprünglichen Pfad (standardmäßig `~/.cache/huggingface/lerobot/calibration/robots/so_follower/follower.json` für die ID `follower`); `HF_LEROBOT_CALIBRATION` kann das übergeordnete Kalibrierungsverzeichnis vorgeben. Mit `LEROBOT_PYTHON`, `LEROBOT_DATASET_DIR`, `LEROBOT_DATASET_KEY` und optional `urdf_path` im Verbindungs-API lassen sich weitere Pfade ändern. Der letzte erfolgreich verbundene Follower-Port wird in `.runtime/connection.json` gespeichert und beim nächsten Start vorgeschlagen; `SO101_FOLLOWER_PORT` hat Vorrang.

## Gazebo ohne Hardware

Die App kann statt des Followers einen simulierten SO-101 und seine Wrist-Kamera verwenden. Der Adapter erwartet Gazebo Sim mit ROS 2, `gz_ros2_control`, `/joint_states`, einen aktiven `JointTrajectoryController` für die sechs SO-101-Gelenke und ein nach ROS 2 gebrücktes Wrist-Kamerabild. Die lokale Bridge in `backend.gazebo_ros_gateway` liefert diese ROS-Daten an FastAPI; die Posesuche und die separate Aktionsausführung bleiben dieselben. Das Beispiel in `sim/` erzeugt aus dem offiziellen LeRobot-URDF ein Gazebo-Modell mit Controller und Wrist-Kamera sowie eine einfache Welt mit einer roten Spray-Platzhalterflasche. Die Wrist-Kamerapose orientiert sich an [veröffentlichten Kalibrierwerten](https://github.com/dhruvilmahidhariya/so101_ros2) eines modifizierten SO-101. Im Gazebo-Modus wird dieser Platzhalter anhand seiner roten Farbe segmentiert; bei echter Kamera bleibt YOLOE zuständig. Kamerapose und Objekt sind nur ein Startpunkt für den Simulationstest; ein Bildabgleich mit einem real aufgenommenen Spray kann wegen des Darstellungsunterschieds scheitern.

### Würfelbeispiel mit Wrist-Video

Unter `ROS PAI · Würfel (Wrist)` steht Episode 0 aus [rospai_sim_arm101_place_cubes_on_tray](https://huggingface.co/datasets/francocipollone/rospai_sim_arm101_place_cubes_on_tray) zur Verfügung. Die App verwendet nur die ersten 13 Sekunden des Wrist-Videos und die zugehörigen Aktionen; der statische Kamerastream wird nicht benötigt. Der Referenzzeitpunkt ist zunächst 3,0 s, das Aktionsende zunächst 6,0 s. Die Welt stammt aus [ros-physical-ai/demos](https://github.com/ros-physical-ai/demos/blob/main/pai_description/world/so_arm_table.sdf), das Roboter-Xacro und die Wrist-Kamerapose aus demselben Projekt. Zum erneuten Erzeugen der lokalen Dateien die beiden Quellprojekte unter `.model-cache/ros_pai_source/demos` und `.model-cache/ros_pai_source/ros2_so_arm` ablegen und ROS 2 laden:

```bash
git clone https://github.com/ros-physical-ai/demos .model-cache/ros_pai_source/demos
git clone https://github.com/ros-physical-ai/ros2_so_arm .model-cache/ros_pai_source/ros2_so_arm
.app-venv/bin/python -m sim.prepare_pai_cube
gz sim -r -s sim/generated/pai_cube_world.sdf
ros2 run robot_state_publisher robot_state_publisher sim/generated/so_arm101_pai_cube.urdf
ros2 run ros_gz_sim create -world pai_world -file sim/generated/so_arm101_pai_cube.urdf -name so101 -x 0 -y 0 -z 0
ros2 run controller_manager spawner joint_state_broadcaster -c /controller_manager
ros2 run controller_manager spawner so101_controller -c /controller_manager
ros2 run ros_gz_bridge parameter_bridge '/so101/wrist/image_raw@sensor_msgs/msg/Image[gz.msgs.Image'
/Library/Frameworks/Python.framework/Versions/3.11/bin/python3 -m backend.gazebo_ros_gateway --joint-suffix _joint
```

Gazebo, Publisher, Bridge und Gateway laufen in separaten Terminals. Das erzeugte URDF enthält nur den Wrist-Sensor und verwendet die veröffentlichte Wrist-Kameramontage `(0, 0,065, −0,03)` m. Die veröffentlichte Welt benötigt für `gz_ros2_control` ein zusätzliches Physics-Plugin; der Generator ergänzt es und deaktiviert die teure globale Beleuchtung. Der kleine rote Würfel ist in der veröffentlichten Welt **25 × 25 × 25 mm** groß; Kollisions- und Sichtgeometrie bleiben im erzeugten SDF unverändert. **Die Szenen-Startposen sind nicht nachweislich identisch:** Die sechs Gelenk-Startwerte stammen aus Episode 0 bei 3,0 s; die Roboterbasis steht hier bei X=0 statt beim X=0,38-m-Standard des veröffentlichten Launch-Files. Der Datensatz enthält keine episode-spezifische Weltdatei oder exakte Würfelpose. Deshalb wurde der kleine Würfel anhand der segmentierten 3-s-Wrist-Ansicht auf `(0,22, 0,11, 0,41)` m angenähert. `pai_cube_world.sdf` versetzt ihn für den Suchtest um 2 cm in X; `pai_cube_world_reference.sdf` enthält diese angenäherte Ausgangsposition. Die visuelle Kalibrierung beweist keine identische 3D-Startszene. Das Dataset verarbeitet die 640×480-Wrist-Kamera durch direktes Skalieren auf 480×480; der Live-Stream zeigt bei dieser Referenz dieselbe Bildgröße.

Die Kameraansicht zeigt nur den jeweils verarbeiteten Kameraframe. Bei erfolgreicher Segmentierung wird die Maske direkt in diesen Frame eingezeichnet; bei fehlender Maske bleibt das Kamerabild sichtbar. Mit SAM 2 wird höchstens ein Frame pro Sekunde verarbeitet.

Die Webapp erlaubt einen XYZ-Suchradius von 0,5–6 cm (Standard 3 cm) und einen Rollradius von 0 oder ±2–30° (Standard ±15°). Die Suche verwendet standardmäßig Masken-IoU ≥ 0,90 sowie das eingestellte LPIPS- und Größenlimit. Der größte relative Fehler bestimmt die nächste Bewegungsart. Roll-Proben zählen zum selben Budget von zehn Messungen. Im früheren Gazebo-Test mit absichtlich strengem LPIPS-Limit 0,03 sank LPIPS durch etwa +2° Roll von 0,060 auf 0,042; weil das Limit unerreicht blieb, gab die Suche auch nach zehn Versuchen keine Aktion frei. Ein Treffer wird mit einem zweiten Bild bestätigt. Nach zehn Versuchen ohne bestätigten Treffer bleibt die Aktion gesperrt. Im lokalen Test mit 2 cm Würfelversatz stieg die IoU in drei Versuchen von 0,218 über 0,366 auf **0,949**; der Schwerpunktabstand sank auf **0,44 %**. Danach wurden die 151 Demo-Aktionen aus Sekunde 3–6 relativ zur gefundenen Pose ausgeführt. Beim Schließen wartet Gazebo, bis der gemessene Greiferwinkel stabil ist; ein Kontakt kann den vollständig geschlossenen Winkel verhindern. Der Würfel stieg dabei von etwa **z=0,405 m auf z=0,496 m** und blieb auch bei einer späteren Messung erhöht. Das belegt diesen lokalen Griff, nicht die Übereinstimmung mit der unbekannten Original-Würfelpose oder die Erfolgsquote in anderen Szenen.

**Letzte Konfiguration laden & verbinden** stellt die zuletzt im Browser gewählten Verbindungsdaten, Demo-Episode, Video-URL, Kamera und Suchparameter wieder her und verbindet erneut. Eine laufende Roboteraufgabe wird dabei gestoppt und ihre Freigabe abgewartet; die Oberfläche zeigt den jeweiligen Schritt und meldet Zeitüberschreitungen. Das Video wird erst nach der Roboterverbindung geladen, damit ein langsamer Download sie nicht aufhält. Auch normales **Verbinden** startet die SO-101-Kamera mit dem gewählten Index. Ein lokal ausgewähltes Video ohne Zuordnung zu einem bekannten Datensatz muss der Browser nach einem Neustart erneut auswählen lassen. Bei drei XYZ-Zielen ohne messbare Bewegung meldet die Suche einen blockierten Suchweg als erfolglosen Versuch; sie gibt die Demo-Aktion dabei nicht frei. Die Suche probiert derzeit XYZ, radiale Ansichten und Wrist-Roll, aber keine unabhängige Yaw-Drehung.

### Gelenksprünge beim relativen Abspielen

Der LeRobot-Adapter begrenzt jeden Gelenkbefehl auf 8 Einheiten Abstand zum vorherigen Befehl (Arm: Grad; Greifer: dessen Kommandowert). Vor der Ausführung wird nun der **gesamte relative Demoabschnitt** geplant. Pro Frame bleiben mehrere IK-Lösungen im Kandidatenpfad; die Auswahl berücksichtigt die Gelenkbewegung über alle Frames. Übergänge werden an Zwischenposen auf Gelenkgrenzen, Endeffektorpfad und neue Selbstkollisionen zwischen nicht benachbarten Gliedern geprüft. Größere, gültige Übergänge werden in Befehle mit je höchstens 8 Einheiten zerlegt und beim Abspielen zeitlich gestreckt. Gibt es keinen gültigen Pfad, wird vor dem ersten Aktionsbefehl mit Aktionsnummer und Ursache abgebrochen. Nach einem reinen Planungsfehler bleibt der visuelle Treffer für einen erneuten Versuch erhalten. Die URDF-Prüfung enthält keine Kollisionen mit Tisch und Objekt; deren Geometrie müsste für eine vollständige Kollisionsprüfung ebenfalls in den Planer aufgenommen werden.

Die IK bevorzugt zunächst eine genaue Ausrichtung. Verfehlt diese Lösung die Zielposition um mehr als 5 mm, versucht sie niedrigere Orientierungsgewichte und behält nur Lösungen, die weiterhin innerhalb von 5 mm Position und 20° Ausrichtung liegen. Ein Fehler „Zielpose nicht erreichbar“ bezeichnet daher die vollständige **Endeffektorpose** an dieser Aktion und beweist allein nicht, dass das Objekt außerhalb der Reichweite liegt. Die Fehlermeldung enthält bei einem solchen Abbruch Positions- und Winkelfehler der besten geprüften Lösung.

Beim 3–6-s-Würfelabschnitt lief die vollständige Vorplanung von der Gazebo-Startpose und einer gefundenen Pose durch. Der früher gemeldete 8,5°-Schritt am Ellbogen von Aktion 139 erfordert damit keine manuell angepasste Toleranz mehr. Der zuvor getestete 3–6-s-Abschnitt führte 151 Aktionen aus und hob `cube_small` etwa 9,1 cm an.

### Würfelposition von Hand ändern

Die editierbare Szene liegt in `sim/pai_cube/world.sdf`. Im Modell `<model name="cube_small">` bestimmt `<pose>x y z roll pitch yaw</pose>` die Würfelpose in **Metern und Radiant**. Beispiel: `<pose>0.22 0.11 0.41 0 0 0.06</pose>`. `sim/prepare_pai_cube.py` übernimmt diese Pose als Referenz und addiert für `sim/generated/pai_cube_world.sdf` den Testversatz von **+0,02 m in X**. `sim/generated/pai_cube_world_reference.sdf` enthält die Pose ohne Versatz.

Nach einer Änderung die Welt mit `.app-venv/bin/python -m sim.prepare_pai_cube` neu erzeugen und Gazebo mit der generierten Welt neu starten. Der Button **Arm und Würfel zurücksetzen** lädt zuerst die Gelenkpose des gewählten Referenzframes und setzt danach `cube_small` auf die Pose aus `sim/generated/pai_cube_world.sdf`. Änderungen direkt in der generierten Datei funktionieren für den laufenden Reset, werden aber beim nächsten Generieren überschrieben. Der Button setzt nur beim Datensatz **ROS PAI · Würfel (Wrist)** auch den Würfel zurück.

Der Button **Würfel zufällig versetzen** erscheint nur bei diesem Gazebo-Datensatz. Er setzt `cube_small` auf eine zufällige Position 1–3 cm in X/Y-Richtung von der Startpose aus `sim/generated/pai_cube_world.sdf` entfernt; die Höhe und Drehung bleiben gleich. Der Versatz wird angezeigt und ein alter Posentreffer verworfen. Für einen neuen Versuch die Reihenfolge **Arm und Würfel zurücksetzen → Würfel zufällig versetzen → Pose suchen → Aktion ausführen** verwenden. Das SDF auf der Festplatte wird durch den Button nicht geändert.

### Installation auf Apple Silicon

Für die Simulation mit ROS 2 Jazzy wird **Gazebo Harmonic** verwendet. Ein [Community-Homebrew-Paket für ROS 2 Jazzy](https://github.com/idesign0/homebrew-ros2) enthält laut Anbieter auch Harmonic, `ros_gz_bridge` und `gz_ros2_control`. Es verlangt [Python 3.11 von python.org](https://www.python.org/downloads/macos/) unter `/Library/Frameworks/Python.framework/Versions/3.11/`; Homebrew-Python ersetzt diesen Interpreter für das Paket nicht. Nach der Python-Installation:

```bash
brew tap idesign0/ros2
brew tap osrf/simulation
brew trust idesign0/ros2
brew trust osrf/simulation
brew install ros2-jazzy
/Library/Frameworks/Python.framework/Versions/3.11/bin/python3 -m pip install empy==3.3.4 lark==1.1.1 catkin_pkg netifaces osrf-pycommon PyYAML packaging psutil typeguard jinja2 lxml numpy argcomplete typing_extensions filelock
source "$(brew --prefix)/opt/ros2-jazzy/setup.zsh"
ros2 --help
gz sim --help
```

Das Paket ist ein Drittanbieter-Build. Auf dem hier geprüften Rechner starten ROS 2 Jazzy und Gazebo Harmonic nach Installation des Python-3.11-Frameworks von python.org. Ein Python-3.11-Interpreter aus `uv` genügt dafür nicht, weil Gazebo die Framework-Bibliothek direkt lädt. Die Beispielwelt und das erzeugte Roboter-URDF wurden mit `gz sdf -k` geprüft. Falls `gz sim` einen Ruby-/DYLD-Ladefehler meldet, vor dem ROS-Setup `export PATH="$(brew --prefix ruby)/bin:$PATH"` setzen. Der [offizielle ROS-2-Weg für macOS](https://docs.ros.org/en/jazzy/Installation/Alternatives/macOS-Development-Setup.html) ist ein Build aus dem Quellcode. Gazebo allein lässt sich auch [offiziell per Homebrew](https://gazebosim.org/docs/all/install_osx/) installieren; dessen aktuelles Jetty-Paket passt jedoch nicht automatisch zu Jazzy/Harmonic. Für die reproduzierbarste Kombination eignet sich Ubuntu 24.04 mit ROS 2 Jazzy und Gazebo Harmonic.

### Beispielsimulation starten

Auf Ubuntu werden ROS 2 Jazzy, `ros-jazzy-ros-gz`, `ros-jazzy-gz-ros2-control` und `ros-jazzy-ros2-controllers` benötigt. Unter macOS das ROS-2-Setup vor jedem der folgenden ROS-/Gazebo-Terminals laden. Im Projektverzeichnis zuerst das Gazebo-URDF vorbereiten:

```bash
.app-venv/bin/python sim/prepare_gazebo.py
```

Dann in getrennten Terminals (jeweils im Projektverzeichnis und mit geladenem ROS-2-Setup):

```bash
gz sim -r sim/world.sdf
```

Auf macOS Gazebo stattdessen gemäß [Gazebo-Anleitung](https://gazebosim.org/docs/harmonic/) mit Server und GUI in zwei Terminals starten: `gz sim -r -s sim/world.sdf` und `gz sim -g`. Danach den Arm spawnen und die Controller aktivieren:

```bash
ros2 run ros_gz_sim create --world oneshot --file "$PWD/sim/generated/so101_gazebo.urdf" --name so101 --z 0.75
```

In einem weiteren Terminal den `robot_description`-Publisher laufen lassen. `gz_ros2_control` wartet auf dieses Topic, bevor der Controller-Manager verfügbar wird:

```bash
ros2 run robot_state_publisher robot_state_publisher sim/generated/so101_gazebo.urdf
```

Danach die Controller aktivieren:

```bash
ros2 run controller_manager spawner joint_state_broadcaster -c /controller_manager
ros2 run controller_manager spawner so101_controller -c /controller_manager
```

Kamerabild von Gazebo nach ROS 2 übertragen und das lokale Gateway starten (separate Terminals):

```bash
ros2 run ros_gz_bridge parameter_bridge '/so101/wrist/image_raw@sensor_msgs/msg/Image[gz.msgs.Image'
```

```bash
python3 -m backend.gazebo_ros_gateway
```

Auf macOS für den Gateway-Prozess den Python-3.11-Interpreter des ROS-Pakets verwenden: `/Library/Frameworks/Python.framework/Versions/3.11/bin/python3 -m backend.gazebo_ros_gateway`. Mit `ros2 topic echo /joint_states --once`, `ros2 topic echo /so101/wrist/image_raw --once` und `ros2 control list_controllers` prüfen, ob Zustände, Bild und beide Controller ankommen. Danach FastAPI und React wie oben in ihren **eigenen** Python-/Node-Umgebungen starten. In der App **Gazebo / ROS 2** wählen, mit `http://127.0.0.1:8765` verbinden und **Gazebo-Aktionsdemo** als Datensatz wählen. Bei Sekunde 1 den Frame übernehmen, **Referenzpose laden**, **Pose suchen** und nach Treffer **Aktion ausführen** klicken. Der [Test mit Gazebo-Wrist-Video, 2 cm Objektversatz und 21 ausgeführten Aktionen](examples/README.md) enthält Video, Messwerte und Wiederholungsanleitung. Mit `python3 -m sim.set_spray_offset --cm 2` lässt sich der Spray in der laufenden Gazebo-Welt gezielt verschieben; `--cm 0` stellt ihn zurück. Die Referenz muss aus genau derselben Kamerakonfiguration stammen.

## Aktionspakete (ohne Video)

Für den Einsatz auf einem anderen Rechner lässt sich eine einzelne Aktion aus einem LeRobot-Datensatz als kleines Paket (etwa 100 KB) exportieren:

```bash
.app-venv/bin/python -m backend.export_action tele-test/bottle1_20261130_001651 exports/bottle1_lift --reference-s 7.42 --prompt "bottle"
```

Das Paket enthält `manifest.json` (Quelle, Roboter, Gelenknamen, Zeitbereich, Prompt, Referenzobjekt), `actions.parquet` (Gelenkaktionen und -stellungen vom Referenzzeitpunkt bis `--end-s`, standardmäßig bis zum Episodenende) sowie `reference/mask.png` und `reference/object.png` (Objekt auf Weiß, Eingabe für LPIPS). Mit `--with-frame` kommt der Referenzframe als JPEG dazu. Segmentiert wird mit demselben Code wie in der App, mit gesetztem `YOLOE_URL` auf dem Server; bei einer YOLOE-Konfidenz unter 0,25 warnt das Skript.

Die App listet alle Pakete in `exports/` (oder `ACTION_PACKAGES_DIR`) unter **Aktionspaket**. **Paket laden** übernimmt Referenzobjekt, Referenzpose und Aktionsende; Suche und Ausführung brauchen danach weder Video noch Datensatz.

## Pose suchen und Demonstrationsbewegung ausführen

Der Bildabgleich ist in drei Stellen aufgeteilt: `backend.visual_matching` berechnet IoU, Schwerpunkt, scheinbare Größe und Perspektivabstand; `backend.pose_search.VisualMatchPolicy` entscheidet anhand dieser Werte über Fehlergröße, Bewegungsart, Bewertung und Treffer; `search_pose_visual` erzeugt die tatsächlichen XYZ-, radialen und Roll-Versuche. `MetricProviders` erlaubt den Austausch einzelner Bildmetriken bei unveränderten API-Feldern für die Webapp. Für Metriken mit anderen Feldnamen kann `feature_adapter` die Ergebnisse auf die fünf Suchmerkmale Schwerpunkt-X/-Y, logarithmische Größe, Perspektivabstand und Überlappung abbilden.

Die aktive Suche `backend.pose_search.search_pose_visual` wertet Masken-IoU und normierte Schwerpunktdistanz für die Bildposition, LPIPS auf normierten Objektbildern für die Perspektive und das Verhältnis der Maskenflächen für die scheinbare Größe aus. Die App startet mit IoU ≥ 0,9, Schwerpunktdistanz ≤ 0,02, LPIPS ≤ 0,12 und `|log(Größenverhältnis)| ≤ 0,1`. IoU, LPIPS und Größenlimit lassen sich in der App anpassen.

Berührt die Objektmaske den Bildrand nur auf höchstens 15 % ihrer sichtbaren Seitenlänge, darf diese Ansicht weiter für den Abgleich verwendet werden. Das gilt auch bei längerem Randkontakt, wenn IoU, Schwerpunkt, Größe und LPIPS bereits übereinstimmen. Bei stärkerem Randkontakt mit Bildfehler oder fehlender Startsegmentierung probiert die Suche innerhalb des normalen Zehn-Posen-Budgets bis zu sechs XYZ-Schritte von höchstens 4 mm, um das Objekt vollständig ins Bild zu bringen. Diese Proben bleiben innerhalb des eingestellten Suchradius. Wenn keine vollständig sichtbare Ansicht erreichbar ist, kann sie von der besten noch segmentierten Teilansicht aus weitersuchen; ein stark angeschnittenes Objekt allein bestätigt keinen Treffer.

Die Suche vergleicht die Überschreitung von IoU-, Schwerpunkt-, Größen- und LPIPS-Grenze relativ zu deren jeweiligen Toleranzen. Der größte Fehler bestimmt die nächste Bewegungsart. Bei IoU-, Schwerpunkt- oder Größenfehler probiert sie XYZ-Bewegungen; deren Bewertung verwendet IoU, Schwerpunkt und Größe. Bei überwiegendem LPIPS-Fehler probiert sie Wrist-Roll, auch wenn die anderen Werte noch nicht vollständig passen. Falls frühere XYZ-Proben eine verlässliche Tiefenrichtung ergeben haben, kann sie außerdem kleine radiale Schritte auf der lokalen Ebene senkrecht dazu versuchen; diese bewertet sie nach **LPIPS, IoU, Schwerpunkt und Größe**. Nach einer Rollprobe wird der größte Fehler erneut bestimmt, sodass die Suche bei verschlechterter Maske zu XYZ zurückkehren kann. Objekt oder Szene sind dafür nicht fest im Code hinterlegt.

Höchstens **10 unterschiedliche Posen** werden gemessen, jede höchstens **3 cm** von der Ursprungspose entfernt; XYZ-Versuche liegen mindestens 1 mm auseinander. Nach jeder Bewegung wartet die Suche 0,25 s. Bei einer **reinen Roll-Drehung** zählt für Bewertung und Treffer ausschließlich LPIPS; die anderen Werte können dabei abweichen. Auch dieser Treffer wird mit einem zweiten Frame anhand von LPIPS bestätigt. Bei einem radialen Versuch müssen LPIPS, IoU, Schwerpunkt und Größe passen. Die Webapp zeigt während der Suche das zuletzt ausgewertete Kamerabild und aktualisiert diese Werte nach jeder Messung. Andernfalls fährt der Adapter zur besten gemessenen Pose zurück. Die alte TuRBO-Funktion bleibt als unabhängiger Algorithmus im Modul, wird aber vom Suchbutton nicht aufgerufen.

Die Perspektivphase verändert XYZ auf einer lokalen Tangentialebene und Wrist-Roll. Eine exakte 3D-Kreisbahn mit aktiver Pitch-/Yaw-Nachführung ist ohne Schätzung des Objektzentrums und kalibrierte Kamera noch nicht möglich. Ein Treffer samt Gelenkzustand bleibt im Backend für den separaten Button **Aktion ausführen** gespeichert. `start_s` und `end_s` wählen dann einen Abschnitt aus den aufgezeichneten Gelenkaktionen; zum Beispiel `8.67` bis `9.5` im realen Datensatz oder `1.0` bis `3.0` in der Gazebo-Aktionsdemo. Vor dem Senden wird die gesamte Bewegung **relativ zur gefundenen Endeffektorpose** mit IK neu geplant: `T_ziel = T_gefunden × inverse(T_demo_start) × T_demo_aktion`. Auch der Greifer folgt seiner Änderung gegenüber dem Demonstrationsstart. Unerreichbare Posen, große Gelenksprünge und Grenzüberschreitungen brechen die Planung ab, bevor ein Aktionsbefehl gesendet wird. Der Roboter muss noch an der gefundenen Pose und Gelenkstellung stehen; nach der Ausführung wird der Treffer verbraucht.

Für die reale XYZ-Suche hält der Worker die gemessene Kameraausrichtung und den Rollwinkel vom Suchbeginn als festes IK-Ziel über alle Versuche und Nachkorrekturen. Die Zwischenschritte betragen höchstens 2 mm. Nach jedem Befehl wartet der Worker auf ruhige Gelenkmessungen, bevor er die Ausrichtung prüft oder den nächsten Schritt sendet. Geplante und gemessene Ausrichtung dürfen nach dem Einregeln höchstens 5° abweichen. Bei größerer Abweichung plant er von den tatsächlichen Gelenkwerten neu; unerreichbare Kandidaten werden verworfen. Während der Motorenbewegung kann die Orientierung kurzzeitig schwanken, weil die einzelnen Servos nicht als synchronisierte kartesische Bahn geregelt werden.

Die Web-API trennt die Schritte über `POST /api/robot/search` (`threshold` für LPIPS, `min_iou`, `max_scale_error`) und `POST /api/robot/execute` (`end_s`). Eine segmentierte externe Bild- oder Videoreferenz darf für die Posensuche verwendet werden; die Aktionsausführung verlangt einen Demonstrationsframe mit Gelenkaktionen. Die mitgelieferte Gazebo-Aktionsdemo darf ausschließlich im Gazebo-Modus ausgeführt werden. Ein neues Referenzbild oder Trennen des Roboters verwirft den Treffer.

`backend.so101_worker` verwendet LeRobots `SOFollower` für Motorbefehle und `RobotKinematics` für FK/IK am `gripper_frame_link`. Kartesische Schritte werden zunächst in 2-mm-Teilziele zerlegt; bei einer blockierten ersten Teilbewegung werden 1 mm und 0,5 mm geprüft. Jeder geplante Gelenkschritt und sein Zwischenpfad werden vor der Bewegung geprüft. Eine erreichbare Teilstrecke kann die Bildsuche anhand der tatsächlich gemessenen Pose bewerten. Stark angeschnittene Objektmasken werden ausschließlich für Sichtbarkeitsproben verwendet; wenn keine sichere Sicht hergestellt werden kann, stoppt die Suche ohne Treffer. Das ersetzt keine Kollisionsprüfung gegen Tisch, Spray und Umgebung. Der Abschnitt von 1,0 bis 3,0 s der Gazebo-Aktionsdemo wurde nach einem 1-cm-Objektversatz in der Simulation erfolgreich relativ ausgeführt. Der reale Abschnitt von 8,67 bis 9,5 s wurde bisher nur rechnerisch geprüft, nicht an Hardware ausgeführt. Die Beispielschwelle `0.12` ist für reale Bilder nur ein Platzhalter.

Nach jedem XYZ-Zwischenschritt prüft der Worker die gemessene Werkzeugposition gegen die geplante Bewegungsrichtung. Bei mehr als 3 mm Querabweichung wartet er höchstens 0,8 s auf denselben Gelenkbefehl; bleibt die Abweichung bestehen, sendet er die gemessene Gelenkpose als Halteziel und stoppt die Suche mit einer Pfadfehlermeldung. Auch eine Sichtbarkeitsprobe, die ihr XYZ-Ziel um mehr als 5 mm verfehlt, beendet die Suche. So kann eine X-Korrektur nicht als Fortschritt gelten, wenn der reale Arm stattdessen nach unten sinkt.

## Verwendung

1. Links den **Episodenindex** wählen (Vorgabe `0`), **LeRobot-Video laden**, zur gewünschten Zeit springen oder die Startzeit eingeben und **Frame als Referenz übernehmen** klicken. Alternativ eine lokale Videodatei, eine direkte MP4-, WebM- oder MOV-URL oder einen Hugging-Face-Dataset-Dateilink mit `/blob/` unter **Video-URL → URL öffnen** laden. Hugging-Face-Dateilinks werden automatisch in Download-Links umgewandelt. URL-Videos werden für die Frame-Übernahme bis maximal 512 MiB pro Datei in `.model-cache/url-videos` zwischengespeichert; der Cache ist auf 2 GiB begrenzt. Lokale/private URL-Ziele und Weiterleitungen dorthin werden abgewiesen. Die Buttons **Video** und **Referenzbild** bleiben über der gemeinsamen Bildfläche sichtbar. Ein lokal ausgewähltes oder per URL geladenes Video wird anhand seines vollständigen Inhalts mit den bekannten LeRobot-Videodateien verglichen. Bei exakter Übereinstimmung werden Episode, Zeitbasis und Gelenkaktionen automatisch verknüpft; die App zeigt dies unter dem Video an.
2. Rechts **Kamera** oder **Video** wählen. Bei Kamera den OpenCV-Index des SO-101-USB-Kamerafeeds eingeben (meist `0` oder `1`) und **Kamera verbinden** klicken. Alternativ `SO101_CAMERA_INDEX=1` vor dem Backend-Start setzen.
3. Für einen Test ohne Kamera rechts **Video → Testvideo auswählen** klicken. Im einzigen Videoplayer zum gewünschten Startzeitpunkt springen (beim Spray etwa 8,7 s) und **Tracking mit YOLOE starten** klicken. Die grüne Maske erscheint direkt auf dem Video. Mit **+1 s** oder **Automatisch durchgehen** werden jeweils um eine Videosekunde versetzte Frames analysiert. Die automatische Verarbeitung lässt sich stoppen. Nach manuellem Spulen erneut **Tracking mit YOLOE starten** klicken.
4. Als englische Objektbeschreibung für YOLOE `spray bottle` verwenden. Rechts kann **SAM 2.1 Tiny · 1 Frame/s** ein- und ausgeschaltet werden. Direkt unter dem SO-101-Bild stehen live Masken-IoU, Schwerpunktdistanz mit Δx/Δy, LPIPS und Größenähnlichkeit. Die Schwerpunktdistanz ist die euklidische Distanz der auf Bildbreite und Bildhöhe normierten Mittelpunkte; für XYZ- und radiale Treffer gelten höchstens 2 %. LPIPS vergleicht die größenbereinigten Objektbilder auf weißem Hintergrund; die Größenähnlichkeit nutzt die ursprünglichen Maskenflächen.
5. Für die reale Ausführung oben neben der Objektbeschreibung den Follower-Port eingeben und **Verbinden** klicken. Nach Wahl eines Demonstrationsframes rechts **Referenzpose laden** klicken: Der Arm fährt die sechs aufgezeichneten Gelenkwerte in Schritten von höchstens 7 Einheiten an und wartet auf die gemessene Zwischenpose. Scheitert das Laden oder ein XYZ-Suchschritt, bleibt **Pose suchen** gesperrt, bis die Referenzpose erreicht wurde oder **Nach fehlgeschlagener Bewegung ausdrücklich ab aktueller Pose suchen** aktiviert wird. Die Auswahl muss nach jedem weiteren Bewegungsfehler erneut getroffen werden. XYZ-Wegpunkte beginnen bei 4 mm und werden nur bei blockierter Planung auf 2 oder 1 mm verkleinert; nach jedem gesendeten Schritt muss der gemessene Gelenkzustand bis auf 0,5° am Ziel liegen und ruhig sein. Die Suche stellt Roll und Greiferöffnung des Referenzframes ein. Nach einem Treffer separat **Aktion ausführen** klicken. Mit **Stoppen** wird eine laufende Bewegung nach dem gerade gesendeten Einzelschritt unterbrochen.

Bewegungsdaten stehen lokal in `.runtime/motion-diagnostics.jsonl` und über `/api/robot/diagnostics` bereit. Das Protokoll enthält Soll-/Ist-Gelenke, die Pose des `gripper_frame_link` und Suchmesswerte. Eine reale Kamerapose wird nur ausgegeben, wenn `SO101_TOOL_TO_CAMERA` als gemessene starre 4×4-Transformation von `gripper_frame_link` zum optischen Kamerarahmen gesetzt ist (Kamera-`+Z` zeigt nach vorn). Dann begrenzt die XYZ-IK die Abweichung dieser Blickrichtung auf 5°; Drehung um die Blickachse wird im Bildvergleich bewertet. Ohne diese Kalibrierung bleibt die volle Werkzeugausrichtung die konservative Näherung. Die Transformation gilt nur bei einer starren Kamera am Greifer; sitzt die Kamera vor dem Rollgelenk, muss ihr eigenes Kettenglied in der Kinematik modelliert werden. Die Standard-URDF enthält die konkrete Montage einer realen Wrist-Kamera nicht.

Bei eingeschaltetem SAM 2 wird höchstens ein Frame pro Sekunde an das Modell gegeben. Die Kamera wird fortlaufend ausgelesen, damit der neueste Frame verwendet wird. Beim Testvideo wird genau eine Videosekunde weitergesprungen, sobald der vorherige Frame verarbeitet ist. Wenn die Modellrechnung länger als eine Sekunde dauert, sinkt die tatsächliche Verarbeitungsrate. Die erste Erkennung und das Laden der Modelle dauern länger. Der Tracking-Zustand wird beim Kamerawechsel, Pausieren, Auswählen eines neuen Testvideos und Wechsel des Objektprompts zurückgesetzt. SAM 2 und LPIPS verwenden auf dem Mac Metal/MPS, sofern PyTorch es bereitstellt, sonst die CPU.

YOLOE Nano segmentierte den Spray im gespeicherten Zielbild bei 8,67 s korrekt; der vorherige Vordergrundsegmentierer wählte die Tischkante. Bei mehreren gleich benannten Objekten nimmt die App derzeit die Erkennung mit der höchsten Konfidenz. Bei sehr naher Ansicht kann auch YOLOE das Objekt verlieren. SAM 2 benötigt eine zuverlässige Startmaske und kann bei großen Bewegungen zwischen den verarbeiteten Frames oder längerer Verdeckung driften. Vor einer Regelung sollten die Masken und die LPIPS-Werte bei kleinen Kamerabewegungen geprüft werden. Das Größenverhältnis ist nur bei gleichem Objekt, gleicher Kamera und ähnlicher Ansicht ein Näherungswert für den Tiefenfehler.

### Test am vorhandenen Video

```bash
PYTHONPATH=. .app-venv/bin/python -m backend.evaluate_sam2
```

Der Test nimmt Frame 260 bei 8,67 s als Start und danach einen Frame pro Sekunde bis etwa 35 s. Er schreibt `reference_images/sam2_1fps_contact_sheet.jpg` und `reference_images/sam2_1fps_metrics.csv`. Auf einem Apple M4 wurde der sichtbare Spray auch nach dem Ausfall der YOLOE-Erkennung bei etwa 12 s weiter segmentiert. Die 26 Folgeframes brauchten auf MPS 0,54–1,26 s pro Frame (Median 1,16 s); ein fester 1-Hz-Takt wurde damit nicht durchgehend erreicht. Die Flächenkurve ist nur ein Messsignal, kein verlässlicher Nachweis für einen gelungenen Griff.

Die ursprünglichen Port-, Kalibrierungs-, Aufnahme- und Segmentierungsnotizen stehen in [Labor- und Projektnotizen](docs/lab-notes.md).
