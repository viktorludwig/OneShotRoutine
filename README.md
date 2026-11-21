# OneShot Visual Compare

Kleine lokale React/FastAPI-App für den Vergleich eines Trainingsframes mit der SO-101-Kamera oder einem Testvideo. YOLOE Nano findet den Gegenstand per Textprompt im Startbild; SAM 2.1 Tiny verfolgt seine Maske über die weiteren Frames. Die App zeigt Objektfläche, Bounding Box, normierte Objektansichten, LPIPS-Abstand und das Verhältnis der unnormierten Objektgrößen. Nach explizitem Verbinden und Starten kann sie den SO-101 bewegen.

## Starten

Python 3.10+ und Node.js 20+ werden benötigt. Im Projektverzeichnis:

```bash
python3 -m venv .app-venv
source .app-venv/bin/activate
pip install -r backend/requirements.txt
uvicorn backend.app:app --reload --host 127.0.0.1 --port 8000
```

In einem zweiten Terminal:

```bash
cd frontend
npm install
npm run dev
```

Die Oberfläche ist unter <http://127.0.0.1:5173> erreichbar. Vite und FastAPI lauschen nur auf `127.0.0.1`. Beim ersten Segmentieren lädt YOLOE das Nano-Modell (etwa 11 MB) und für neue Textprompts einen Textencoder (etwa 242 MB). SAM 2.1 Tiny lädt beim ersten Aktivieren seine Gewichte (etwa 149 MB). LPIPS lädt beim ersten Vergleich die SqueezeNet-Gewichte. Die Gewichte liegen in `.model-cache`.

Für denselben macOS-arm64-/Python-3.14-Stand gibt es einen Snapshot der installierten Python-Pakete unter `backend/requirements.macos-arm64-py314.lock`. Er pinnt Versionen, enthält aber keine Wheel-Hashes oder Modellgewichte. Die allgemeine `requirements.txt` bleibt für andere Plattformen offen.

Die App verwendet `.app-venv` für FastAPI und Bildmodelle. Die Roboterkomponente läuft als separater Prozess in `tele-test/.venv` mit LeRobot 0.7 und `placo`:

```bash
uv pip install --python tele-test/.venv/bin/python 'lerobot[feetech,placo-dep]'
```

Das offizielle SO-101-URDF samt Meshes wird beim ersten Verbinden aus [`lerobot/robot-urdfs`](https://huggingface.co/datasets/lerobot/robot-urdfs) in `.model-cache/huggingface` geladen; es ist im aktuellen Projektcache bereits vorhanden. Mit `LEROBOT_PYTHON`, `LEROBOT_DATASET_DIR`, `LEROBOT_DATASET_KEY` und optional `urdf_path` im Verbindungs-API lassen sich die Pfade ändern. Der Follower-Port ist in der App leer, bis er eingegeben oder über `SO101_FOLLOWER_PORT` vorgegeben wird.

## Gazebo ohne Hardware

Die App kann statt des Followers einen simulierten SO-101 und seine Wrist-Kamera verwenden. Der Adapter erwartet Gazebo Sim mit ROS 2, `gz_ros2_control`, `/joint_states`, einen aktiven `JointTrajectoryController` für die sechs SO-101-Gelenke und ein nach ROS 2 gebrücktes Wrist-Kamerabild. Die lokale Bridge in `backend.gazebo_ros_gateway` liefert diese ROS-Daten an FastAPI; die Posesuche und die separate Aktionsausführung bleiben dieselben. Das Beispiel in `sim/` erzeugt aus dem offiziellen LeRobot-URDF ein Gazebo-Modell mit Controller und Wrist-Kamera sowie eine einfache Welt mit einem roten Zylinder als Spray-Platzhalter. Im Gazebo-Modus wird dieser Platzhalter anhand seiner roten Farbe segmentiert; bei echter Kamera bleibt YOLOE zuständig. Kamerapose und Objekt sind nur ein Startpunkt für den Simulationstest; ein Bildabgleich mit einem real aufgenommenen Spray kann wegen des Darstellungsunterschieds scheitern.

### Installation auf Apple Silicon

Für die Simulation mit ROS 2 Jazzy wird **Gazebo Harmonic** verwendet. Ein [Community-Homebrew-Paket für ROS 2 Jazzy](https://github.com/idesign0/homebrew-ros2) enthält laut Anbieter auch Harmonic, `ros_gz_bridge` und `gz_ros2_control`. Es verlangt [Python 3.11 von python.org](https://www.python.org/downloads/macos/) unter `/Library/Frameworks/Python.framework/Versions/3.11/`; Homebrew-Python ersetzt diesen Interpreter für das Paket nicht. Nach der Python-Installation:

```bash
brew tap idesign0/ros2
brew tap osrf/simulation
brew trust idesign0/ros2
brew trust osrf/simulation
brew install ros2-jazzy
/Library/Frameworks/Python.framework/Versions/3.11/bin/python3 -m pip install empy==3.3.4 lark==1.1.1 catkin_pkg netifaces osrf-pycommon PyYAML packaging psutil typeguard jinja2 lxml numpy argcomplete typing_extensions
source "$(brew --prefix)/opt/ros2-jazzy/setup.zsh"
ros2 --help
gz sim --help
```

Das Paket ist ein Drittanbieter-Build; auf diesem Rechner konnte es nicht getestet werden. Der [offizielle ROS-2-Weg für macOS](https://docs.ros.org/en/jazzy/Installation/Alternatives/macOS-Development-Setup.html) ist ein Build aus dem Quellcode. Gazebo allein lässt sich auch [offiziell per Homebrew](https://gazebosim.org/docs/all/install_osx/) installieren; dessen aktuelles Jetty-Paket passt jedoch nicht automatisch zu Jazzy/Harmonic. Für die reproduzierbarste Kombination eignet sich Ubuntu 24.04 mit ROS 2 Jazzy und Gazebo Harmonic.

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

Auf macOS für den Gateway-Prozess den Python-3.11-Interpreter des ROS-Pakets verwenden: `/Library/Frameworks/Python.framework/Versions/3.11/bin/python3 -m backend.gazebo_ros_gateway`. Mit `ros2 topic echo /joint_states --once`, `ros2 topic echo /so101/wrist/image_raw --once` und `ros2 control list_controllers` prüfen, ob Zustände, Bild und beide Controller ankommen. Danach FastAPI und React wie oben in ihren **eigenen** Python-/Node-Umgebungen starten. In der App **Gazebo / ROS 2** wählen, mit `http://127.0.0.1:8765` verbinden, den Trainingsframe übernehmen und **Startpose laden** klicken. Anschließend können **Pose suchen** und nach einem Treffer **Aktion ausführen** getestet werden. Die Kamera ist im Beispiel grob an `wrist_link` befestigt; ihre Montage in `sim/prepare_gazebo.py` muss für einen aussagekräftigen Vergleich an die reale Kameraperspektive angepasst werden.

## Pose suchen und Demonstrationsbewegung ausführen

`backend.pose_search.search_pose_turbo` implementiert eine vereinfachte sequentielle TuRBO-1-Variante mit lokalem Matérn-GP, festen Kernelparametern, Thompson-Sampling und angepasster Trust Region. Die aktuelle Endeffektorposition ist Versuch 1. Insgesamt werden höchstens **10 Posen** gemessen; jede liegt höchstens **3 cm euklidisch** von dieser Ursprungspose entfernt. Bereits gemessene Posen werden mit mindestens 1 mm Abstand vermieden. Nach jeder Bewegung wartet die Suche 0,25 s auf ein ruhigeres Bild. Ein Treffer unter der Schwelle wird mit einem zweiten Bild bestätigt. Sonst fährt der Adapter zur besten gemessenen Pose zurück. Die GP-Diagonale enthält einen Rauschterm von `1e-2` für schwankende Bildmessungen.

`backend.app.measure_current_distance()` nimmt für jeden Versuch ein frisches Kamerabild auf. Der Suchwert ist `LPIPS + 0,2 × |log(Größenverhältnis)|`; der zweite Term liefert das Tiefensignal, das die Normierung der Objektbilder entfernt. Ein verlorenes Objekt bricht die Suche mit Fehler ab. Die Schwelle bezieht sich auf **diesen kombinierten Abstand** und muss anhand realer Bilder festgelegt werden.

`backend.robot_workflow.find_matching_pose()` sucht zunächst nur die Position. Die IK hält die bisherige Kameraausrichtung mit höherem Gewicht fest und lehnt große Abweichungen ab; Pitch und Yaw werden weiterhin nicht eigenständig durchsucht. Ein Treffer samt Gelenkzustand bleibt im Backend für den separaten Button **Aktion ausführen** gespeichert. `start_s` und `end_s` wählen dann einen Abschnitt aus den LeRobot-Aktionen; zum Beispiel `8.67` bis `9.5`. Vor dem Senden wird die gesamte Bewegung **relativ zur gefundenen Endeffektorpose** mit IK neu geplant: `T_ziel = T_gefunden × inverse(T_demo_start) × T_demo_aktion`. Auch der Greifer folgt seiner Änderung gegenüber dem Demonstrationsstart. Unerreichbare Posen, große Gelenksprünge und Grenzüberschreitungen brechen die Planung ab, bevor ein Aktionsbefehl gesendet wird. Der Roboter muss noch an der gefundenen Pose und Gelenkstellung stehen; nach der Ausführung wird der Treffer verbraucht.

Die Web-API trennt die Schritte über `POST /api/robot/search` (`threshold`) und `POST /api/robot/execute` (`end_s`). Ein neues Referenzbild oder Trennen des Roboters verwirft den Treffer.

`backend.so101_worker` verwendet LeRobots `SOFollower` für Motorbefehle und `RobotKinematics` für FK/IK am `gripper_frame_link`. Kartesische Schritte werden in 4-mm-Teilziele zerlegt und auf Erreichbarkeit geprüft. Das ersetzt keine Kollisionsprüfung gegen Tisch, Spray und Umgebung. Der relative Plan wurde mit einem 1-cm-Versatz und dem aufgezeichneten Abschnitt von 8,67 bis 9,5 s rechnerisch geprüft, **nicht an realer Hardware oder in Gazebo**. Die Beispielschwelle `0.12` ist nur ein Platzhalter und keine kalibrierte Erfolgsgrenze.

## Verwendung

1. Links den **Episodenindex** wählen (Vorgabe `0`), **LeRobot-Video laden**, zur gewünschten Zeit springen oder die Startzeit eingeben und **Frame als Referenz übernehmen** klicken. Alternativ eine lokale Videodatei, eine direkte MP4-, WebM- oder MOV-URL oder einen Hugging-Face-Dataset-Dateilink mit `/blob/` unter **Video-URL → URL öffnen** laden. Hugging-Face-Dateilinks werden automatisch in Download-Links umgewandelt. URL-Videos werden für die Frame-Übernahme bis maximal 512 MiB pro Datei in `.model-cache/url-videos` zwischengespeichert; der Cache ist auf 2 GiB begrenzt. Lokale/private URL-Ziele und Weiterleitungen dorthin werden abgewiesen. Die Buttons **Video** und **Referenzbild** bleiben über der gemeinsamen Bildfläche sichtbar. Nur beim LeRobot-Video bestimmen Episode und Zeitpunkt auch die späteren Gelenkaktionen.
2. Rechts **Kamera** oder **Video** wählen. Bei Kamera den OpenCV-Index des SO-101-USB-Kamerafeeds eingeben (meist `0` oder `1`) und **Kamera verbinden** klicken. Alternativ `SO101_CAMERA_INDEX=1` vor dem Backend-Start setzen.
3. Für einen Test ohne Kamera rechts **Video → Testvideo auswählen** klicken. Im einzigen Videoplayer zum gewünschten Startzeitpunkt springen (beim Spray etwa 8,7 s) und **Tracking mit YOLOE starten** klicken. Die grüne Maske erscheint direkt auf dem Video. Mit **+1 s** oder **Automatisch durchgehen** werden jeweils um eine Videosekunde versetzte Frames analysiert. Die automatische Verarbeitung lässt sich stoppen. Nach manuellem Spulen erneut **Tracking mit YOLOE starten** klicken.
4. Als englische Objektbeschreibung für YOLOE `spray bottle` verwenden. Rechts kann **SAM 2.1 Tiny · 1 Frame/s** ein- und ausgeschaltet werden. Direkt unter dem SO-101-Bild stehen LPIPS für den Perspektivabstand und die Größenähnlichkeit. LPIPS vergleicht die größenbereinigten Objektbilder auf weißem Hintergrund; die Größenähnlichkeit nutzt die ursprünglichen Maskenflächen.
5. Für die reale Ausführung oben neben der Objektbeschreibung den Follower-Port eingeben, **Verbinden** klicken sowie Endzeit und Abstandsschwelle wählen. Rechts neben der SO-101-Ansicht **Pose suchen** starten. Nach einem Treffer separat **Aktion ausführen** klicken. Mit **Stoppen** wird die Suche bzw. Aktionsfolge nach dem gerade laufenden Einzelschritt unterbrochen.

Bei eingeschaltetem SAM 2 wird höchstens ein Frame pro Sekunde an das Modell gegeben. Die Kamera wird fortlaufend ausgelesen, damit der neueste Frame verwendet wird. Beim Testvideo wird genau eine Videosekunde weitergesprungen, sobald der vorherige Frame verarbeitet ist. Wenn die Modellrechnung länger als eine Sekunde dauert, sinkt die tatsächliche Verarbeitungsrate. Die erste Erkennung und das Laden der Modelle dauern länger. Der Tracking-Zustand wird beim Kamerawechsel, Pausieren, Auswählen eines neuen Testvideos und Wechsel des Objektprompts zurückgesetzt. SAM 2 und LPIPS verwenden auf dem Mac Metal/MPS, sofern PyTorch es bereitstellt, sonst die CPU.

YOLOE Nano segmentierte den Spray im gespeicherten Zielbild bei 8,67 s korrekt; der vorherige Vordergrundsegmentierer wählte die Tischkante. Bei mehreren gleich benannten Objekten nimmt die App derzeit die Erkennung mit der höchsten Konfidenz. Bei sehr naher Ansicht kann auch YOLOE das Objekt verlieren. SAM 2 benötigt eine zuverlässige Startmaske und kann bei großen Bewegungen zwischen den verarbeiteten Frames oder längerer Verdeckung driften. Vor einer Regelung sollten die Masken und die LPIPS-Werte bei kleinen Kamerabewegungen geprüft werden. Das Größenverhältnis ist nur bei gleichem Objekt, gleicher Kamera und ähnlicher Ansicht ein Näherungswert für den Tiefenfehler.

### Test am vorhandenen Video

```bash
PYTHONPATH=. .app-venv/bin/python -m backend.evaluate_sam2
```

Der Test nimmt Frame 260 bei 8,67 s als Start und danach einen Frame pro Sekunde bis etwa 35 s. Er schreibt `reference_images/sam2_1fps_contact_sheet.jpg` und `reference_images/sam2_1fps_metrics.csv`. Auf einem Apple M4 wurde der sichtbare Spray auch nach dem Ausfall der YOLOE-Erkennung bei etwa 12 s weiter segmentiert. Die 26 Folgeframes brauchten auf MPS 0,54–1,26 s pro Frame (Median 1,16 s); ein fester 1-Hz-Takt wurde damit nicht durchgehend erreicht. Die Flächenkurve ist nur ein Messsignal, kein verlässlicher Nachweis für einen gelungenen Griff.

Die ursprünglichen Port-, Kalibrierungs-, Aufnahme- und Segmentierungsnotizen stehen in [Labor- und Projektnotizen](docs/lab-notes.md).
