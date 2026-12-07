# TrashPicker

Kolaboratīvais robots, kas šķiro atkritumus pēc materiāla. Intel RealSense
dziļuma kamera skatās uz darba zonu no augšas. Instanču segmentācijas modelis atrod katru objektu
un tā klasi (**stikls, metāls, papīrs, plastmasa**). Robots paceļ objektus pa vienam un nomet katru
savas klases konteinerā.

| Daļa | Kas tiek izmantots |
| --- | --- |
| Robots | ABB GoFa (CRB 15000) ar OnRobot RG6 satvērēju, programmēts RAPID valodā |
| Kamera | Intel RealSense D435i (krāsa + izlīdzināts dziļums), tiešraidē vai no ierakstītiem `.db3` klipiem |
| Detekcija | YOLOv8-seg un YOLO26-seg (Ultralytics), salīdzināti ar Mask R-CNN un RF-DETR |
| Simulācija | ABB RobotStudio stacija ar C# papildinājumu, kas rāda kameras kadru un punktu mākoni |

> **Statuss:** pētniecības kods, kas vēl tiek aktīvi izstrādāts. Nometšanas vietas un satveršanas
> dziļums vēl ir pagaidu vērtības (sk. [Ierobežojumi](#ierobežojumi)). Pirms darba ar īsto robotu
> pārbaudiet visu RobotStudio.

---

## Kā notiek pacelšana

```
RealSense kadrs ──► segmentācijas modelis ──► katra objekta maska
                                                  │
                 centroīds, garā ass, augšējās virsmas z (no dziļuma)
                                                  │
                  T_base_cam (kalibrācija) ──► pozīcija robota bāzes koordinātās
                                                  │
         sokets (ports 5002) ──► RAPID kontrolierī: virs objekta, lejā, aizver,
                                  augšā, uz klases nometšanas vietu, atver, mājās
```

1. `robot/robot_trash_picker.py` rāda tiešraidi. Kad aina gatava, nospiediet **n**.
2. No katras maskas iegūst centroīdu, orientāciju (maskas pirmo galveno asi) un augstumu no
   dziļuma attēla (`robot/perception.py`).
3. Kalibrācija `T_base_cam` pārnes punktu no kameras koordinātām uz robota bāzes koordinātām.
4. Mērķus sakārto, sākot ar kamerai tuvāko, un pa TCP soketu nosūta RAPID modulim
   `robot/rapid/ArtCamera.modx` (`robot/art_camera_client.py`).
5. Ar kameru katrs satvēriens notiek no jauna kadra: pēc **n** robots paceļ kamerai tuvāko objektu,
   tad tiešraide atgriežas, un nekas nekustas līdz nākamajam **n**. **s**, **q** vai ESC beidz darbu.
   No ieraksta (`--rosbag`) robots iet cauri viena kadra sarakstam: **c** turpina, **s** aptur.

To pašu kadru nosūta arī uz RobotStudio:
- anotēto attēlu uzklāj uz grīdas;
- dziļumu pārvērš krāsainā punktu mākonī robota bāzes koordinātās.

Tā var pārbaudīt, vai TCP dodas uz pareizo vietu (`robot/station_feed.py`).

---

## Repozitorija struktūra

| Ceļš | Saturs |
| --- | --- |
| `camera/` | RealSense uztveršana un ierakstīšana, segmentācija ar jebkuru apmācīto modeli, ChArUco dēļi, kameras → robota kalibrācija |
| `robot/` | pacelšanas programma, uztvere, kustību secība, eksperimentu žurnāls, kalibrācijas faili |
| `robot/rapid/` | `ArtCamera.modx` (RAPID puse), RobotStudio stacija `Project6.rspag` un papildinājums `TrashPickerStation` |
| `other_models/` | Mask R-CNN un RF-DETR apmācība ar tiem pašiem datiem un iestatījumiem kā YOLO ([README](other_models/README.md)) |
| `yolo_train_configs/` | Ultralytics apmācības konfigurācijas (no nulles, fine-tune, TACO pretrain → fine-tune) |
| `datasets/dataset_seg/` | projekta segmentācijas datu kopa (4 klases); `datasets/TACO` ir git submodulis |
| `runs/` | apmācītie svari, apmācības līknes, detekciju CSV pa kadriem un video, kas izmantoti darbā |
| `rosbags/` | trīs ierakstītas testa ainas (`clutter_med`, `clutter_high2`, `stacked`) |
| `plots_for_text/` | attēli darba tekstam |

---

## Uzstādīšana

Vajag Python 3.10+ uz Windows. RealSense un RobotStudio daļas praksē darbojas tikai uz Windows.

```powershell
git clone --recurse-submodules https://github.com/ricardsan/TrashPicker_Project.git
cd TrashPicker_Project
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-model.txt     # apmācība un detekcija
pip install -r requirements-robot.txt     # robota programma (fiksētas versijas)
```

`.db3` klipi mapē `rosbags/` ir librealsense paša ieraksta formātā. To atskaņošanai vajag
`pyrealsense2 >= 2.56`. ROS instalācija nav vajadzīga.

### RobotStudio

1. Atveriet `robot/rapid/Project6.rspag`. Robota bāzei jābūt pasaules koordinātu sākumpunktā.
2. Ielādējiet `robot/rapid/ArtCamera.modx` virtuālajā kontrolierī un palaidiet. Tas klausās portā
   5002.
3. Ieteicams, bet nav obligāti: uzstādiet stacijas papildinājumu. Tas stacijā rāda kameras kadru
   un punktu mākoni (ports 5003).
   - Instrukcija: [STATION_SETUP.md](robot/rapid/TrashPickerStation/STATION_SETUP.md).
   - Gatava pakotne ir pievienota, tāpēc .NET SDK vajag tikai tad, ja to pārbūvē.

---

## Palaišana

```powershell
# Tikai soketa un RAPID loģika, bez kameras un modeļa (robots tomēr kustas)
python robot/robot_trash_picker.py --mock

# Ierakstīts klips, izmantojot detekcijas tā pēdējā kadrā
python robot/robot_trash_picker.py --rosbag 20261016_231841_clutter_med.db3 --calibration robot/calibration_rosbag_demo.txt

# Tiešraides kamera ar kalibrāciju (pacelšanai nospiediet 'n')
python robot/robot_trash_picker.py --calibration robot/T_base_cam_home.npy --conf 0.7

# Īstais kontrolieris
python robot/robot_trash_picker.py --host 192.168.125.1 --calibration <jūsu kalibrācija>
```

Noderīgas opcijas:
- `--model`: kuru modeli lietot;
- `--conf`: detekcijas slieksnis;
- `--one-at-a-time`, `--no-station`, `--hide-cloud`, `--hide-rgb`.

Pilns saraksts: `--help`.

Segmentācija atsevišķi, bez robota:

```powershell
python camera/live_test.py                                   # tikai krāsu attēls
python camera/segmentation_realsense.py                      # maskas tiešraidē
python camera/segmentation_realsense.py --rosbag 20261016_233733_stacked.db3 --objects --show-axis --save-video
```

---

## Kameras → robota kalibrācija

`T_base_cam` (kameras koordinātas → robota bāzes koordinātas) iegūst no ChArUco dēļa, kas guļ
plakaniski uz grīdas. Kodā un RAPID grīda ir z = 0.

**Ar robotu (laboratorijā):**
1. Kamera redz dēli.
2. Robota TCP pieskaras trim iekšējiem stūriem P0, P1, P2, un nolasījumus ievada programmā.
3. Kabsch saskaņošana dod dēļa pozīciju bāzes koordinātās, un
   `T_base_cam = T_base_board · inv(T_cam_board)`.

Var apvienot vairākus mēģinājumus, starp tiem pārvietojot dēli.

```powershell
python camera/calibrate_T_base_cam.py --board a2 --output robot/T_base_cam.npy
```

**Bez robota (mājās):**
1. Krusts uz grīdas aizstāj robota bāzi.
2. Dēļa stūrus nomēra ar mērlenti no krusta.
3. Tos saskaņo ar dēļa precīzo formu no īsa ieraksta.
4. Pārbaudei RobotStudio robotu sūta uz tiem pašiem trim punktiem un skatās, vai tas tos sasniedz.

```powershell
python robot/board_demo_calibration.py --rosbag rosbags/<dēlis>.db3 --board home50 `
    --points 482,-0.5 630,-0.5 482,-110 --camera-at 548,340,828 --output robot/calibration_home_board.txt
python robot/touch_points.py --points 482,-0.5 630,-0.5 482,-110
```

Dēļu iestatījumi (`a2`, `home40`, `home50`) ir failā `camera/charuco.py`. Kvadrātu izmēri pārbaudīti
ar lineālu un dziļuma kameru: mājās izdrukātie dēļi ir nedaudz lielāki par nominālu.
Sīkāk par mēģinājumiem un kļūdu pārbaudēm: [CALIBRATE_T_BASE_CAM_RUNS.md](camera/CALIBRATE_T_BASE_CAM_RUNS.md).

---

## Eksperimenti

```powershell
python robot/ground_truth.py                 # veidnes experiments/ground_truth/s1_rep1.csv ... s6_rep3.csv
python robot/robot_trash_picker.py --calibration robot/T_base_cam_home_table3.npy --conf 0.7 --experiment s2_rep1 --ground-truth experiments/ground_truth/s2_rep1.csv
python robot/results_tables.py               # eksperimentu plāna tabulas -> experiments/tables/
python robot/experiment_summary.py
```

Katrs darbs ieraksta mapi `experiments/<datums>_<laiks>_<nosaukums>/` (ja nav `--no-log`):
- `meta.json`: modelis, slieksnis, kalibrācija, katrs detekcijas cikls;
- `snapshot.png` un `cycles/<NNN>/`: kadrs, no kura robots strādāja katrā ciklā;
- `targets.csv` un `picks.csv`: katra detekcija, tās pozīcija bāzes koordinātās, satvēriena poza,
  pirkstu vietas un operatora vērtējums pēc katra satvēriena (**y** / **n** / **x** / **r**);
- aina kā punktu mākonis (`.ply` un `.pts`).

**r** (recovery) nozīmē, ka objektu izņēma ar roku; pēc trim mēģinājumiem vienā vietā programma to
iesaka. Ar `--ground-truth` CSV (izmērītās objektu pozīcijas, kolonna `object` nosauc priekšmetu)
pievieno pozīcijas un leņķa kļūdas; failu nolasa katrā ciklā no jauna. `results_tables.py` veido
eksperimentu plāna tabulas: e_d, e_o, veiksmīgie / neveiksmīgie satvērieni un manuālās atjaunošanas
pa objektiem un scenārijiem. Kolonnu nozīme angliski: [What a run records](#what-a-run-records).

---

## Detektoru apmācība

- **YOLO:** `yolo train cfg=yolo_train_configs/26-original-finetune-augment-seg.yaml`.
  - Pārējās konfigurācijas aptver YOLOv8 un TACO pretrain → fine-tune variantus.
  - Rezultāti ir mapē `runs/segment/`.
- **Mask R-CNN un RF-DETR:** sk. [other_models/README.md](other_models/README.md). Tie izmanto
  tos pašus hiperparametrus un raksta tādas pašas mapes, tāpēc visus modeļus var tieši salīdzināt.
- **Modeļu salīdzināšana ar identisku ievadi:** `camera/segmentation_realsense.py --rosbag ...`
  atskaņo trīs ierakstītās ainas. CSV pa kadriem un video ir mapē `runs/camera/`.

---

## Testi

```powershell
python -m pytest -q -m "not slow" robot/tests camera/tests
```

Testi izmanto viltotu RAPID serveri un viltotu stacijas papildinājumu, tāpēc tiem nevajag ne robotu,
ne kameru, ne RobotStudio. Lēnajiem testiem vajag arī noklusējuma modeli un klipus, kas izpakoti mapē
`rosbags/export/`.

---

## Ierobežojumi

- **Nomešanas vietas** (`DROP_LOCATIONS_MM` failā `robot/pick_sequence.py`) ir pagaidu vērtības.
  Iestatiet tās savai darba šūnai.
- **Satveršanas dziļums:** satvērējs dodas uz objekta augšējo virsmu, ko nosaka no dziļuma.
  Aizsardzības pārbaudes neļauj tam iet zem grīdas. Cik dziļi zem virsmas satvert, vēl nav
  noregulēts.
- **Darba zona:** pirms kustības nav sasniedzamības pārbaudes. Novietojiet objektus tur, kur roka
  var nolaisties, pilnībā neizstiepjoties. Kontrolieris atteiks kustību, kas pārsniedz tā robežas.
- **Mājas kalibrācija** balstās uz mērījumiem ar mērlenti, tāpēc kļūda ir dažu milimetru robežās.
  Pirms paļauties uz pacelšanu, kalibrējiet ar īsto robotu.
- **Nezināmi objekti:** detektors zina tikai četrus materiālus. Jebko citu tas vai nu ignorē, vai
  klasificē nepareizi.

---

# What a run records

Every run writes a folder under `experiments/`, whether you asked for one or not, so a crash never
loses what you have already done. `--experiment NAME` only changes the folder's name;
`--no-log` turns the whole thing off (and then no verdict is asked for either).

```
experiments/20261204_143022_NAME/
    picks.csv          ONE ROW PER GRASP ATTEMPT  <- the file you want for analysis
    targets.csv        every object the detector found, whether or not it was grasped
    meta.json          what produced the run: model, confidence, calibration, camera, host
    snapshot.png       the scene the run started with
    scene_cloud.ply    that scene as a 3D point cloud (open it in CloudCompare or MeshLab)
    scene_cloud.pts    the same cloud in the text format RobotStudio imports
    cycles/001/ ...    each detection cycle's own picture and cloud
```

`picks.csv` and `targets.csv` are appended one row at a time and closed again, so if the program
dies the rows already written are intact. `meta.json` only gets `"complete": true` when the run
finishes properly — **if that key is missing, the run was interrupted.**

## Reading the numbers

**One row per grasp *attempt*.** Three tries at the same object are three rows, with
`attempts_before` 0, 1 and 2. Rows are not per object and not per cycle.

**The frame of reference.** All positions are in millimetres in the robot's own base frame:

- `x` runs away from the robot, `y` to its left seen from above, `z` straight up
- `z = 0` is the floor the objects lie on
- angles are degrees anticlockwise seen from above, `0` along base `+x`

**`det_*` is what the camera perceived; `x_mm`/`y_mm`/`grasp_z_mm`/`rz_deg` is what the robot was
told.** They are the same numbers today, because the grasp is sent straight to the perceived
centroid. They are kept apart because they are different things: the day the grasp planner stops
being a pass-through, the two will differ and the file will show it. `det_z_mm` versus
`grasp_z_mm` is that same comparison for height, and is already worth looking at.

**An empty cell means "not measured", never zero.** A `0.0` in a height column would read as the
floor, which is somewhere the tool can actually be driven.

## `picks.csv`, column by column

| column | what it is | how it is worked out |
|---|---|---|
| `experiment` | which run this row belongs to | the folder's name |
| `rank` | the object's place in that cycle's list, nearest the camera first | always `1` on the camera, since only the nearest is grasped |
| `class` | what the model called it: `glass`, `metal`, `paper`, `plastic` | the model's class name |
| `conf` | how sure the model was, 0 to 1 | straight from the model |
| `x_mm`, `y_mm` | **where the gripper was sent**, on the floor | the object's centroid: the mean of its mask's pixels, its depth taken as the median of the valid depths in a 9 × 9 pixel window on the mask, then through the camera's lens model and the calibration into the base frame |
| `grasp_z_mm` | **the height the tool was driven down to** | currently the perceived top surface of the object, unchanged — a placeholder, see "Measure these first". The grasp is refused outright if this falls outside 10 mm to 400 mm above the floor |
| `rz_deg` | **how far the gripper was twisted**, −90 to 90 | the object's long axis + 90°, wrapped so the fingers close *across* the object by the smaller of the two possible turns |
| `sequence_ran` | `1` if every move and both gripper commands answered, `0` if the robot was never sent | `0` means it was refused before moving — usually the height guard above |
| `verdict` | **what you judged**: `success`, `fail`, `skipped`, `recovery`, `not run`, `aborted` | your keypress. `recovery` is "it would not come, I lifted it off by hand". The last two are written for you: `not run` when the sequence was refused before the robot moved, `aborted` when an error cut the grasp short and ended the run — the arm had already moved and may still have been holding the object |
| `duration_s` | seconds from the frame being taken to your verdict | wall clock, including however long you took to answer |
| `gt_x_mm`, `gt_y_mm`, `gt_axis_deg` | where the object really was, if you measured it | from `--ground-truth`, matched to the nearest unused object of the same class within 60 mm. Empty without it |
| `err_xy_mm` | **how far off the detection was** | straight-line distance from `x_mm`, `y_mm` to that matched object |
| `err_axis_deg` | how far off the angle was, 0 to 90 | smallest angle between the two axes, which have no direction |
| `cycle` | which detection cycle this grasp came from | 1, 2, 3 … on the camera; always `1` on a clip |
| `grasp_index` | which attempt of the whole run this is | 1, 2, 3 … counting every attempt |
| `attempts_before` | **how many times the robot had already tried this spot** | counted by position, not by object identity: an attempt within 40 mm of the last unsuccessful one is treated as the same object. A success or a recovery resets it (the object has gone); a `skipped` leaves it alone (nobody knows what happened). So a new object that lands within 40 mm of one the robot kept missing inherits the count — read it as "tries at this spot" |
| `grasp_started` | when the grasp began, as a date and time with a timezone | taken just before the first move, so it lines up with an external video |
| `det_u_px`, `det_v_px` | where the object was in the picture | the mean of its mask's pixels, in pixels |
| `det_x_mm`, `det_y_mm` | that same centroid on the floor | as `x_mm`, `y_mm` above |
| `det_z_mm` | **the height the depth camera actually measured under the tool** | the median height of every valid depth pixel landing inside a 7 × 7 mm square around `x_mm`, `y_mm`, read one pixel at a time. About a dozen readings at this rig. **Empty means no depth landed there** |
| `det_orientation_deg` | which way the object lay *in the picture*, 0 to 180 | the long axis of its mask in the image. Useful for debugging; `det_axis_base_deg` is the one that matters |
| `det_axis_base_deg` | **which way the object lay on the floor**, 0 to 180 | up to 400 of its mask's pixels followed down onto the horizontal plane through the object's own height, then their long axis. Arbitrary for a round object, which has no long axis |
| `bbox_w_px`, `bbox_h_px` | the model's own box, in pixels | straight from the model, upright in the image |
| `bbox_length_mm`, `bbox_width_mm` | **how long and wide the object is on the floor** | the span of those same projected pixels along its axis and across it. A tall object reads **wider than its footprint really is**, because it is measured on a plane through its middle rather than at its base |
| `finger1_x_mm`, `finger1_y_mm`, `finger2_x_mm`, `finger2_y_mm` | **where the two fingertips were** | `x_mm`, `y_mm` stepped out by the gripper's half-opening along the closing line. These are the same two dots drawn on the picture sent to RobotStudio. Empty when the object had no axis, so the gripper was not turned |
| `approach_z_mm` | the plane the arm travels in above the object | home's z; the tool goes down from it to `grasp_z_mm` |
| `tcp_q1`, `tcp_q2`, `tcp_q3`, `tcp_q4` | **the end effector's orientation**, as the robtarget quaternion RAPID gets | `OrientZYX(rz_deg, 0, 0) * pHome.rot`, pHome being tool-down |
| `tcp_rz_deg`, `tcp_ry_deg`, `tcp_rx_deg` | the same orientation as RobotStudio's Euler ZYX angles | from the quaternion. The two fingers look the same turned by 180°, so `tcp_rz_deg` can read 180° from `rz_deg` |
| `gt_object` | which object the grasp matched in the ground truth, e.g. `brown glass bottle` | the `object` column of the `--ground-truth` file. Empty without it |
| `grasp_u_px`, `grasp_v_px` | **where the grasp was on the detector's picture**, in pixels | the commanded grasp point (`x_mm`, `y_mm`, `grasp_z_mm`) taken back through the calibration and the camera's lens model. Next to `det_u_px`, `det_v_px` it shows how far the tool went from the centroid in the image. Empty when the frame had no camera model |
| `grasp_image` | **the picture this grasp was aimed from** | `NNN_<class>_<rank>.png` in the run's folder, NNN the grasp's number in the run and rank the `#N` the detector drew. Both are written right after the pick, before the verdict is asked, so you can look at them while deciding. `NNN_<class>_<rank>_grasping.png` beside it has the grasp drawn on: a red cross at `grasp_u_px`, `grasp_v_px` and the two fingertips in magenta |

`targets.csv` holds the same geometry for **every** object the detector found in each cycle, grasped
or not, with the same column meanings plus `image_axis_deg` (the long axis in the picture),
`centroid_on_mask` (0 when the centroid of a C-shaped mask lies off the object), `x_cam_mm` and
`y_cam_mm` (the centroid in the camera frame), `z_cam_m` (how far it was from the camera, in metres,
which is what the list is sorted by) and `z_source` (whether the height came from the window around
the centroid, the median over the whole mask, or nowhere).

## Summary tables

```bash
python robot/experiment_summary.py
```

Pools every run in `experiments/` into `per_experiment.csv` and `per_class.csv`, plus two figures.

**`success_rate` is `success / (success + fail + recovery)`.** A recovery counts against the rig:
the robot did not get the object and a person had to take it out. `skipped`, `not run` and
`aborted` stay out of the sum, because in those nobody judged whether the grasp would have worked.

## The recovery key

Some objects the arm simply cannot get — too flat, too close to a wall, badly detected. Press `r`
at any verdict prompt: take the object off the floor yourself, and the row is recorded as
`recovery` rather than as another plain failure, so the two can be told apart afterwards.

After three tries in the same spot the prompt reminds you of this. Note that the run always aims at
the object nearest the camera, so an object it cannot get will be offered again every cycle until
it is out of the way.

---

# Measure these first

Three numbers in the code are placeholders, not measurements. They are marked in the source with a
banner, and they change what the recorded data means:

- **`FINGER_HALF_OPEN_MM` in `robot/pick_sequence.py`** — how far each fingertip sits from the tool
  centre when the gripper is open. It is currently a stand-in value for the RG6, **not measured**.
  It is what `finger1_*`/`finger2_*` are written from and what the fingertip dots on the RobotStudio
  overlay are drawn from, so measure the real tool and change that one constant — everything reads
  from it. (It replaced two older numbers, 60 mm in the floor overlay and 40 mm in the 3D view,
  neither of which was ever measured, so fingertip positions from before this change are not data.)
- **`grasp_z_for` in `robot/pick_sequence.py`** — returns the perceived top surface of the object
  unchanged, and is flagged in the code as still to be tuned. Compare `grasp_z_mm` against
  `det_z_mm` in a few rows to see what it is actually doing.
- **The calibration** — `robot/calibration.txt` is where the camera is relative to the robot.
  Everything in millimetres above is only as good as that file. `err_xy_mm` with
  `--ground-truth` is how you check it.
