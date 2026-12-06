# TrashPicker

Maģistra darba projekts: kolaboratīvais robots, kas šķiro atkritumus pēc materiāla. Intel RealSense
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
5. Starp pacelšanām: **c** turpina, **s** aptur. Ar `--one-at-a-time` paceļ tikai augšējo objektu,
   un pēc tam ainu nosaka no jauna.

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
python robot/robot_trash_picker.py --calibration robot/T_base_cam_home.npy --experiment sep3_a
python robot/experiment_summary.py
```

Katrs eksperiments ieraksta mapi `experiments/<datums>_<laiks>_<nosaukums>/`:
- `meta.json`: modelis, slieksnis, kalibrācija;
- `snapshot.png`: kadrs, no kura robots strādāja;
- `targets.csv` un `picks.csv`: katra detekcija, tās pozīcija bāzes koordinātās, satvēriena poza
  un operatora vērtējums pēc katras pacelšanas (**y** / **n** / **x**);
- aina kā punktu mākonis (`.ply` un `.pts`).

Ar `--ground-truth` CSV pievieno pozīcijas un leņķa kļūdas. `experiment_summary.py` apkopo visus
eksperimentus tabulās pa scenārijiem un pa klasēm, kopā ar statistiku un grafikiem.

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

- **Nometšanas vietas** (`DROP_LOCATIONS_MM` failā `robot/pick_sequence.py`) ir pagaidu vērtības.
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
