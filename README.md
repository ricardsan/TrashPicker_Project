# TrashPicker

Robota roka, kas savāc atkritumus no grīdas. RealSense kamera skatās uz ainu no augšas, YOLO
segmentācijas modelis atrod objektus (**stikls, metāls, papīrs, plastmasa**), un ABB GoFa ar RG6
satvērēju tos paceļ pa vienam un nomet katru savas klases konteinerā.

```powershell
# īstais robots
python robot/robot_trash_picker.py --host 192.168.125.1 --calibration robot/T_base_cam_home_table3.npy --conf 0.7

# bez robota, kameras un modeļa: tikai sokets un RAPID loģika (robots tomēr kustas)
python robot/robot_trash_picker.py --mock

# ierakstīts klips kameras vietā
python robot/robot_trash_picker.py --rosbag 20261016_231841_clutter_med.db3
```

Ar kameru darbs pirms **katra** satvēriena detektē no jauna: tas rāda tiešraidi, jūs nospiežat `n`,
tas nomēra šo kadru, un roka paceļ kamerai tuvāko objektu. Tad tiešraide atgriežas, un nekas
nekustas, līdz atkal nospiežat `n`. `s`, `q` vai ESC tiešraidē beidz darbu. Pēc katra satvēriena
programma jautā, kas notika: `y` izdevās, `n` neizdevās, `x` nevar pateikt, `r` atjaunošana
(sk. zemāk).

---

# Ko ieraksta darbs

Katrs darbs ieraksta mapi zem `experiments/`, vai jūs to prasījāt vai nē, tāpēc avārija nekad
nepazaudē jau padarīto. `--experiment NOSAUKUMS` maina tikai mapes nosaukumu; `--no-log` izslēdz
visu (un tad arī vērtējums netiek prasīts).

```
experiments/20261204_143022_NOSAUKUMS/
    picks.csv                    VIENA RINDA UZ SATVĒRIENA MĒĢINĀJUMU  <- fails analīzei
    targets.csv                  katrs objekts, ko detektors atrada, satverts vai nē
    meta.json                    kas radīja darbu: modelis, slieksnis, kalibrācija, kamera, hosts
    snapshot.png                 aina, ar kuru darbs sākās
    scene_cloud.ply              tā pati aina kā 3D punktu mākonis (CloudCompare vai MeshLab)
    scene_cloud.pts              tas pats mākonis teksta formātā, ko importē RobotStudio
    cycles/001/ ...              katra detekcijas cikla attēls un mākonis
    001_metal_1.png              kadrs, no kura tika mērķēts 1. satvēriens
    001_metal_1_grasping.png     tas pats kadrs ar uzzīmētu satvērienu
```

`picks.csv` un `targets.csv` tiek papildināti pa vienai rindai un katru reizi aizvērti, tāpēc, ja
programma nobrūk, jau ierakstītās rindas paliek veselas. `meta.json` saņem `"complete": true` tikai
tad, kad darbs beidzas pareizi — **ja šīs atslēgas nav, darbs tika pārtraukts.**

## Kā lasīt skaitļus

**Viena rinda uz satvēriena *mēģinājumu*.** Trīs mēģinājumi pie viena objekta ir trīs rindas ar
`attempts_before` 0, 1 un 2. Rindas nav pa objektiem un nav pa cikliem.

**Atskaites sistēma.** Visas pozīcijas ir milimetros robota bāzes koordinātās:

- `x` iet prom no robota, `y` pa kreisi no tā, skatoties no augšas, `z` taisni uz augšu
- `z = 0` ir grīda (galds), uz kuras guļ objekti
- leņķi ir grādos pretēji pulksteņrādītājam, skatoties no augšas, `0` pa bāzes `+x`

**`det_*` ir tas, ko uztvēra kamera; `x_mm`/`y_mm`/`grasp_z_mm`/`rz_deg` ir tas, ko pateica
robotam.** Šodien tie ir vienādi skaitļi, jo satvēriens tiek sūtīts tieši uz uztverto centroīdu.
Tie tiek glabāti atsevišķi, jo tās ir dažādas lietas: tajā dienā, kad satvēriena plānotājs vairs
nebūs tikai caurlaide, tie atšķirsies, un fails to parādīs. `det_z_mm` pret `grasp_z_mm` ir tas
pats salīdzinājums augstumam, un to jau tagad ir vērts apskatīt.

**Tukša šūna nozīmē "nav izmērīts", nekad nulli.** `0.0` augstuma kolonnā nozīmētu grīdu, uz kuru
rīku tiešām var aizvest.

## `picks.csv` pa kolonnām

| kolonna | kas tā ir | kā to iegūst |
|---|---|---|
| `experiment` | kuram darbam rinda pieder | mapes nosaukums |
| `rank` | objekta vieta tā cikla sarakstā, kamerai tuvākais pirmais | ar kameru vienmēr `1`, jo tiek satverts tikai tuvākais; tas pats `#N`, ko detektors uzzīmē attēlā |
| `class` | kā modelis to nosauca: `glass`, `metal`, `paper`, `plastic` | modeļa klases nosaukums |
| `conf` | cik pārliecināts bija modelis, no 0 līdz 1 | tieši no modeļa |
| `x_mm`, `y_mm` | **kur tika nosūtīts satvērējs**, uz grīdas | objekta centroīds: maskas pikseļu vidējais, tā dziļums kā derīgo dziļumu mediāna 9 × 9 pikseļu logā uz maskas, tad caur kameras lēcas modeli un kalibrāciju uz bāzes koordinātām |
| `grasp_z_mm` | **augstums, līdz kuram rīks tika nolaists** | pagaidām objekta uztvertā augšējā virsma bez izmaiņām — pagaidu vērtība, sk. "Vispirms izmēriet". Satvēriens tiek atteikts, ja tas ir ārpus 1 mm līdz 400 mm virs grīdas |
| `rz_deg` | **cik tika pagriezts satvērējs**, no −90 līdz 90 | objekta garā ass + 90°, apgriezta tā, lai pirksti aizveras *šķērsām* objektam ar mazāko no diviem iespējamiem pagriezieniem |
| `sequence_ran` | `1`, ja atbildēja katra kustība un abas satvērēja komandas, `0`, ja robotam nekas netika sūtīts | `0` nozīmē, ka tas tika atteikts pirms kustības — parasti augstuma pārbaudes dēļ |
| `verdict` | **ko jūs nospriedāt**: `success`, `fail`, `skipped`, `recovery`, `not run`, `aborted` | jūsu taustiņš. `recovery` ir "tas nenāca, es to noņēmu ar roku". Pēdējos divus ieraksta programma: `not run`, ja secība tika atteikta pirms robota kustības, `aborted`, ja kļūda pārtrauca satvērienu un beidza darbu — roka jau bija kustējusies un, iespējams, vēl turēja objektu |
| `duration_s` | sekundes no kadra uzņemšanas līdz jūsu vērtējumam | sienas pulkstenis, ieskaitot to, cik ilgi jūs domājāt |
| `gt_x_mm`, `gt_y_mm`, `gt_axis_deg` | kur objekts patiesībā bija, ja jūs to nomērījāt | no `--ground-truth`, piesaistīts tuvākajam neizmantotajam tās pašas klases objektam 60 mm robežās. Bez tā tukšs |
| `err_xy_mm` | **cik tālu kļūdījās detekcija** | taisnas līnijas attālums no `x_mm`, `y_mm` līdz piesaistītajam objektam |
| `err_axis_deg` | cik tālu kļūdījās leņķis, no 0 līdz 90 | mazākais leņķis starp abām asīm, kurām nav virziena |
| `cycle` | no kura detekcijas cikla nāca satvēriens | ar kameru 1, 2, 3 …; klipam vienmēr `1` |
| `grasp_index` | kurš šī darba mēģinājums tas ir | 1, 2, 3 …, skaitot katru mēģinājumu |
| `attempts_before` | **cik reizes robots jau bija mēģinājis šajā vietā** | skaita pēc pozīcijas, nevis pēc objekta: mēģinājums 40 mm robežās no pēdējā neveiksmīgā tiek uzskatīts par to pašu objektu. Veiksme vai atjaunošana to nonullē (objekts ir prom); `skipped` to neaiztiek (neviens nezina, kas notika). Tāpēc jauns objekts 40 mm robežās no tāda, kuru robots nespēja paņemt, manto skaitu — lasiet to kā "mēģinājumi šajā vietā" |
| `grasp_started` | kad satvēriens sākās, datums un laiks ar laika joslu | ņemts tieši pirms pirmās kustības, lai to var saskaņot ar ārēju video |
| `det_u_px`, `det_v_px` | kur objekts bija attēlā | maskas pikseļu vidējais, pikseļos |
| `det_x_mm`, `det_y_mm` | tas pats centroīds uz grīdas | kā `x_mm`, `y_mm` augstāk |
| `det_z_mm` | **augstums, ko dziļuma kamera patiešām izmērīja zem rīka** | katra derīgā dziļuma pikseļa augstuma mediāna 7 × 7 mm kvadrātā ap `x_mm`, `y_mm`, lasot pa vienam pikselim. Šajā iekārtā ap duci nolasījumu. **Tukšs nozīmē, ka tur nekrita neviens dziļuma punkts** |
| `det_orientation_deg` | kā objekts gulēja *attēlā*, no 0 līdz 180 | maskas garā ass attēlā. Noder atkļūdošanai; nozīmīgais ir `det_axis_base_deg` |
| `det_axis_base_deg` | **kā objekts gulēja uz grīdas**, no 0 līdz 180 | līdz 400 maskas pikseļiem, projicētiem uz horizontālu plakni objekta paša augstumā, tad to garā ass. Apaļam objektam, kuram nav garās ass, patvaļīga |
| `bbox_w_px`, `bbox_h_px` | modeļa paša taisnstūris, pikseļos | tieši no modeļa, vertikāls attēlā |
| `bbox_length_mm`, `bbox_width_mm` | **cik garš un plats ir objekts uz grīdas** | to pašu projicēto pikseļu izplešanās gar asi un šķērsām tai. Augsts objekts izskatās **platāks, nekā ir tā pamats**, jo to mēra plaknē caur tā vidu, nevis pie pamatnes |
| `finger1_x_mm`, `finger1_y_mm`, `finger2_x_mm`, `finger2_y_mm` | **kur bija abi pirkstu gali** | `x_mm`, `y_mm`, pārvietoti par satvērēja pusatvērumu gar aizvēršanās līniju. Tie paši divi punkti, kas uzzīmēti attēlā, ko sūta uz RobotStudio. Tukši, ja objektam nebija ass un satvērējs netika pagriezts |
| `approach_z_mm` | plakne, kurā roka pārvietojas virs objekta | mājas pozīcijas z; no tās rīks nolaižas līdz `grasp_z_mm` |
| `tcp_q1`, `tcp_q2`, `tcp_q3`, `tcp_q4` | **gala efektora orientācija** kā robtarget kvaternions, ko saņem RAPID | `OrientZYX(rz_deg, 0, 0) * pHome.rot`, kur pHome ir rīks uz leju |
| `tcp_rz_deg`, `tcp_ry_deg`, `tcp_rx_deg` | tā pati orientācija kā RobotStudio Eilera ZYX leņķi | no kvaterniona. Abi pirksti izskatās vienādi, pagriezti par 180°, tāpēc `tcp_rz_deg` var atšķirties no `rz_deg` par 180° |
| `gt_object` | kuram objektam patiesajās pozīcijās piesaistīts satvēriens, piem. `brown glass bottle` | `--ground-truth` faila kolonna `object`. Bez tā tukšs |
| `grasp_u_px`, `grasp_v_px` | **kur satvēriens bija detektora attēlā**, pikseļos | komandētais satvēriena punkts (`x_mm`, `y_mm`, `grasp_z_mm`), atpakaļ caur kalibrāciju un kameras lēcas modeli. Blakus `det_u_px`, `det_v_px` tas parāda, cik tālu no centroīda attēlā devās rīks. Tukšs, ja kadram nebija kameras modeļa |
| `grasp_image` | **attēls, no kura tika mērķēts satvēriens** | `NNN_<klase>_<rank>.png` darba mapē, NNN ir satvēriena numurs darbā un rank ir `#N`, ko uzzīmēja detektors. Abi attēli tiek ierakstīti tūlīt pēc pacelšanas, pirms tiek prasīts vērtējums, lai tos var apskatīt, lemjot. Blakus esošajā `NNN_<klase>_<rank>_grasping.png` satvēriens ir uzzīmēts: sarkans krusts pie `grasp_u_px`, `grasp_v_px` un abi pirkstu gali fuksīnā. Atkārtots mēģinājums saņem jaunu numuru, nekas netiek pārrakstīts |

`targets.csv` satur to pašu ģeometriju **katram** objektam, ko detektors atrada katrā ciklā, satverts
vai nē, ar tām pašām kolonnu nozīmēm, plus `image_axis_deg` (garā ass attēlā), `centroid_on_mask`
(0, ja C formas maskas centroīds atrodas ārpus objekta), `x_cam_mm` un `y_cam_mm` (centroīds kameras
koordinātās), `z_cam_m` (cik tālu tas bija no kameras, metros; pēc tā sakārto sarakstu) un
`z_source` (vai augstums nāca no loga ap centroīdu, no mediānas pār visu masku vai nekur).

## Patiesās pozīcijas

```powershell
python robot/ground_truth.py
python robot/robot_trash_picker.py --calibration robot/T_base_cam_home_table3.npy --conf 0.7 --experiment s2_rep1 --ground-truth experiments/ground_truth/s2_rep1.csv
```

`ground_truth.py` izveido veidnes `experiments/ground_truth/s1_rep1.csv` … `s6_rep3.csv` (esošās
netiek pārrakstītas). Katrā ir kolonnas `object,class,x_mm,y_mm,axis_deg`; ierakstiet katra objekta
izmērīto pozīciju bāzes koordinātās. Fails tiek nolasīts katrā ciklā no jauna, tāpēc to var
papildināt darba laikā.

## Kopsavilkuma tabulas

```powershell
python robot/experiment_summary.py
python robot/results_tables.py
```

`experiment_summary.py` apvieno visus darbus mapē `experiments/` failos `per_experiment.csv` un
`per_class.csv`, plus divi attēli.

**`success_rate` ir `success / (success + fail + recovery)`.** Atjaunošana skaitās pret iekārtu:
robots objektu nepaņēma, un cilvēkam tas bija jāizņem. `skipped`, `not run` un `aborted` summā
neiekļauj, jo tajos neviens nesprieda, vai satvēriens būtu izdevies.

`results_tables.py` veido eksperimentu plāna tabulas mapē `experiments/tables/`: katra satvēriena
koordinātas, pozīcijas kļūda e_d (3D attālums starp centroīdu un satvēriena punktu), orientācijas
kļūda e_o, un veiksmīgie, neveiksmīgie satvērieni un atjaunošanas pa objektiem un scenārijiem
(`grasps.csv`, `grasp_quality.csv`, `outcomes_by_object.csv`, `outcomes_by_scenario.csv`,
`results.md`).

## Atjaunošanas taustiņš

Dažus objektus roka vienkārši nespēj paņemt — pārāk plakani, pārāk tuvu sienai, slikti detektēti.
Nospiediet `r` jebkurā vērtējuma jautājumā: izņemiet objektu pats, un rinda tiek ierakstīta kā
`recovery`, nevis kā vēl viena parasta neveiksme, lai vēlāk tos var atšķirt.

Pēc trim mēģinājumiem vienā vietā jautājums par to atgādina. Ņemiet vērā, ka darbs vienmēr mērķē uz
kamerai tuvāko objektu, tāpēc objekts, ko tas nevar paņemt, tiks piedāvāts katrā ciklā, līdz tas
ir novākts.

---

# Vispirms izmēriet

Trīs vērtības kodā nosaka, ko nozīmē ierakstītie dati, un tās ir jāpārbauda pret īsto iekārtu.
Kodā tās ir atzīmētas ar reklāmkarogu:

- **`FINGER_HALF_OPEN_MM` failā `robot/pick_sequence.py`** — cik tālu katrs pirksta gals atrodas no
  rīka centra, kad satvērējs ir atvērts. Pašlaik 56 mm RG6 satvērējam. No tā tiek rakstīti
  `finger1_*`/`finger2_*` un zīmēti pirkstu punkti RobotStudio pārklājumā un `_grasping` attēlos,
  tāpēc, ja īstais rīks atšķiras, mainiet tikai šo vienu konstanti — viss lasa no tās. (Pirkstu
  pozīcijas no darbiem pirms tās maiņas nav salīdzināmas.)
- **`grasp_z_for` failā `robot/pick_sequence.py`** — atgriež objekta uztverto augšējo virsmu bez
  izmaiņām, un kodā ir atzīmēts, ka to vēl jānoregulē. Salīdziniet `grasp_z_mm` ar `det_z_mm` dažās
  rindās, lai redzētu, ko tas patiesībā dara.
- **Kalibrācija** — `robot/T_base_cam_home_table3.npy` nosaka, kur kamera ir attiecībā pret robotu.
  Viss augstāk milimetros ir tikai tik labs, cik šis fails. `err_xy_mm` ar `--ground-truth` ir veids,
  kā to pārbaudīt.
