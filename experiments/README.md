# experiments/

Eksperimentu mapes, ko ieraksta `robot/robot_trash_picker.py --experiment NOSAUKUMS`, un diagrammas,
kas veidotas no tajos novērotā.

- `Good experments/` – saglabātie eksperimenti, viena mape katram atkārtojumam, katrā `notes.txt`,
  `picks.csv`, `targets.csv`, `meta.json` un katra satvēriena attēli.
- `ground_truth/` – objektu patiesās pozīcijas, viens CSV katram scenārijam un atkārtojumam; tiek
  nodots darbam ar `robot_trash_picker.py --ground-truth`.
- `observation_figures.py` – secības kļūdu stabiņu diagrammas (aprakstītas zemāk).
- `z_difference_figures.py` – satvēriena augstuma stabiņu diagrammas (aprakstītas zemāk).
- `confidence_figures.py` – detekcijas ticamības kastveida diagrammas (aprakstītas zemāk).

Pastāv četri dažādi kopsavilkumi, un tie nepārklājas:

| kas | ko veido | no kā |
| --- | --- | --- |
| satvērienu sekmīgums un pozīcijas kļūda pa klasēm | `robot/experiment_summary.py` | `picks.csv` / `targets.csv`, automātiski |
| secības un klasifikācijas kļūdas | `observation_figures.py` | zemāk minētie CSV, saskaitīti ar roku no `notes.txt` |
| satvēriena augstums pret izmērīto detekcijas dziļumu | `z_difference_figures.py` | `z_diff_by_*.csv`, aprēķināti no `picks.csv` |
| cik pārliecināts bija detektors | `confidence_figures.py` | `class_conf.csv`, `picks.csv` neapstrādātā `conf` kolonna |

Ievērojiet atšķirību datu izcelsmē: secības kļūdas ir cilvēka nolasītas no `notes.txt` un
saskaitītas, tāpēc šie CSV tiek uzturēti ar roku. Z nobīdes un ticamības skaitļi nāk tieši no
kolonnām, kas jau ir `picks.csv`, tāpēc šos CSV jebkurā brīdī var aprēķināt no jauna.

## Kā pārbaudīt rezultātus

Visi rezultāti atrodas mapē `Good experments/`. Katram CSV blakus ir tāda paša nosaukuma PNG.

| ko gribat pārbaudīt | kur skatīties |
| --- | --- |
| kā gāja katrs satvēriens | `<mape>/picks.csv` (kolonnas aprakstītas galvenajā `README.md`) un `<mape>/NNN_*_grasping.png` |
| ko operators novēroja | `<mape>/notes.txt`; apkopots `observations_summary.txt` |
| satvērienu skaits un sekmīgums | `picks.csv` kolonna `verdict` (126 `success`, 1 `failure`) |
| Z nobīde | `z_diff_by_class.csv`/`.png`, `z_diff_by_scenario.csv`/`.png` |
| nepareiza secība | `wrong_orders.csv`/`.png`, `wrong_objects.csv`/`.png`, `ignored_objects.csv`/`.png` |
| nepareiza klasifikācija | `wrong_classes.csv`/`.png` |
| ticamība | `class_conf.csv`, `conf_by_class.png`, `conf_by_scenario.png` |

Lai pārliecinātos, ka diagrammas atbilst datiem, palaidiet skriptus no jauna (sk. zemāk) un
salīdziniet ar CSV. Z nobīdes un ticamības CSV ir aprēķināti no `picks.csv`, tāpēc katru skaitli var
izsekot līdz konkrētai `picks.csv` rindai un tās satvēriena attēlam.

## observation_figures.py

Zīmē trīs stabiņu diagrammas no trim ar roku uzturētiem CSV mapē `Good experments/`, katru PNG
saglabājot blakus tā CSV ar tādu pašu nosaukumu:

| CSV | PNG | ko tā parāda |
| --- | --- | --- |
| `wrong_orders.csv` | `wrong_orders.png` | nepareizā secībā veikto satvērienu skaits katrā scenārijā, viens stabiņš katram scenārijam |
| `wrong_objects.csv` | `wrong_objects.png` | cik reižu katrs objekts tika satverts par agru, viens stabiņš katram objektam |
| `ignored_objects.csv` | `ignored_objects.png` | katram scenārijam – kurš objekts bija jāsatver un cik reižu tas tika izlaists: viena **grupa** katram scenārijam, viens stabiņš katram izlaistajam objektam, tātad scenārijam ar trim izlaistiem objektiem ir trīs stabiņi |

Skaitļu skaidrojums vārdos ir failā `Good experments/observations_summary.txt`. Klasifikācijas
kļūdu diagramma `wrong_classes.png` tiek zīmēta no `wrong_classes.csv` tāpat.

### Palaišana

Sistēmas Python nav matplotlib, tāpēc vispirms aktivizējiet projekta venv (tajā pašā, ar ko darbina
robotu). No projekta mapes:

```powershell
python experiments\observation_figures.py
```

Iespējas:

```bash
--only wrong_objects          # pārzīmēt tikai vienu diagrammu, kamēr to pielāgojat; var atkārtot
--out-dir plots_for_text      # saglabāt PNG citur (pēc noklusējuma – blakus CSV)
--csv-dir DIR                 # lasīt CSV no citas mapes
--dpi 300                     # pēc noklusējuma 200
```

### Diagrammu izskata maiņa

Viss atrodas **EDIT HERE** blokā `observation_figures.py` sākumā. Zem tā bloka nekas nav jāmaina.

**Ass garums (diapazons, ko ass aptver)** – `ylim` diagrammas `FigureStyle`. `ylim=(0, 30)`
nofiksē skaita asi, tā divas diagrammas var salīdzināt vienā mērogā; `ylim=None` pielāgo asi CSV
datiem. `xlim` dara to pašu kategoriju asij. Ja nofiksētais `ylim` ir īsāks par datiem, skripts to
paziņo stderr, nevis klusi nogriež stabiņus:

```
warning: wrong_orders.png ylim tops out at 10 but the data reaches 26 -- bars are clipped, widen ylim
```

**Virsraksti un asu nosaukumi** – `title`, `xlabel`, `ylabel` tajā pašā `FigureStyle`. Katrai
diagrammai viens objekts: `WRONG_ORDERS_STYLE`, `WRONG_OBJECTS_STYLE`, `IGNORED_OBJECTS_STYLE`. Tajos
ir arī `figsize` (attēla izmērs collās), `tick_rotation` (gariem nosaukumiem), `bar_colour`,
`bar_width`, `value_labels` (skaitlis virs katra stabiņa) un `legend_title`.

**Nosaukums zem stabiņa** – vārdnīca `LABELS`, kas pārveido CSV tekstu diagrammā rādāmajā tekstā
stabiņiem, grupām un leģendai. Tā ir aizstājēju tabula: vērtība, kuras tajā nav, tiek zīmēta tieši tā,
kā rakstīta CSV, un rindas dzēšana atgriež CSV tekstu. Tā CSV var paturēt saīsinājumus, bet
diagrammās būt pilni nosaukumi.

```python
LABELS = {
    "brown glass bottle": "Brūna stikla pudele",
    "Scenario 2": "2. scenārijs",
}
```

**Stabiņu krāsas grupētajā diagrammā** – vārdnīca `COLOURS` ar objekta CSV nosaukumu kā atslēgu, tāpēc
objekts, kas parādās divās grupās, abās ir vienā krāsā. Neuzskaitītie objekti saņem nākamo krāsu no
`FALLBACK_COLOURS`.

**Stabiņu secība** – rindu secība CSV. Skripts nekad nekārto, tāpēc, lai mainītu secību diagrammā,
jāmaina rindu secība CSV.

### CSV rediģēšana

Parasts CSV ar virsraksta rindu; skripts lasa tikai vajadzīgās kolonnas un pārējās ignorē (tā
`wrong_orders.csv` kolonna `documented_takes` netiek zīmēta). Trūkstoša kolonna ir kļūda, kas
nosauc kolonnas, kas failā ir.

| fails | lasītās kolonnas |
| --- | --- |
| `wrong_orders.csv` | `scenario`, `wrong_order_picks` |
| `wrong_objects.csv` | `object`, `times_picked_too_early` |
| `ignored_objects.csv` | `scenario`, `expected_object`, `times_skipped` |

Failā `ignored_objects.csv` grupas ir atšķirīgās `scenario` vērtības to pirmās parādīšanās secībā, ar
vienu rindu katram izlaistajam objektam:

```csv
scenario,expected_object,times_skipped
Scenario 3,plastic bottle,13
Scenario 3,toilet roll,5
Scenario 3,cola can,1
```

Scenāriji ar skaitu 0 paliek `wrong_orders.csv` un diagrammā ir tukša vieta uz ass. Ievērojiet, ka
0 pati par sevi ir neviennozīmīga: 4. scenārijs tika dokumentēts un tiešām nedeva secības kļūdas,
bet 1. scenārijam vispār nav `notes.txt`, tāpēc tā 0 nozīmē "nav reģistrēts". Kolonna
`documented_takes` saglabā šo atšķirību datos, lai gan diagramma to nerāda. Ja negribat, lai
1. scenārijs būtu redzams, izdzēsiet tā rindu.

## z_difference_figures.py

Zīmē divas stabiņu diagrammas no diviem CSV mapē `Good experments/`, katru PNG saglabājot blakus tā
CSV ar tādu pašu nosaukumu:

| CSV | PNG | ko tā parāda |
| --- | --- | --- |
| `z_diff_by_class.csv` | `z_diff_by_class.png` | viens stabiņš katrai materiāla klasei: stikls, metāls, papīrs, plastmasa |
| `z_diff_by_scenario.csv` | `z_diff_by_scenario.png` | viens stabiņš katram scenārijam, 1 līdz 6 |

Stabiņš ir vidējais attālums starp diviem augstuma nolasījumiem, virs tā kā kļūdas josla zīmēta
standartnovirze. Abu CSV pēdējā rinda `all` satur kopsummu pār visiem satvērieniem; diagrammas to
izlaiž, jo kopsummas zīmēšana blakus grupām, no kurām tā sastāv, katru satvērienu ieskaitītu divreiz.

### Palaišana

```powershell
python experiments\z_difference_figures.py
```

Iespējas ir tādas pašas kā `observation_figures.py`:

```bash
--only z_diff_by_class        # pārzīmēt tikai vienu diagrammu; var atkārtot
--out-dir plots_for_text      # saglabāt PNG citur (pēc noklusējuma – blakus CSV)
--csv-dir DIR                 # lasīt CSV no citas mapes
--dpi 300                     # pēc noklusējuma 200
```

### Diagrammu izskata maiņa

Viss atrodas **EDIT HERE** blokā `z_difference_figures.py` sākumā. Zem tā bloka nekas nav jāmaina.

**Ass garums** – `ylim` diagrammas `FigureStyle`. `ylim` ir milimetru ass, `xlim` – kategoriju
ass. Abas diagrammas apzināti nofiksētas uz `ylim=(0.0, 1.3)`: vienāds diapazons abos PNG nozīmē, ka
stabiņš vienā tiek lasīts tajā pašā mērogā kā otrā, tāpēc tās var likt blakus darbā. **Ass
augšējā robeža 1,3 mm nav maksimālā kļūda** – stabiņi rāda vidējās vērtības, bet atsevišķa
satvēriena lielākā nobīde ir 1,9 mm. Ar `ylim=None` diagramma pielāgojas saviem datiem, bet tad
salīdzināšana zūd. Ja nofiksētais diapazons ir īsāks par datiem, skripts to paziņo stderr un ņem vērā
arī kļūdas joslas augšu, ne tikai stabiņu:

```
warning: z_diff_by_scenario.png ylim tops out at 0.5 but the data reaches 1.17 -- bars are clipped, widen ylim
```

**Virsraksti un asu nosaukumi** – `title`, `xlabel`, `ylabel` tajā pašā `FigureStyle`. Katrai
diagrammai viens objekts: `CLASS_STYLE`, `SCENARIO_STYLE`. Tajos ir arī `figsize`, `tick_rotation`,
`bar_colour`, `bar_width`, `value_labels` (skaitlis virs katra stabiņa), `value_label_fmt` (cik
zīmes aiz komata; tie ir milimetri, tāpēc pēc noklusējuma divas), `error_colour` un
`error_capsize` (kļūdas joslas galu platums).

**Nosaukums zem stabiņa** – vārdnīca `LABELS`, kas darbojas tāpat kā iepriekš: vērtība, kuras tajā
nav, tiek zīmēta tieši tā, kā rakstīta CSV.

```python
LABELS = {
    "glass": "Stikls",
    "scenario1": "1. scenārijs",
}
```

**Kuri skaitļi tiek zīmēti** – `BAR_COLUMN` un `ERROR_COLUMN`, kas nosauc divas no zemāk aprakstītajām
CSV kolonnām. Pēc noklusējuma `mean_abs_mm` un `sd_abs_mm`. Noderīgas alternatīvas:

| `BAR_COLUMN` | `ERROR_COLUMN` | ko iegūstat |
| --- | --- | --- |
| `mean_abs_mm` | `sd_abs_mm` | cik liela parasti ir nobīde (noklusējums) |
| `mean_abs_mm` | `se_mm` | tie paši stabiņi ar daudz īsākām kļūdas joslām |
| `mean_mm` | `sd_mm` | nobīde ar zīmi, kas var būt negatīva |

**Vai kļūdas josla drīkst iet zem nulles** – `CLIP_ERROR_AT_ZERO`, pēc noklusējuma ieslēgts.
Noklusējuma stabiņi rāda lielumu, kas nevar būt mazāks par nulli, taču stiklam un 6. scenārijam
standartnovirze ir lielāka par vidējo vērtību, tāpēc neapgriezta josla sniegtos zem ass. Apgriešana
aptur joslas apakšējo daļu pie nulles un augšējo atstāj. **Izslēdziet to, ja `BAR_COLUMN` maināt uz
`mean_mm` ar zīmi** – tur negatīva nobīde ir likumīga, un apgriešana paslēptu reālus datus.

**Kuras rindas tiek izlaistas** – `SKIP_GROUPS`, kas ir `{"all"}`. Iztukšojiet kopu, lai arī
kopsummu zīmētu kā stabiņu.

**Stabiņu secība** – rindu secība CSV. Skripts nekad nekārto.

### Ko nozīmē Z nobīdes CSV

**Kas tiek salīdzināts.** Katram satvērienam ir divas atsevišķas atbildes uz jautājumu "cik augstu ir
objekta augšpuse?":

- `grasp_z_mm` failā `picks.csv` – augstums, līdz kuram robotam tika likts nolaist rīku
  (dziļuma mediāna 9 × 9 pikseļu logā ap centroīdu);
- `det_z_mm` failā `picks.csv` – ko dziļuma kamera izmērīja tajā pašā vietā (dziļuma mediāna
  7 × 7 mm laukumā ap to pašu punktu).

Šie CSV apkopo starpību starp abiem, **Δz = `grasp_z_mm` − `det_z_mm`**, milimetros. Abi skaitļi nāk
no viena kameras kadra, nolasīti nedaudz atšķirīgos laukumos, tāpēc starpība ir programmatūras
pašpārbaude: tā parāda, vai robotam dotais augstums ir tas, ko kamera redzēja. Tā **nemēra**, vai
robots atrada pareizo objektu vai novietoja satvērēju pareizajā vietā – tam vajadzīgas patiesās
pozīcijas mapē `ground_truth/`. Tā arī nemēra, cik tālu satvērējs ir no īstās virsmas – tam vajadzīgi
neatkarīgi augstuma mērījumi.

**Kāpēc diagrammās ir `mean_abs_mm`, nevis `mean_mm`.** Apmēram tikpat daudz satvērienu ir nedaudz
par augstu kā par zemu, tāpēc, vidējojot starpības ar zīmēm, tās savstarpēji dzēšas un katra grupa
nonāk tuvu nullei. Tas ir pareizs un nomierinošs rezultāts – sistemātiskas nobīdes nekur nav –, bet
dod četrus vienādus plakanus stabiņus, kas neko nepasaka. Ja vispirms atmet zīmi un tikai tad vidējo,
iegūst, cik liela parasti ir nobīde neatkarīgi no virziena, un to ir vērts rādīt diagrammā.

**Kolonnas.** Viena rinda katrai grupai plus rinda `all`. Viss, izņemot `group` un `n`, ir milimetros.

| kolonna | ko tā nozīmē |
| --- | --- |
| `group` | par kuru klasi vai scenāriju ir rinda; `all` – visi satvērieni kopā |
| `n` | cik satvērienu ir rindā |
| `mean_mm` | vidējā starpība ar zīmi. Pozitīva nozīmē, ka rīkam lika iet *augstāk* par kameras izmērīto, negatīva – zemāk. Visur tuvu nullei |
| `sd_mm` | cik izkliedētas bija starpības. Lielāks skaitlis nozīmē, ka abi nolasījumi saskanēja mazāk; par virzienu tas neko nesaka |
| `se_mm` | cik nenoteikta ir pati `mean_mm` vērtība. Atšķirībā no `sd_mm` tā samazinās, krājoties satvērieniem, tāpēc to izmanto, jautājot "vai šīs grupas vidējā tiešām atšķiras no nulles?" |
| `ci95_lo_mm`, `ci95_hi_mm` | diapazons, kurā ar 95 % ticamību atrodas patiesā vidējā vērtība. **Ja tas ietver nulli, grupai nav konstatējamas nobīdes** |
| `mean_abs_mm` | vidējā starpība bez zīmes – parastais nesakritības *lielums*. Tas ir stabiņa augstums diagrammās |
| `sd_abs_mm` | cik šis lielums mainījās starp satvērieniem. Tā ir kļūdas josla diagrammās |
| `rms_mm` | cits lielumu vidējošanas veids, kas dažām lielām starpībām piešķir lielāku svaru nekā `mean_abs_mm`. Citējiet vienu no tiem, ne abus |
| `median_mm` | vidējā starpība pēc rindas satvērienu sakārtošanas. Atšķirībā no `mean_mm` dažas neparastas vērtības to neietekmē, tāpēc mediāna, kas tālu no vidējā, liecina par izlēcējiem |
| `min_mm`, `max_mm` | visnegatīvākā un vispozitīvākā atsevišķā starpība rindā |

**No kurienes nāk skaitļi.** Aprēķināti no `grasp_z_mm` un `det_z_mm` kolonnām visos `picks.csv`
mapē `Good experments/`. Iekļauti 124 no 127 satvērieniem; pārējiem trim `det_z_mm` ir tukšs, jo
nolases laukumā netika neviena derīga dziļuma pikseļa, tāpēc nav otra nolasījuma, ar ko salīdzināt.
Scenārija numurs ņemts no mapes nosaukuma, klase – no kolonnas `class`.

**Viena piezīme parakstam.** 6. scenārija stabiņš ir redzami augstāks (vidēji 0,54 mm), bet
5. scenārijā (0,29 mm) nobīde ir tāda pati kā 2. scenārijā. Kārdinājums to lasīt kā izkārtojumu,
kam vajadzīga augstuma korekcija, ir nepamatots. Apmēram vienā satvērienā no pieciem rodas atsevišķa,
aptuveni milimetru liela nesakritība jebkurā virzienā, kad abi nolases laukumi pārklāj objekta malu un
nolasa dažādus dziļumus. 6. scenārijā tādu vienkārši bija vairāk. Ja datus ierobežo ar satvērieniem,
kuru nobīde ir mazāka par 0,5 mm, atšķirība starp scenārijiem vairs nav statistiski konstatējama, un
6. scenārijā ir tikai 10 satvērieni. Aprakstiet šos stabiņus kā *mērījumu izkliedi*, nevis kā
scenārijam raksturīgu kalibrācijas nobīdi.

## Kā lasīt kastveida diagrammu

Nākamās sadaļas divas diagrammas ir **kastveida diagrammas** (box plot), kas izskatās pavisam citādi
nekā iepriekšējās stabiņu diagrammas un tiek lasītas citādi. Ja ar tām neesat saskāries, šī sadaļa
paskaidro visu no sākuma; ja esat, izlaidiet to.

Stabiņu diagramma rāda vienu skaitli katrai grupai – parasti vidējo – un pārējo atmet. Kastveida
diagramma saglabā visus skaitļus un parāda, kā tie izkliedēti, tāpēc vienā skatienā redzama tipiskā
vērtība, cik grupa mainījās un kuri atsevišķi mērījumi bija neparasti. Šeit katra kaste ir veidota
no visiem vienas grupas satvērieniem: viena kaste katrai materiāla klasei pirmajā diagrammā, viena
katram scenārijam otrajā.

Viena kaste ar nosauktām daļām:

```
   0.96  ┬      ← augšējās ūsas gals: augstākā parastā vērtība
         │
         ┼      ← kastes augša (Q3): ceturtdaļa satvērienu ir virs tās
   0.93  ├───┤
         │   │  ← pati kaste: satvērienu vidējā puse
   0.91  ├━━━┤  ← mediāna: puse satvērienu virs, puse zem
         │   │
   0.89  ├───┤  ← kastes apakša (Q1): ceturtdaļa satvērienu ir zem tās
         │
         ┼      ← apakšējās ūsas gals: zemākā parastā vērtība
   0.85  ┴
         ○      ← izlēcēji: atsevišķi satvērieni tālu ārpus pārējiem
   0.83  ○
   0.81  ○
```

Pa daļām:

- **Līnija pāri kastes vidum ir mediāna.** Puse grupas satvērienu ir virs tās, puse zem. Tā ir
  grupas tipiskā vērtība. Tā apzināti nav vidējā – viens ļoti slikts satvēriens vidējo pavelk uz
  leju, bet mediānu gandrīz nemaina.
- **Kaste aptver satvērienu vidējo pusi**, no 25. procentiles apakšā (Q1 – ceturtdaļa satvērienu ir
  zem tās) līdz 75. augšā (Q3 – ceturtdaļa ir virs tās). Kastes augstumu sauc par **starpkvartiļu
  diapazonu**. Tā ir daļa, kas jāskatās, vērtējot konsekvenci: **īsa kaste nozīmē, ka detektors deva
  ļoti līdzīgas vērtības, gara – ka tās izkliedējās.**
- **Ūsas ir tievās līnijas virs un zem kastes**, ar īsu horizontālu galu. Tās sniedzas līdz
  tālākajam satvērienam, kas vēl skaitās parasts, t. i., ne tālāk par pusotru kastes augstumu ārpus
  kastes. Tās **ne vienmēr** sasniedz augstāko un zemāko satvērienu – to rāda punkti.
- **Katrs punkts ir viens atsevišķs satvēriens** ārpus ūsām. Tos sauc par izlēcējiem. Punkts ir
  reāls mērījums, nevis diagrammas kļūda: tas nozīmē, ka viens konkrēts objekts vienā konkrētā ciklā
  saņēma daudz zemāku vērtību nekā pārējie tā grupā. Tieši šiem satvērieniem ir vērts atvērt
  saglabāto attēlu.
- **Mazais rombs ir vidējā vērtība**, zīmēta, lai to varētu salīdzināt ar mediānas līniju. Ja rombs
  ir manāmi zem mediānas, to pavelk uz leju zemie izlēcēji – ātrs veids, kā redzēt, ka grupai ir
  slikta "aste".

Divu kastu salīdzināšana:

| ko redzat | ko tas nozīmē |
| --- | --- |
| viena kaste ir augstāk par otru | šī grupa kopumā ieguva labākas vērtības |
| viena kaste ir garāka | šīs grupas vērtības bija mazāk konsekventas |
| gara apakšējā ūsa vai punkti zem tās | parasti labi, bet laiku pa laikam būtiski sliktāk |
| kastes lielā mērā pārklājas | grupas būtiski neatšķiras; nevar apgalvot, ka viena bija labāka |

**Piemērs.** Kreisā kaste `conf_by_class.png` ir stikls, veidota no 33 satvērieniem. Tās mediāna ir
0,910, tātad puse satvērienu ieguva vairāk par 0,910 un puse mazāk. Kaste ir no 0,891 līdz 0,925,
tātad vidējie aptuveni 17 satvērieni visi bija šajā šaurajā joslā – detektors stiklu atpazina ļoti
konsekventi. Ūsas sniedzas no 0,847 līdz 0,961, zemākā un augstākā *parastā* vērtība. Zem apakšējās
ūsas ir trīs punkti – 0,826, 0,810 un 0,807: trīs atsevišķi satvērieni, kuros detektors bija manāmi
mazāk pārliecināts nekā parasti. Vienā teikumā: *stikls parasti tika atpazīts ar ticamību ap 0,91,
gandrīz vienmēr starp 0,89 un 0,93, un trīs satvērienos no 33 tā nokritās līdz aptuveni 0,81.*

**Divas lietas, kam pievērst uzmanību šajās diagrammās:**

- **Y ass sākas no 0,70, nevis no 0.** Visas ticamības vērtības datos ir starp 0,724 un 0,961, un
  pilnā 0–1 asī kastes būtu saspiestas līdz dažiem procentiem augstuma un nesalasāmas. Ass
  apgriešana palielina atšķirības – tas arī ir mērķis –, bet **augstumus nevar lasīt kā proporcijas**:
  kaste, kas izskatās divreiz garāka, nav divreiz lielāka.
- **Grupas nav vienāda izmēra** – no 12 līdz 41 satvērienam. Tāpēc zem katras kastes ir `n=`. No 12
  satvērieniem veidota kaste ir daudz vājāks kopsavilkums nekā no 41, un tās ūsas un kvartiles
  mainīsies daudz vairāk, ja pievieno vai noņem vienu eksperimentu. Mazās grupas uzskatiet tikai par
  orientējošām.

## confidence_figures.py

Zīmē divas kastveida diagrammas, abas no `Good experments/class_conf.csv`, un saglabā abus PNG
blakus tam:

| PNG | ko tā parāda |
| --- | --- |
| `conf_by_class.png` | viena kaste katrai materiāla klasei: stikls, metāls, papīrs, plastmasa |
| `conf_by_scenario.png` | tie paši 127 satvērieni sagrupēti citādi, viena kaste katram scenārijam, 1 līdz 6 |

Atšķirībā no abiem pārējiem skriptiem, kur katrs CSV veido vienu tāda paša nosaukuma PNG, **abas
šīs diagrammas lasa vienu un to pašu CSV** un atšķiras tikai ar kolonnu, pēc kuras grupē. `take` un
`cycle` ir failā, bet neviena diagramma tos neizmanto.

CSV satur vienu rindu katram satvērienam – neapstrādātus skaitļus, nevis kopsavilkumu –, tāpēc
kvartiles, ūsas un izlēcējus aprēķina pati matplotlib. Starpā nekas nav iepriekš aprēķināts, tāpēc
katru kasti diagrammā vienmēr var izsekot līdz konkrētām CSV rindām.

### Palaišana

```powershell
python experiments\confidence_figures.py
```

Iespējas ir tādas pašas kā abiem pārējiem skriptiem:

```bash
--only conf_by_class          # pārzīmēt tikai vienu diagrammu; var atkārtot
--out-dir plots_for_text      # saglabāt PNG citur (pēc noklusējuma – blakus CSV)
--csv-dir DIR                 # lasīt CSV no citas mapes
--dpi 300                     # pēc noklusējuma 200
```

### Diagrammu izskata maiņa

Viss atrodas **EDIT HERE** blokā `confidence_figures.py` sākumā. Zem tā bloka nekas nav jāmaina.

**Ass garums** – `ylim` diagrammas `FigureStyle`. `ylim` ir ticamības ass, `xlim` – kategoriju ass.
Abas diagrammas nofiksētas uz `ylim=(0.70, 1.00)`, lai kaste vienā tiktu lasīta tajā pašā mērogā kā
otrā; `ylim=None` pielāgo katru diagrammu tās datiem. Atšķirībā no stabiņu skriptiem šeit pārbaude ir
**divpusēja** – ticamībai ir nozīmīga apakšējā aste, un pārāk augsta apakšējā robeža nomestu
izlēcējus no diagrammas bez pēdām, tāpēc tiek ziņots par abiem galiem:

```
warning: conf_by_class.png ylim tops out at 0.95 but the data reaches 0.961 -- raise the top of ylim
warning: conf_by_class.png ylim starts at 0.8 but the data reaches down to 0.724 -- lower the bottom of ylim
```

**Virsraksti un asu nosaukumi** – `title`, `xlabel`, `ylabel` tajā pašā `FigureStyle`. Katrai
diagrammai viens objekts: `CLASS_STYLE`, `SCENARIO_STYLE`.

**Kastes daļas** – arī `FigureStyle`, viens iestatījums katrai iepriekš nosauktajai daļai:

| lauks | ko tas maina |
| --- | --- |
| `box_width`, `box_colour`, `edge_colour` | pašu kasti, tās kontūru, ūsas un to galus |
| `median_colour`, `median_width` | mediānas līniju pāri kastei |
| `whis` | cik tālu sniedzas ūsas, kastes augstumos ārpus kastes. Noklusējums 1,5 ir ierastā konvencija; palielinot to, izlēcēji kļūst par ūsas daļu |
| `show_fliers`, `flier_colour`, `flier_marker`, `flier_size` | izlēcēju punkti. `show_fliers=False` tos paslēpj pavisam |
| `show_means`, `mean_colour`, `mean_marker`, `mean_size` | vidējās vērtības rombs |
| `n_labels`, `n_label_fmt` | `n=` skaits zem katras kastes |
| `figsize`, `tick_rotation` | attēla izmērs collās un garu nosaukumu pagrieziens |

**Nosaukums zem kastes** – vārdnīca `LABELS`, kas darbojas tāpat kā abos pārējos skriptos. Scenāriju
kolonnā ir vienkārši skaitļi, tāpēc tās atslēgas ir `"1"` līdz `"6"`.

```python
LABELS = {
    "glass": "Stikls",
    "1": "1. scenārijs",
}
```

**Kastu secība** – `CLASS_ORDER` un `SCENARIO_ORDER`, kas nosauc grupas no kreisās uz labo. Tukšs
kortežs nozīmē secību, kādā grupas pirmo reizi parādās CSV. Nosaukums sarakstā bez datiem un grupa
datos, kas sarakstā aizmirsta, abi tiek paziņoti stderr – aizmirstā tik un tā tiek zīmēta labajā
malā, tāpēc scenārija pievienošana datiem nevar to klusi pazaudēt no diagrammas.

**Kura kolonna tiek zīmēta** – `VALUE_COLUMN`, kas ir `conf`.

### CSV, ko tas lasa

`class_conf.csv`, viena rinda katram satvērienam, 127 rindas no 19 eksperimentu mapēm mapē
`Good experments/` (`scenario2_old` nav iekļauts).

| kolonna | ko tā nozīmē |
| --- | --- |
| `scenario` | 1 līdz 6, ņemts no mapes nosaukuma |
| `take` | kurš scenārija atkārtojums, 1 līdz 4. Diagrammās neizmanto |
| `cycle` | atpazīšanas un satveršanas cikls eksperimentā. Diagrammās neizmanto |
| `class` | detektora piešķirtais materiāls: stikls, metāls, papīrs vai plastmasa |
| `conf` | detektora ticamība šai klasifikācijai, 0 līdz 1. Lielākoties ar trim zīmēm aiz komata |

**Viena piezīme parakstam.** Tās ir to objektu ticamības, kurus sistēma *izvēlējās satvert*, nevis
visu atpazīto objektu. Detekcijas ar pārāk zemu ticamību (zem 0,7 sliekšņa) `picks.csv` nenonāk,
tāpēc apakšējo asti nogriež pašas sistēmas slieksnis. Aprakstiet diagrammas kā *ticamību gadījumos,
kad tika mēģināts satvert*; pilnam sadalījumam vajadzētu kadru detekciju žurnālus mapē `runs/camera/`.
