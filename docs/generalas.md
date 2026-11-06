# Adathalmaz-generátor (Blender)

Kód: `src/generation/`. Beállítások: `configs/generation_config.json`. A generátor determinisztikus: a fények, a napállás, a háttér és az autószín fix; az egyetlen "véletlen" elem az áthaladás fázisa, ami a `seed`-ből és az áthaladás azonosítójából számolódik (lásd lent), tehát újrafuttatva ugyanazt adja.

| Fájl | Szerep |
|---|---|
| `generate_dataset.py` | belépési pont: paraméterek, rács, fázis, animáció, renderelés, manifest, folytatás, `--reset` |
| `blender_scene.py` | út, felfestés, nap, kamera, fázis-burkoló, objektívillesztés, render-beállítások |
| `model_utils.py` | kanonikus autómodell importálása, szigorú ellenőrzése, eltávolítása |
| `normalize_models.py`, `normalization_utils.py` | offline modell-normalizálás (a generátor nem importálja): lásd [normalizalas.md](normalizalas.md) |
| `metadata_writer.py` | `ground_truth.json` írása/olvasása, `metadata.csv` újraépítése |

## Futtatás

A szkriptet Blender futtatja háttérmódban; a saját kapcsolók a `--` után jönnek. A relatív útvonalak a projekt gyökeréhez (`D:\VSD`) viszonyítva értendők, nem az aktuális mappához.

```powershell
E:\Blender\blender.exe --background --factory-startup --python-exit-code 1 --python src/generation/generate_dataset.py -- [kapcsolók]
```

Előbb a modelleket kell normalizálni (egyszer; részletek: [normalizalas.md](normalizalas.md)), mert a generátor csak az `assets/models_normalized` mappából tölt (és ott csak az `<stem>.glb` nevű fájlokat veszi figyelembe):

```powershell
E:\Blender\blender.exe --background --factory-startup --python-exit-code 1 --python src/generation/normalize_models.py -- --input-dir assets/models --output-dir assets/models_normalized --overwrite
```

Próbakör (10 autó, 2 sebesség, 3 szög):

```powershell
E:\Blender\blender.exe --background --factory-startup --python-exit-code 1 --python src/generation/generate_dataset.py -- --output-dir generated_dataset_test --speeds 30,130 --angles 30,60,90 --save-blend generated_dataset_test/preview_scene.blend
```

Teljes rács:

```powershell
E:\Blender\blender.exe --background --factory-startup --python-exit-code 1 --python src/generation/generate_dataset.py -- --models-dir assets/models_normalized --output-dir generated_dataset
```

### A futás sorrendje

1. **Config és jelenet.** A config betöltése és ellenőrzése, a jelenet (út, nap, kamera, render-beállítások) felépítése, és **minden kért szögre** az automatikus objektívillesztés (`[Camera] angle=... lens=... mm`). Ha ez hibát ad (érvénytelen config, vagy `fit_box_m crosses the camera plane`), `Invalid generation config: ...` üzenettel kilép, még mielőtt a kimeneti mappához nyúlna.
2. **Bemenetek.** A `--save-blend` célja, a kimeneti mappa elérési útjai (symlink/junction nincs), és az `--models-dir` összes modelljére a normalizálási jelentés és a kanonikus `.glb` ellenőrzése.
3. **Manifest és törlés.** A meglévő kimenet ellenőrzése (manifest, minden meglévő áthaladás szigorú ellenőrzése, a megváltozott modellek kiválasztása) és a **soron következő összes áthaladás elő-ellenőrzése** (a `--overwrite`-nál és a félkész áthaladásoknál is); csak ezután jön a `--reset` vagy a megváltozott modellek érvénytelenítése, végül a manifest kiírása.
4. **Renderelés** modellenként, sebességenként, szögenként; a végén a `metadata.csv` újraépítése.

## A jelenet

Koordinátarendszer: az út hossztengelye az Y, az autó a +Y irányba halad; X az oldalirány, Z a magasság. A földfelszín Z = 0.

- **Talaj**: 2000 × 2000 m-es, 0,1 m vastag sík (`Ground`, zöldesszürke), Z = -0,075 körül.
- **Út**: `road_width_m` széles (alap 7 m), `road_length_m` hosszú aszfaltlap (`Road`, sötétszürke), a tengelye az Y tengely. A hossz automatikusan számolódik: `max(2000, 2 * (legtávolabbi célpont + (phase_envelope_m + referencia út)/2 + 4,5 + 20))`, a legtávolabbi célpont a 30°-os szögnél van. A kiszámolt érték `road_length_m` néven bekerül a `generation_config`-ba és a manifestbe.
- **Felfestés** (`LaneMarkings`, egy objektumba egyesítve, 12 cm széles, törtfehér): két szélső vonal az út szélétől 0,15 m-re befelé (x = ±(`road_width_m`/2 - 0,15)), és szaggatott középvonal x = 0-n, `dash_length_m` hosszú csíkokkal és `dash_gap_m` közökkel.
- **Autó sávja**: az autó közepe x = `lane_offset_m` (alap 1,75 m), a +X oldali sávban halad. A kamera x = 0-n, az út közepe fölött van.
- **Nap**: egyetlen fix `SUN` fény, energia 2,0, forgatás (25°, -25°, -30°), `shadow_maximum_resolution` = 0,01. A talaj, az út és a felfestés nem vet árnyékot.
- **Háttér (világ)**: egyszínű, (0,35; 0,40; 0,45), erősség 0,8.

### Render-beállítások

Blender EEVEE (`BLENDER_EEVEE`), négyzet alakú RGB PNG (`image_size` × `image_size`), nem átlátszó háttér, `render_samples` TAA-minta, PNG-tömörítés 15. A generátor explicit módon visszaállítja a képet befolyásoló, alapból nem mindig semleges beállításokat:

- **Mozgási elmosódás ki**: `use_motion_blur` kikapcsolva, zársebesség 0, EEVEE motion blur lépések 1, TAA-reprojekció ki. Így a mozgás csak az autó helyzetéből látszik, nem elkenődésből.
- **Mélységélesség (DOF) ki** a kamerán.
- **Színkezelés**: nézet-transzformáció `Standard`, `Look` = `None`, expozíció 0, gamma 1.
- **Színkezelés (kiegészítés)**: görbe és fehéregyensúly ki, megjelenítő eszköz `sRGB`.
- **Árnyék**: a nap árnyéktérkép-felbontása `shadow_resolution_scale` = 0,5 (a széles nézetek is beférjenek az EEVEE 1 GB-os árnyékkészletébe).
- Kompozitor és sequencer ki; nincs border/crop; pixel-arány 1:1; `fps_base` = 1.
- **Jelenet-törlés**: a futás elején minden objektum törlődik, és az árván maradt adatblokkok is (`orphans_purge`), így nem marad semmi az alapjelenetből.

## Kamera geometria

A kamera x = 0, z = `camera_height_m` (alap 5 m) pozícióban áll, a -Y irányba néz. Szenzor: 36 mm széles, vízszintes illesztés (a kép négyzet, így a függőleges is 36 mm).

**Dőlésszög.** `angle_deg` a vízszintestől lefelé mért szög (90° = függőlegesen lefelé néző, bird's-eye). A kamera forgatása Euler (90° - `angle_deg`, 0°, 180°).

**Célpont.** A kamera optikai tengelye a földet itt metszi:

```text
y_aim = -h / tan(angle)        (h = camera_height_m;  angle = 90° esetén y_aim = 0)
```

5 m magasságnál: 30° → -8,66 m, 60° → -2,89 m, 90° → 0 m.

## Áthaladási fázis

Az áthaladás nem `y_aim` körül szimmetrikus: a **középső képkocka** pozíciója áthaladásonként változik, egy szögenként közös, a sebességtől **független** intervallumban. Ez azt szolgálja, hogy az autó helyzete a képen ne árulja el közvetlenül a sebességet.

Jelölések (5 kép, 30 fps): `travel = (frames_per_pass - 1) * (speed_kmh / 3,6) / fps` az áthaladás útja; `fit_travel` ugyanez a `lens_fit_speed_kmh` (alap 130 km/h) sebességgel, alapból 4,815 m.

**Burkoló (envelope).** A `phase_envelope_m` (alap 10 m) a **középső kép** pozíciójának tartománya. Az összes képkockát befoglaló `envelope_y_m` szakasz hossza `phase_envelope_m + fit_travel` (alapból 14,815 m), független a sebességtől. A `passage_envelope` a `[y_aim - hossz, y_aim]` tartományban háromosztású kereséssel keresi azt a középpontot, ahol a `fit_box_m` téglatest vetületének legnagyobb kiterjedése a legkisebb (így az autó a lehető legnagyobb lehet a képen), és ha `y_aim` maga jobb, azt használja. Példa (30°): `envelope_y_m` = `[-22,716; -7,901]`.

**Középső kép támasza.** `middle_frame_support_y_m` = `[y_min + fit_travel/2, y_max - fit_travel/2]`; hossza `phase_envelope_m`, és **minden sebességnél ugyanaz** (30°: `[-20,309; -10,309]`). A középső kép pozíciója ebben egyenletes eloszlású.

**Első kép támasza.** Az első kép a középsőtől `travel/2`-vel hátrébb van: `first_frame_support_y_m` = `[middle_min - travel/2, middle_max - travel/2]`. Hossza szintén `phase_envelope_m`, de a helye sebességfüggő (30°-os szögnél):

| Sebesség | `travel` | az első kép támasza |
|---|---|---|
| 30 km/h | 1,111 m | `[-20,864; -10,864]` |
| 130 km/h | 4,815 m | `[-22,716; -12,716]` |

Az első és az utolsó kép pozíciója tehát még hordoz egy kevés sebesség-információt (a támasz `travel/2`-vel tolódik), a középső képé nem.

**Mintavétel.** `sample_passage_phase`: a `[seed, model_name, speed_kmh, angle_deg]` JSON-jából SHA-256, abból `random.Random`, annak első `random()` értéke a `fraction` (0..1). `middle_y = middle_min + fraction * (middle_max - middle_min)`, `first_y = middle_y - travel/2`. Mivel csak az áthaladás azonosítójától függ, a futások sorrendje, a rács bővítése vagy a megszakítás nem változtatja meg. A `seed` felülírható (`--seed`).

**Objektív (fókusztávolság).** Ha `camera_lens_mm` null (alap), a generátor szögenként illeszti az objektívet úgy, hogy az autó a teljes burkolón mindenhol teljesen látszódjon:

1. A `fit_box_m` téglatestet (`length` az Y, `width` az X, `height` a Z irányban, a talajon, a `lane_offset_m` sávban) a burkoló két szélére teszi (középpont `y_min` és `y_max`); a vetületi koordináták a pozícióban monotonak, így a két végpont az összes közbenső helyzetet is lefedi.
2. Mindkét téglatest 8 sarkát kamera-térbe viszi, és kiszámolja a `max(|x/z|, |y/z|)` maximumot (`max_ratio`).
3. `lens = sensor_width / (2 * fit_margin * max_ratio)`.

Ha a téglatest valamelyik sarka a kamera síkja mögé kerülne, a generátor hibával leáll ("increase camera height").

Az objektív így **csak a szögtől függ** (és a fix beállításoktól: kamera magasság, `fit_box_m`, `fit_margin`, `lane_offset_m`, `phase_envelope_m`, `lens_fit_speed_kmh`), a ténylegesen használt sebességtől és az autótól nem. A `lens_fit_speed_kmh` két dolgot határoz meg: a sebességek felső korlátját, és a burkoló hosszába beszámított referencia-utat (`fit_travel`). Az objektívet a futás elején egyszer számolja ki minden kért szögre, és minden áthaladás ezt az értéket állítja be (nem illeszt újra).

Jelenlegi objektívértékek a próbakörben (`generated_dataset_test`, alap config, GENERATOR_VERSION 6):

| Szög | Objektív |
|---|---|
| 30° | 37,453 mm |
| 60° | 12,996 mm |
| 90° | 4,744 mm |

A futás elején a generátor kiírja a szögenkénti értéket: `[Camera] angle=30 lens=37.453251 mm`. Ha `camera_lens_mm` meg van adva (config vagy `--camera-lens-mm`), az minden szögnél fix objektív, és az illesztés kimarad.

**Láthatóság-ellenőrzés.** Minden képnél a ténylegesen betöltött autó összes részének bounding box-sarkait a kamera képére vetíti. Ha bármelyik kívül esik (vagy a kamera mögött van), figyelmeztetést ír (`WARNING: ... car bounding box outside camera view`), és a `fully_visible` mező `false` lesz. A renderelés ettől még lefut.

## Az autó: kanonikus modell

A generátor **nem normalizál**: kizárólag előre normalizált, kanonikus modelleket tölt be (alapból az `assets/models_normalized` mappából; a normalizálás menetét és a kanonikus alakot a [normalizalas.md](normalizalas.md) írja le). Nincs `car_length_m` és nincs `model_yaw_overrides_deg` a generátor configjában és CLI-jében: a hossz fix 4,5 m, a tájolást és a földre helyezést a normalizálás végzi. A régi kulcsokat érdemes törölni a `generation_config.json`-ból.

**Szigorú kanonikus ellenőrzés** (`validate_normalized_model`, minden betöltéskor): a modell csúcspontjaiból mért befoglaló doboz Y hossza 4,5 m ±1%, a legkisebb Z 0 ±2 mm, az XY közép (0, 0) ±1 cm; csak MESH és EMPTY objektum lehet benne; pontosan egy gyökérobjektuma van, az origóban, elforgatás és skála nélkül (egységmátrix). Ha bármelyik sérül, a generátor `Non-canonical model ...` hibával leáll, és kiírja a normalizáló parancsát. Ezután a gyökeret csak az autó sávjába (`x = lane_offset_m`) tolja el, a modellt nem alakítja.

A láthatóság-ellenőrzés a betöltött modell mesh-részeinek bounding box-sarkait használja.

### Modellnév (stem) szabályok

A modellfájl nevének (kiterjesztés nélkül) meg kell felelnie a `^[A-Za-z0-9][A-Za-z0-9_\-]*$` mintának (betű/szám az elején, utána betű, szám, `_`, `-`); különben `Unsafe model stem` hibával leáll. A generátor az `--models-dir` mappából **csak** az `<stem>.glb` nevű, a mintának megfelelő fájlokat veszi figyelembe (más nevű vagy formátumú fájlt figyelmen kívül hagy), és ez a teljes mappára érvényes, nem csak a `--models` szűrővel kiválasztottakra. A normalizáló a forrásmappában minden támogatott formátumot (`.glb`, `.gltf`, `.fbx`, `.obj`) elfogad, de a stemek ott is egyediek kell legyenek. A normalizáló is ugyanezt a szabályt használja. A stem adja a kimeneti mappa nevét, ezért nem lehet benne útvonal-elválasztó vagy `..`; a pass-mappa útvonalát a kód ellenőrzi, hogy a kimeneti mappán belül maradjon.

## Mozgás

Az autó állandó sebességgel, egyenes vonalban halad +Y irányban; nincs gyorsulás vagy lassulás. A gyökér kulcskockái (Blender-képkockák 1..n, lineáris interpoláció):

```text
v    = speed_kmh / 3,6                      [m/s]
step = v / fps                              [m / kép]
x_i  = lane_offset_m
y_i  = first_y + i * step                   i = 0 .. n-1,  n = frames_per_pass
z_i  = 0
```

A `first_y` az áthaladási fázisból jön (lásd fent). `time_s = i / fps`. Példa (az `audi_a7`, 30 km/h, 30°, a próbakörből): `fraction` = 0,393, `middle_y` = -16,378, `first_y` = -16,933, `step` = 0,2778 m.

## Paraméterrács

| Paraméter | Értékek | Darab |
|---|---|---|
| Autómodell | az `assets/models_normalized/` összes támogatott fájlja, névsorrendben | 10 |
| Sebesség | 30–130 km/h, 10 km/h lépés | 11 |
| Kameraszög | 30°–90°, 10° lépés | 7 |

10 × 11 × 7 = **770 áthaladás**, egyenként `frames_per_pass` = 5 kép, összesen **3850 kép**. Egy áthaladás egy tanítóminta. Feldolgozási sorrend: modell → sebesség → szög.

## Config kulcsok (`configs/generation_config.json`)

A fájlban nem szereplő kulcsokat a `generate_dataset.py` beégetett alapértékei (`DEFAULT_CONFIG`) pótolják. A CLI kapcsolók felülírják a fájlt.

| Kulcs | Alap | Jelentés |
|---|---|---|
| `road_width_m` | 7.0 | az út szélessége (m) |
| `dash_length_m` | 3.0 | a szaggatott középvonal csíkjának hossza (m) |
| `dash_gap_m` | 6.0 | két csík közötti hézag (m) |
| `lane_offset_m` | 1.75 | az autó X pozíciója (m); abszolút értéke kisebb kell legyen, mint `road_width_m`/2 |
| `speeds_kmh` | 30..130, lépés 10 | sebességek (km/h), egész, pozitív, egyedi, legfeljebb `lens_fit_speed_kmh` |
| `angles_deg` | 30..90, lépés 10 | kameraszögek (fok), egész, egyedi, (0, 90] |
| `image_size` | 256 | a négyzet alakú kép oldala (px) |
| `render_samples` | 16 | EEVEE TAA-minták száma |
| `fps` | 30 | képkocka-frekvencia; a képek időköze 1/fps |
| `frames_per_pass` | 5 | képek száma áthaladásonként |
| `camera_height_m` | 5.0 | a kamera magassága (m) |
| `camera_lens_mm` | null | fix objektív (mm); null esetén szögenkénti automatikus illesztés |
| `lens_fit_speed_kmh` | 130 | referenciasebesség: a sebességek felső korlátja és a burkolóba beszámított referencia-út (`fit_travel`) alapja |
| `seed` | 42 | az áthaladási fázis magja |
| `phase_envelope_m` | 10.0 | a középső kép pozíciójának tartománya (m); az összes képet befoglaló burkoló ennél `fit_travel`-lel hosszabb |
| `fit_box_m` | `{length: 4.5, width: 2.0, height: 2.2}` | az illesztett autó-befoglaló téglatest (m); `length` >= 4,5 (a kanonikus hossz) |
| `fit_margin` | 1.10 | biztonsági tényező az illesztésnél (>= 1); nagyobb érték = kisebb autó a képen |

Érvénytelen érték esetén a generátor `Invalid generation config: ...` üzenettel kilép.

## CLI kapcsolók

A `--` után adhatók meg.

| Kapcsoló | Alap | Jelentés |
|---|---|---|
| `--config` | `configs/generation_config.json` | a config JSON útvonala |
| `--models-dir` | `assets/models_normalized` | a normalizált autómodellek mappája (a `normalization_report.json`-nal együtt) |
| `--output-dir` | `generated_dataset` | a kimeneti mappa |
| `--models` | mind | vesszővel elválasztott modellnevek (kiterjesztés nélkül); ismeretlen név hiba |
| `--speeds` | config | vesszővel elválasztott sebességek (km/h), pl. `30,130` |
| `--angles` | config | vesszővel elválasztott szögek (fok), pl. `30,60,90` |
| `--image-size`, `--render-samples`, `--fps`, `--frames-per-pass`, `--seed` | config | egész számú felülírás a megfelelő config kulcsra |
| `--camera-height-m`, `--camera-lens-mm`, `--road-width-m`, `--dash-length-m`, `--dash-gap-m`, `--lane-offset-m`, `--phase-envelope-m` | config | lebegőpontos felülírás a megfelelő config kulcsra |
| `--save-blend` | nincs | a jelenetet ide menti `.blend` fájlként (lásd lent) |
| `--overwrite` | ki | a kész áthaladásokat is újrarenderli (a kalibráció nem változhat, lásd lent) |
| `--reset` | ki | a generátor saját, ellenőrzött kimenetének törlése generálás előtt (lásd lent) |
| `--reset-derived` | ki | `--reset`-tel együtt a `_flow_cache`, `_splits`, `_runs` mappákat is törli; `--reset` nélkül hiba |

Parancssori kapcsolója nincs a `lens_fit_speed_kmh`, `fit_box_m` és `fit_margin` kulcsoknak: ezeket a config fájlban kell módosítani.

## Kimenet

```text
<output-dir>/
|-- <autó_neve>/
|   `-- speed_<kmh, 3 számjegy>_angle_<fok, 2 számjegy>/    pl. speed_030_angle_30
|       |-- frame_0000.png ... frame_0004.png
|       `-- ground_truth.json
|-- generation_manifest.json
`-- metadata.csv
```

### `ground_truth.json` (áthaladásonként)

| Mező | Jelentés |
|---|---|
| `model_name` | az autó neve (fájlnév kiterjesztés nélkül) |
| `model_file` | a modellfájl neve kiterjesztéssel |
| `model_sha256` | a normalizált modellfájl SHA-256-ja |
| `normalization` | a modell származása: `output_sha256`, `source_sha256`, `normalizer_version`, `normalization_config` (lásd manifest) |
| `generator_version` | a generátor verziója (`GENERATOR_VERSION`, jelenleg 6) |
| `passage_phase` | a fázis: `fraction` (0..1), `first_y_m` (az első kép Y pozíciója), `middle_y_m` (a középső kép Y pozíciója), `offset_m` (`middle_y - y_aim`, a pass közepe a célponthoz képest), `envelope_m` (= `phase_envelope_m`), `envelope_y_m` (`[y_min, y_max]`, az összes képet befoglaló szakasz), `travel_m`, `middle_frame_support_y_m`, `middle_frame_index` (`(frames_per_pass - 1)/2`), `middle_frame_distribution` (`"uniform"`), `middle_frame_position_speed_independent` (`true`), `first_frame_support_y_m`, `first_frame_distribution` (`"uniform"`) |
| `speed_kmh` | az autó sebessége (km/h), ez a tanítási címke |
| `speed_mps` | ugyanez m/s-ban |
| `camera_angle_deg` | a kameraszög (fok) |
| `camera_height_m` | a kamera magassága (m) |
| `camera_lens_mm` | az áthaladáshoz használt objektív (mm), a szögtől függ |
| `generation_config` | a teljes, feloldott config (alapértékek + fájl + CLI), plusz a kiszámolt `road_length_m` |
| `fps`, `frames_per_pass`, `image_size` | ugyanazok, mint a configban |
| `frames` | képkockánként: `file`, `frame_index` (0-tól), `time_s` (= `frame_index` / `fps`), `car_position_m` (`[x, y, z]` m, az autó gyökerének helyzete) |
| `fully_visible` | `true`, ha mind az 5 képen az autó teljes befoglaló doboza a képen belül volt |

**Szigorú séma.** Az olvasás (folytatás, törlés-ellenőrzés, `metadata.csv`-építés) mindig ugyanazt a sémát érvényesíti: kötelező mezők és típusok (egész sebesség/szög/fps/képszám/képméret, logikai `fully_visible`), a mappanév egyezik a sebességgel és a szöggel, a `speed_mps`, az `time_s`, a képkockák X/Y/Z pozíciói és a fázis-mezők konzisztensek, a modell hash-e és a `normalization` egyezik a manifesttel, a `generation_config` (a `speeds_kmh` és `angles_deg` nélkül) egyezik a manifest `invariant_config`-jával, és v6-nál a középső tartomány és a támaszok egyeznek a manifest `by_angle_deg` adataival. Hibás `ground_truth.json` esetén a generátor hibával leáll (hiányzó fájl = félkész áthaladás, az nem hiba).

### `metadata.csv`

Áthaladásonként egy sor, a kész `ground_truth.json` fájlokból építve, útvonal szerint rendezve. Oszlopok:

| Oszlop | Jelentés |
|---|---|
| `relative_pass_path` | az áthaladás mappája az `--output-dir`-hez képest, `/` elválasztóval (pl. `audi_a7/speed_030_angle_30`) |
| `model_name` | autó neve |
| `speed_kmh` | sebesség (km/h) |
| `camera_angle_deg` | kameraszög (fok) |
| `camera_height_m` | kamera magassága (m) |
| `fps` | képkocka-frekvencia |
| `frames_per_pass` | képek száma |
| `fully_visible` | `true` / `false` (kisbetűvel) |

A `metadata.csv` minden futás végén újraépül (hiba vagy megszakítás esetén is), és a kimeneti mappa összes kész áthaladását tartalmazza. A végén kiírja: `[Done] N complete passes indexed in ...`.

### `generation_manifest.json` (v6)

A kimeneti mappa gyökerében, minden futás elején frissül (atomikusan). Ez kötődik az adathalmaz kalibrációjához:

| Mező | Jelentés |
|---|---|
| `generator` | `"VSD-generate_dataset"`; ezt azonosítja a `--reset` is |
| `generator_version` | `GENERATOR_VERSION` (6); a geometria, a fázis-elhelyezés vagy a render-kalibráció változásakor növelendő |
| `invariant_config` | a config a `speeds_kmh` és `angles_deg` nélkül, plusz `road_length_m`. Ezeknek meg kell egyezniük minden megtartott áthaladásnál |
| `models` | modellenként (az `--models-dir` **összes** modelljére, nem csak a szűrtekre): `file`, `sha256`, `normalization` |
| `passage_phase` | `envelope_m`, `first_frame_distribution` és `middle_frame_distribution` (`"uniform"`), `middle_frame_position_speed_independent` (`true`), `by_angle_deg`: szögenként `envelope_y_m`, `middle_frame_support_y_m` és sebességenként `first_frame_support_y_m` |
| `preview_blend` | (opcionális) a `--save-blend` fájlneve, ha az a kimeneti mappában van |

A `sha256` a normalizált `.glb` SHA-256-ja. A `normalization` mező **csak a stabil, modellenkénti származási adatot** tartalmazza a `normalization_report.json`-ból: `output_sha256`, `source_sha256`, `normalizer_version` és a ténylegesen alkalmazott beállítás (`car_length_m`, a `cleanup` küszöbök, és az adott modellre érvényes `yaw_overrides_deg` / `z_offset_m` érték). A jelentés ellenőrző mezői (`reimport_check`, `dimensions_m`, `material_count` stb.) nem tartoznak bele, ezért egy `--verify-only` frissítés nem érvényteleníti a kész áthaladásokat. A modell hash-ének egyeznie kell a jelentéssel (`output_sha256`, `output_file`, `normalizer_version`), különben `Missing/stale normalization report` hiba. Külső függőség nincs: a normalizált `.glb` mindent beágyaz.

## Folytatás, `--overwrite`, manifest-ellenőrzés

Egy áthaladás **kész**, ha van érvényes (szigorú sémájú) `ground_truth.json`-ja, a `frames` lista hossza egyezik a `frames_per_pass` értékkel, és minden felsorolt PNG létezik és nem üres. A `ground_truth.json` mindig a képek után, atomikusan készül (lásd lent), ezért egy megszakított áthaladás sosem látszik késznek.

- **Alapesetben (folytatás)**: a kész áthaladásokat a generátor kihagyja (`[Skip] ...`), a hiányzókat vagy félkészeket újrarendereli. Így egy megszakított futás ugyanazzal a paranccsal folytatható. A rács bővíthető (új sebesség, szög, autó), mert ezek nem tartoznak az `invariant_config`-hoz.
- **Manifest-ellenőrzés** (renderelés előtt):
  - Ha a meglévő manifest `invariant_config`-ja eltér a mostani configtól, vagy a manifest nem érvényes v6 manifest, a generátor kilép (`Generation manifest mismatch ...`). Ezen az `--overwrite` **nem** segít, mert a kalibráció nem módosítható megtartott áthaladások mellett: új mappába kell generálni, vagy `--reset`-et használni.
  - Ha vannak áthaladások manifest nélkül, szintén kilép (`Existing passes have no generation manifest`).
  - Minden meglévő áthaladás mappáját megvizsgálja (a nem kiválasztott modellekét is): a `ground_truth.json` érvényes kell legyen a manifesthez képest, és csak a `ground_truth.json` és a számozott `frame_NNNN.png` fájlok lehetnek benne, symlink/junction nélkül; különben `Refusing generation; nothing deleted` üzenettel kilép.
- **Megváltozott modell**: ha egy modell normalizált fájlja (`output_sha256`) vagy a származási/normalizálási rekordja (forrás-hash, normalizáló-verzió, alkalmazott beállítás) megváltozott, a modell összes régi áthaladása érvénytelen. A generátor **csak akkor** törli és generálja újra őket, ha a modell a futásban ki van választva (nincs `--models` szűrő, vagy a szűrő tartalmazza). Ha a változott modellt a `--models` kizárja, a generátor **megtagadja a futást** (`model <név> changed; regenerate it with --models <név> or include it`), és semmit nem töröl: egy részleges futás nem hagyhat vegyes (régi és új modellű) adathalmazt. Érvénytelenítéskor a többi modell megmarad, a `metadata.csv` újraépül (`[Invalidate] <modell>: ...`).
- **Előnézet vagy részhalmaz külön mappába**: ha csak egy-két autót, sebességet vagy szöget akarsz kipróbálni (`--models`, `--speeds`, `--angles`, `--save-blend`), használj **külön `--output-dir`-t** (pl. `generated_dataset_test`), így a fő adathalmaz manifestjét és áthaladásait nem érinti.
- **Elő-ellenőrzés törlés és renderelés előtt**: a generátor mindent megvizsgál, mielőtt bármit törölne vagy írna. (0) A config és a szögenkénti kamera-/objektívillesztés már a futás elején lefutott. (1) A `--save-blend` célja érvényes. (2) Az `--models-dir` **összes** modelljére érvényes a `normalization_report.json`, és a tényleges `.glb` importálva átmegy a kanonikus ellenőrzésen. (3) Minden meglévő áthaladás-mappa megfelel a fenti ellenőrzésnek. (4) A **soron következő minden áthaladás** (a kiválasztott modellek × sebességek × szögek, `--overwrite` esetén és félkész mappákra is) elérési útja biztonságos, és ha a mappa már létezik, a tartalma a manifesthez tartozó, csak számozott PNG-ket és `ground_truth.json`-t tartalmaz. Ha bármi nem stimmel, kilép, és nem töröl semmit. Csak sikeres ellenőrzés után kezdődik a törlés, és a manifest kiírása.
- **`--overwrite`**: nincs kihagyás; minden kért áthaladás újrarenderelődik (a fenti ellenőrzések továbbra is érvényesek). Renderelés előtt a régi `ground_truth.json` törlődik.

## Biztonságos írás

- Minden fontos fájl (`ground_truth.json`, `generation_manifest.json`, `metadata.csv`, a normalizáló jelentése) **atomikusan** íródik: előbb egy privát, kizárólagosan létrehozott ideiglenes fájlba, majd átnevezéssel kerül a helyére; megszakításkor nem marad félig írt fájl a végleges néven.
- Az írás **megtagad** minden olyan útvonalat, amelynek eleme (a célfájl vagy a kimeneti mappáig a szülők) symlink vagy Windows junction, illetve amely kilépne a kimeneti mappából.

## `--reset` és `--reset-derived`

`--reset` a generálás előtt törli a kimeneti mappa tartalmát, **de csak a generátor saját, bizonyítottan általa létrehozott elemeit**, és bármilyen ismeretlen elem esetén megtagadja a műveletet, mielőtt bármit törölne ("nothing deleted"). Előbb az egész fát ellenőrzi, és minden bemenetet is (config, szögenkénti kamera-/objektívillesztés, érvényes normalizálási jelentés és kanonikus `.glb` minden modellre, a `--save-blend` célja), még a törlés előtt: ha bármelyik hibás, nem törlődik semmi. A `--reset` ugyanazt az áthaladás-ellenőrzést használja, mint az érvénytelenítés.

Törölhető elemek:

- a manifestben szereplő modellek mappái, ha minden pass-mappájuk `speed_<n>_angle_<n>` nevű, a `ground_truth.json` (ha van) megfelel a manifesttel a szigorú sémának, és csak a `ground_truth.json` és a számozott `frame_NNNN.png` fájlokat tartalmazza (a `ground_truth.json` nélküli, csak számozott PNG-ket tartalmazó félkész mappa is törölhető);
- `metadata.csv`, `generation_manifest.json`, `generation.log`, `preview.blend`, `preview_scene.blend`, és a manifest `preview_blend` mezőjében szereplő `.blend` fájl, valamint a `verification_report.json` (ez utóbbit a generátor nem készíti, de ismert fájlként törölhető);
- a `_flow_cache`, `_splits`, `_runs` mappák **csak** `--reset-derived` esetén. Nélküle, ha léteznek, a `--reset` megtagadja a műveletet.

**A törlés sorrendje.** Először a mappák (a modellmappák az áthaladásaikkal és a származtatott mappák), azután a fájlok, a `metadata.csv`, és **utolsóként** a `generation_manifest.json`. A manifest addig megmarad, amíg minden más el nem tűnt, így egy megszakadt törlés után a maradék fa még bizonyíthatóan a generátoré: **futtasd újra ugyanazt a `--reset` parancsot**, és befejezi a törlést.

A `--reset` megtagadja a műveletet, ha: a kimeneti mappa a projekt gyökere, a lemez gyökere, a projekten kívül van, védett projektmappa (például `src`, `configs`, `assets`, `tests`, `docs`, `splits`, `training_runs`, `presentation`, `.git`) vagy annak belseje, tartalmazza valamelyik bemeneti fájlt (config, modell, normalizálási jelentés), symlink/junction szerepel az útvonalában vagy a fában, vagy a nem üres mappában nincs érvényes manifest. A `--reset` a v5 és a v6 manifestet is érvényesnek fogadja el (így a régebbi kimenet is törölhető), a folytatás viszont csak v6-ot. Nem létező vagy üres mappán nem csinál semmit.

**Megszakított futás után**: a félkész pass-mappa, amely csak a `ground_truth.json`-t (érvényes, a manifesthez illő séma) és/vagy számozott `frame_NNNN.png` fájlokat tartalmazza, a generátor számára **elfogadott**: `--reset` nélkül a futás újrarendereli (a régi `ground_truth.json`-t renderelés előtt törli), `--reset`-tel törlődik, kézi beavatkozás nem kell. Normál megszakításnál (Ctrl+C, hiba) az atomikus írás ideiglenes fájlját a program maga törli. Csak kemény leállításnál (a folyamat kilövése, áramszünet) maradhat vissza egy `.ground_truth.json.<azonosító>.tmp` (vagy a kimeneti mappa gyökerében `.metadata.csv.<azonosító>.tmp`) fájl. Az ilyen ismeretlen fájl a pass-mappában a **generálást is** megtagadja (az elő-ellenőrzés `Refusing generation; nothing deleted` üzenettel), a `--reset`-et pedig a gyökérben is; ilyenkor az adott fájlt kézzel kell törölni, és utána újra lehet futtatni a parancsot. Ugyanez igaz a számozott tartományon kívüli, odakerült képfájlokra (pl. `frame_0005.png` 5 képnél): a generátor már nem törli őket magától.

## Jelenet megtekintése Blenderben (`--save-blend`)

Az előnézethez **külön kimeneti mappát** érdemes használni (lásd fent):

```powershell
E:\Blender\blender.exe --background --factory-startup --python-exit-code 1 --python src/generation/generate_dataset.py -- --output-dir generated_dataset_test --models audi_a7 --speeds 130 --angles 30 --save-blend generated_dataset_test/preview_scene.blend
```

A kapcsoló a futás **első feldolgozott áthaladásának** előkészített jelenetét menti egyszer (a kamera, az objektív és az autó animációja az adott áthaladásra beállítva, az autó betöltve). Ez akkor is megtörténik, ha az áthaladást folytatáskor kihagyná a generátor. A `.blend` fájl Blenderben megnyitható, a képkockák (1..5) között léptetve az autó útja és a kamera nézete ellenőrizhető. A mappa automatikusan létrejön.

Szabályok (a futás elején ellenőrzi, még a törlés előtt):

- a fájlnév `.blend` végződésű kell legyen;
- nem eshet egybe bemeneti fájllal (config, modell, normalizálási jelentés) vagy az adathalmaz vezérlőfájljaival (`generation_manifest.json`, `metadata.csv`, `ground_truth.json`);
- ha a kimeneti mappán belül van, **közvetlenül abban** kell lennie (almappában nem); ha kívül van, az útvonalában nem lehet symlink/junction; és nem lehet mappa;
- mentéskor a Blender biztonsági mentései kikapcsoltak, így nem készül `.blend1` fájl.

## Korlátok

- **Maradék statisztikai pozíció-szivárgás az első és utolsó képen.** A **középső** kép pozíciója sebességtől függetlenül ugyanabból az intervallumból jön, tehát a középső kép egyedül nem árul el semmit a sebességről. Az első kép a középsőtől `travel/2`-vel hátrébb, az utolsó ugyanennyivel előrébb van, így az első/utolsó kép pozíciójának eloszlása a sebességgel tolódik (30 és 130 km/h között kb. 1,85 m-rel). Ez gyenge, de nem nulla jel.
- **Mérése**: a `single_frame` kontrollokkal. A `--frame-index middle` a **tiszta szivárgásteszt**: mivel a pozíciója sebességfüggetlen, ha a teszthalmazon a MAE-je jelentősen jobb az `evaluation_*.json` `mean_baseline_mae_kmh` értékénél (a tanítóhalmaz átlagsebességét jósoló alapvonal), akkor valami más (megjelenés, nem szándékolt kapcsolat) hordoz sebesség-információt. A `first` és `last` kontroll a pozíció-eltolódásból eredő jelet mutatja, így náluk egy kismértékű javulás elvárható. Lásd [tanitas.md](tanitas.md).
- A jelenet szándékosan egyszerű: egy sáv, fix fény, szín és háttér, egy kamera-magasság; nincs zaj, elmosódás vagy domain randomization.
