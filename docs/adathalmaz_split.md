# Adathalmaz-split és ellenőrzés

Kód: `src/training/split_dataset.py` (split), `src/dataset_tools/inspect_dataset.py` (ellenőrzés), közös függvények: `src/dataset_tools/dataset_common.py`. Beállítás: `configs/split_config.json`. Mindhárom szkript sima Pythonnal fut (nem Blenderrel), a relatív útvonalak a projekt gyökeréhez (`D:\VSD`) viszonyítva értendők.

## Split autómodell szerint

A split **autómodell szerint** történik: egy autó összes áthaladása (sebesség × szög) ugyanabba a halmazba kerül. Így a validációs és a teszt halmazon olyan autókat látunk, amiket a háló tanítás közben sosem látott, és az eredmény az új autókra való általánosítást méri, nem a már ismert autó felismerését. Egy áthaladás képei sosem kerülnek két halmazba (a szkript ezt ellenőrzi is).

Hozzárendelés a `configs/split_config.json` szerint (6 / 2 / 2):

| Halmaz | Autók |
|---|---|
| `train` | `audi_a7`, `bmw_e30`, `ferrari_f40`, `mercedes_benz_eqs`, `tesla_cybertruck`, `volkswagen_kombi_1973` |
| `val` | `volkswagen_beetle`, `porsche_911_carrera_4` |
| `test` | `volvo_s90`, `toyota_land_cruiser_200` |

A konkrét autók kiosztására a kódban és a tervben nincs külön indoklás rögzítve; a hozzárendelés kézi és determinisztikus (nincs véletlen), a config módosításával bármikor megváltoztatható. A teljes rácson ez 6 × 77 = 462 tanító, 154 validációs és 154 teszt áthaladást ad (77 = 11 sebesség × 7 szög).

## Használat

```powershell
py -3.12 -m src.training.split_dataset
py -3.12 -m src.training.split_dataset --dataset-dir generated_dataset_test --output-dir generated_dataset_test/_splits
```

| Kapcsoló | Alap | Jelentés |
|---|---|---|
| `--dataset-dir` | `generated_dataset` | az adathalmaz mappája (benne `metadata.csv`) |
| `--split-config` | `configs/split_config.json` | a hozzárendelés JSON-ja |
| `--output-dir` | `splits` | ide kerülnek a kimeneti fájlok |
| `--require-manifest` | ki | hiba, ha nincs `generation_manifest.json` az adathalmazban (nélküle csak figyelmeztetés, és a származást nem ellenőrzi) |

Kilépési kód: 0 siker; 1 hiba (`Error: ...` a stderr-en). Érvénytelen bemenet esetén a kimenet írása el sem kezdődik. A kiírás **szakaszos közzététel**: a program előbb egy ideiglenes `.split-*` mappába írja és kimenti a meglévő fájlokat, és csak ezután cseréli a `train.csv`, `val.csv`, `test.csv`, `split_summary.json` fájlokat; ha közben hiba lép fel, a már kicserélt fájlokat visszaállítja (vagy ha új fájl volt, törli). Ha a visszaállítás sem sikerül, a hibaüzenet megadja, hol maradtak a biztonsági másolatok.

### Ellenőrzések

- A `metadata.csv` beolvasása szigorú (`dataset_common.read_metadata`): kötelező oszlopok (`relative_pass_path`, `model_name`, `speed_kmh`, `camera_angle_deg`, `camera_height_m`, `fps`, `frames_per_pass`, `fully_visible`); az útvonal `<modell>/<mappa>` alakú, relatív, nem hagyhatja el az adathalmaz mappáját; nincs duplikált útvonal; az útvonal első tagja egyezik a `model_name`-mel; a számok véges, pozitív értékek, a `frames_per_pass` egész; a `fully_visible` `true` vagy `false`.
- A config pontosan a `train`, `val`, `test` kulcsokat tartalmazza, mindegyik szövegek listája (az elemek nem üres nevek); egy modell csak egyszer szerepelhet.
- A config modelljei pontosan egyeznek a `metadata.csv` modelljeivel: ismeretlen (a metaadatban nem szereplő) vagy hozzá nem rendelt modell hiba. Ezért a próbakörhöz is mind a 10 autó kell.
- Ha van `generation_manifest.json`, az érvényességét (`read_manifest`) és minden áthaladás származását is ellenőrzi (lásd az ellenőrzőnél); a hiányzó manifest csak figyelmeztetés, `--require-manifest`-tel hiba.
- Minden áthaladásra lefut az `inspect_pass` ellenőrzés (lásd lent, a PNG-k érvényességét is beleértve); bármilyen hiba leállítja a splitet.
- A `fully_visible=false` áthaladásokat a szkript kihagyja a splitből, és figyelmeztetést ír a stderr-re; a darabszám a `split_summary.json`-ba kerül.

### Kimenet

- `train.csv`, `val.csv`, `test.csv`: áthaladásonként egy sor, `(model_name, relative_pass_path)` szerint rendezve. Oszlopok: `relative_pass_path`, `model_name`, `speed_kmh`, `camera_angle_deg`, `camera_height_m`, `fps`, `frames_per_pass`. A `relative_pass_path` az adathalmaz mappájához viszonyított.
- `split_summary.json`:

| Mező | Jelentés |
|---|---|
| `skipped_fully_visible_false` | a kihagyott (nem teljesen látható) áthaladások száma |
| `splits.<halmaz>.passes` | áthaladások száma |
| `splits.<halmaz>.frames` | képek száma (a `frames_per_pass` összege) |
| `splits.<halmaz>.per_model` | áthaladás/autó (a 0 áthaladású, de hozzárendelt autók is szerepelnek) |
| `splits.<halmaz>.per_speed` | áthaladás/sebesség (km/h szerint rendezve) |
| `splits.<halmaz>.per_angle` | áthaladás/kameraszög (fok szerint rendezve) |

Példa a 60 áthaladásos próbakörre (a fenti második paranccsal): train 36 áthaladás / 180 kép, val 12 / 60, test 12 / 60.

## Adathalmaz-ellenőrző (`inspect_dataset.py`)

```powershell
py -3.12 -m src.dataset_tools.inspect_dataset --dataset-dir generated_dataset
py -3.12 -m src.dataset_tools.inspect_dataset --dataset-dir generated_dataset --expected-grid configs/generation_config.json --require-manifest --json-out training_runs/inspection.json
py -3.12 -m src.dataset_tools.inspect_dataset --dataset-dir generated_dataset_test
```

A próbakörnél (`generated_dataset_test`, csak 2 sebesség és 3 szög) az `--expected-grid` **elhagyandó**: a `configs/generation_config.json` a teljes rácsot (10 × 11 × 7 = 770 áthaladás) várná, így a próbakörre 710 hiányzó áthaladást jelentene. Próbakörhöz csak akkor használható, ha egy saját JSON-t adsz meg a próbakör `speeds_kmh` és `angles_deg` listáival.

| Kapcsoló | Jelentés |
|---|---|
| `--dataset-dir` | kötelező; az ellenőrizendő adathalmaz |
| `--expected-grid` | opcionális; egy JSON, amelynek `speeds_kmh` és `angles_deg` listái (nem üres, pozitív, egyedi számok) adják az elvárt rácsot, pl. a `configs/generation_config.json` |
| `--models-dir` | opcionális, alap `assets/models`; az elvárt rács modelljeinek forrása (csak `--expected-grid` mellett számít) |
| `--require-manifest` | opcionális; hiba, ha nincs `generation_manifest.json` (nélküle csak figyelmeztetés a jelentés `warnings` mezőjében) |
| `--json-out` | opcionális; ide menti a jelentést JSON-ban (a szülőmappát létrehozza). **Az adathalmaz mappáján kívül** kell lennie, különben `Error: --json-out must be outside the dataset directory.` |

Az elvárt rács: a `--models-dir` mappa támogatott modellfájljainak nevei (`.glb`, `.gltf`, `.fbx`, `.obj`; azonos stem kétszer hiba) × a config sebességei × szögei. (Az elvárt rács tehát a modellmappából jön, nem az ellenőrzött adathalmaz modelljeiből.)

### Mit ellenőriz

- A `generation_manifest.json` (ha van) érvényes-e: objektum, pozitív egész `generator_version`, nem üres `invariant_config` és `models`; modellenként `normalization` objektum érvényes `normalizer_version`-nel és `normalization_config`-gal, 64 hexa karakteres hash-ek, és a `normalization.output_sha256` egyezik a modell `sha256`-jával. Hiba: `Could not read generation_manifest.json: ...`; a hiányzó manifest figyelmeztetés (`warnings`), `--require-manifest`-tel hiba.
- A `metadata.csv` olvasható és érvényes-e (a split szkriptével azonos szabályok); különben `Could not read metadata.csv: ...`. A **nulla sort** tartalmazó `metadata.csv` is kritikus hiba (`metadata.csv has zero metadata rows`).
- **Árva mappák**: van `speed_*` nevű, `ground_truth.json`-t vagy `frame_*.png`-t tartalmazó áthaladás-mappa, amelyhez nincs metaadat-sor.
- Minden metaadat-soron (`inspect_pass`):
  - a PNG-k száma egyezik a `frames_per_pass` értékkel, és pontosan a `frame_0000.png`, `frame_0001.png`, ... fájlok vannak meg (hiányzó vagy váratlan PNG hiba);
  - a `ground_truth.json` olvasható, és a `model_name`, `speed_kmh`, `camera_angle_deg`, `camera_height_m`, `fps`, `frames_per_pass` értékei egyeznek a `metadata.csv`-vel;
  - ha van manifest: a `ground_truth.json` `generator_version` értéke, `model_sha256`-ja, `normalization` rekordja (a manifest mezőinek részhalmazaként) és `generation_config`-ja (a `speeds_kmh` és `angles_deg` nélkül) egyezik a manifesttel;
  - a `fully_visible` logikai érték, és egyezik a `metadata.csv`-vel;
  - a `frames` lista hossza egyezik a `frames_per_pass` értékkel, a fájlnevek sorrendben `frame_NNNN.png`;
  - `speed_mps` = `speed_kmh` / 3,6 (1e-6 tűréssel);
  - **sáv-ellenőrzés**: minden kép `car_position_m` X értéke egyezik a `generation_config.lane_offset_m` értékkel (1e-3 m tűréssel);
  - **+Y irány**: két egymást követő képen az Y pozíció szigorúan nő (`dy > 0`), az autó tehát a +Y irányba halad;
  - a mozgás szigorúbb ellenőrzése: két egymást követő képen `dy` = `speed_mps / fps` (1e-3 m tűréssel), `dy > 0`, és `|dx|`, `|dz|` < 1e-3 m;
  - **PNG-ellenőrzés**: minden `.png` érvényes PNG: aláírás, adattömbök és CRC-k, `IHDR` (a méret `image_size` × `image_size`), RGB vagy RGBA szín 8 vagy 16 bittel, `IDAT`, `IEND`, nincs adat az `IEND` után. Az `IDAT` adatot a program zlib-bel adatfolyamként kibontja: a kibontott méret pontosan `magasság × (1 + szélesség × bájt/képpont)`, minden sor szűrőbájtja 0–4, a zlib-folyam teljes és nem követi felesleges adat. A váltottsoros (interlaced) PNG-t elutasítja.
- `fully_visible=false` áthaladás kritikus hibának számít.
- Duplikált (modell, sebesség, szög) kombináció.
- `--expected-grid` esetén: hiányzó elvárt áthaladás (`missing_passes`), és az elvárt rácson kívüli áthaladás (`unexpected_passes`).

### Jelentés és kilépési kód

A szöveges jelentés kiírja a modellenkénti darabszámot, a sebesség × szög lefedettségi táblát, a hiányzó/hibás áthaladások számát és a kritikus hibák listáját, a végén `Result: VALID` vagy `Result: INVALID`. A `--json-out` fájl mezői: `dataset_dir`, `total_models`, `total_passes`, `total_metadata_rows`, `total_frames`, `per_model`, `coverage`, `expected_passes` (ellenőrzés nélkül `null`), `missing_passes`, `incomplete_passes`, `incomplete_expected_passes`, `unexpected_passes`, `orphan_passes`, `fully_visible_false`, `warnings`, `critical_issues`, `valid`.

| Kilépési kód | Jelentés |
|---|---|
| 0 | az adathalmaz érvényes (nincs kritikus hiba) |
| 1 | van kritikus hiba (`INVALID`), vagy a futás hibával állt le (`Error: ...` a stderr-en) |
