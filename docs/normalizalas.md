# Modell-normalizálás

Kód: `src/generation/normalize_models.py` (belépési pont), `src/generation/normalization_utils.py` (tisztítás, kerék-keresés, földre helyezés), `src/generation/model_utils.py` (kanonikus ellenőrzés). Beállítás: `configs/normalization_config.json`. A modell-előkészítés két lépésből áll:

1. **normalizálás** (offline, egyszer): `assets/models` -> `assets/models_normalized`;
2. **generálás**: a generátor csak a normalizált, kanonikus modelleket tölti be ([generalas.md](generalas.md)).

## Miért kell

A korábbi megoldás az autó **teljes bounding box-ának legalacsonyabb pontját** tette Z = 0-ra. Ha a legalacsonyabb pont nem a keréké (hanem pl. egy alsó panel, egy kiálló alkatrész, a modellbe sütött talaj- vagy árnyéksík), az autó a levegőben lebegett, a kerekek nem érték el az utat. A normalizáló ezért a **kerekek csúcspontjait** helyezi Z = 0-ra, a talaj- és árnyéksíkokat, valamint az apró, leszakadt darabokat pedig nem veszi figyelembe a méretezésnél és a földre helyezésnél. Az eredmény egy önálló, kanonikus `.glb`, amelyet a generátor már nem alakít át, csak ellenőriz.

## Mit csinál a `normalize_models.py`

Modellenként:

1. **Tisztítás.** Törli a nem MESH/EMPTY/ARMATURE objektumokat (kamera, fény stb.), az üres vagy lap nélküli meshet, a gyerek nélküli EMPTY-ket. A méretek mindenhol **tényleges csúcspontokból** (kiértékelt mesh) számolódnak, nem bounding box-ból.
   - *sík* (planar) mesh: a magassága kisebb, mint `planar_height_m`, a vízszintes területe nagyobb, mint `planar_area_m2` (méterben, a becsült végső méretezés után);
   - *apró* (tiny) mesh: a legnagyobb kiterjedése kisebb, mint `tiny_extent_m`;
   - törlődik a sík mesh, ha a talajnál van (a teteje legfeljebb `ground_margin_m`-rel a talaj fölött) vagy a neve/anyaga `ground`, `shadow`, `floor`, `terrain`, `backdrop`; és törlődik az apró mesh, ha legalább `detached_margin_m`-rel kívül esik a megtartott részek befoglalóján;
   - a nem törölt sík/apró részek (pl. jelvény, lapos karosszériaelem) a jelenetben maradnak, de nem határozzák meg a méretet és a földet (`ignored_meshes`).
2. **Kerekek keresése.** Név alapján (`wheel`, `tire`/`tyre`, `rim`, `reifen`, `rad` stb., CamelCase szavakra bontva; a `trim`, `radiator`, kormánykerék, `arch`, `body` nem számít), illetve kifejezetten gumiabroncs-nevű anyag alapján. Ha nincs kerék-mesh, a megtartott részek legalacsonyabb pontja a tartalék (`method`: `"non-ignored vertices"`, különben `"wheels"`).
3. **Tájolás.** Először a `yaw_overrides_deg` szerinti forgatás, utána automatikus igazítás: ha a modell X irányban hosszabb, mint Y irányban, +90° következik, hogy a hossztengely az Y legyen. A program **nem** tudja eldönteni, hogy az eleje vagy a hátulja néz +Y felé: ezt a képekről kell ellenőrizni, és szükség esetén `yaw_overrides_deg`-gel (pl. 180) javítani.
4. **Méretezés** egyenletesen: az Y hossz 4,5 m (`car_length_m`).
5. **Origó.** Az XY befoglaló közepe az origóba kerül, a kerekek legalacsonyabb csúcsa Z = 0-ra (plusz a `z_offset_m` korrekció méterben, a méretezés után). Az autó eleje +Y felé néz.
6. **Beégetés** (bake): a módosítók (modifier) kiértékelődnek, a hierarchia megszűnik, a transzformációk alkalmazódnak, az összes mesh egyetlen objektummá (neve a modell neve) egyesül a világ origójában. Az anyagok és textúrák megmaradnak. Ha a beégetés megváltoztatná a hosszt, a közepet vagy a földet, a program hibával leáll.
7. **Kerék-érintkezés mérése.** A beégetés előtt a program negyedenként (hátsó/első tengely × negatív/pozitív X oldal) megméri a kerék-geometria legalacsonyabb Z értékét, vagyis az egyes kerekek "résmagasságát" a talajhoz képest (`wheel_contact_gaps_m`; a +Y az eleje).
8. **Export** (előkészítő mappán át): beágyazott `.glb` (animáció, kamera, fény nélkül) egy ideiglenes, egyedi nevű fájlba a `<output-dir>/_tmp/` mappában. Az ellenőrzés előtt a végleges fájl nem változik.
9. **Ellenőrzés újraimportálással**: tiszta jelenetbe visszatölti, lefuttatja a kanonikus ellenőrzést, és megvizsgálja, hogy a `.glb` minden geometriát és textúrát beágyaz-e (nincs külső URI). Csak siker esetén cseréli az ideiglenes fájlt a végleges kimenetre (`os.replace`), és az ideiglenes fájl mindenképp törlődik (kivétel és megszakítás esetén is).
10. **Jelentés és képek**: `normalization_report.json` (atomikus írással), és modellenként két ellenőrző kép a `_checks` mappában. A kimeneti útvonalak nem mehetnek symlinken/junctionön át.

### A kanonikus alak

A normalizált modell: egyetlen gyökér az origóban, forgatás és skála nélkül; az Y hossz 4,5 m (±1%); a legkisebb Z = 0 (±2 mm); az XY közép (0, 0) (±1 cm); csak MESH/EMPTY objektum. A generátor ezt tölti be minden futásnál ([generalas.md](generalas.md), "Az autó: kanonikus modell").

### Kimenetek (`assets/models_normalized/`)

| Fájl | Tartalom |
|---|---|
| `<modell>.glb` | a normalizált, önálló modell |
| `normalization_report.json` | `normalizer_version` és modellenként egy bejegyzés: `source_file`, `source_sha256`, `output_file`, `output_sha256`, `normalizer_version`, `normalization_config` (az akkor érvényes teljes config), `overrides_used` (`yaw_deg`, `z_offset_m`), `method`, `wheel_meshes`, `removed_objects` (név és ok), `ignored_meshes`, `auto_yaw_deg`, `yaw_override_deg`, `scale`, `source_ground_z`, `z_offset_m`, `wheel_min_z_m`, `lowest_wheel_z_m`, `wheel_contact_gaps_m`, `visual_inspection` (lásd lent), `dimensions_m`, `min_z_m`, `center_xy_m`, `material_count`, `embedded_image_count`, `reimport_check` |
| `_checks/<modell>_side.png` | oldalnézet (ortografikus, alacsonyról): a kerekeknek a padlón kell állniuk |
| `_checks/<modell>_top.png` | felülnézet, a padlón `+Y FRONT` felirattal: az autó elejének a felirat felé kell néznie |
| `_checks/canonical_checks.json` | modellenként az újraimportált ellenőrzés mérőszámai (`dimensions_m`, `min_z_m`, `center_xy_m`, `material_count`, `embedded_image_count`), `sha256`, `wheel_meshes`, és a `visual_inspection` mezői |

### Kerék-érintkezés és az elfogadott korlát

A jelentés `visual_inspection` blokkja tartalmazza a `wheel_contact_gaps_m` értékeket (méterben, előjelesen: pozitív = a kerék a föld fölött van), a `wheel_contact_tolerance_m` = 0,015 (15 mm) tűrést, a `wheels_on_ground` jelzőt (igaz, ha mind a négy negyedben van mérés, és mindegyik rés abszolút értéke legfeljebb 15 mm), valamint a `wheels_on_ground_definition`, `wheel_contact_measurement` és `source_geometry_limitation` leírásokat. A forrásmodellek kerekei között néhány milliméteres (3–11 mm) magasságkülönbség előfordul; ez **elfogadott forrásgeometriai korlát**, a program kerekenként nem korrigál (csak a legalacsonyabb kerék kerül Z = 0-ra, a többi néhány mm-rel fölötte lehet). A `wheels_on_ground` csak jelentésben szereplő jelző, a generátor nem ellenőrzi.

A `normalizer_version` jelenleg 1 (`NORMALIZER_VERSION`). A `normalization_report.json`, a `canonical_checks.json`, a `.glb` fájlok és az ellenőrző PNG-k újragenerálhatók, ezért a `.gitignore` kizárja őket a verziókezelésből.

## Beállítás (`configs/normalization_config.json`)

| Kulcs | Alap | Jelentés |
|---|---|---|
| `car_length_m` | 4.5 | a kanonikus hossz; **csak 4,5 lehet**, más érték hiba |
| `yaw_overrides_deg` | `{}` | modellenkénti extra forgatás fokban (kulcs: a modell neve kiterjesztés nélkül), az automatikus igazítás **előtt** alkalmazva; pl. `{"volvo_s90": 180}` |
| `z_offset_m` | `{}` | modellenkénti kézi függőleges korrekció méterben, a méretezés után (pozitív = feljebb); a földre helyezés finomhangolására |
| `cleanup.planar_height_m` | 0.02 | a "sík" mesh maximális magassága (m) |
| `cleanup.planar_area_m2` | 0.5 | a "sík" mesh minimális vízszintes területe (m²) |
| `cleanup.tiny_extent_m` | 0.05 | az "apró" mesh maximális kiterjedése (m) |
| `cleanup.ground_margin_m` | 0.05 | a talajsík-felismerés tűrése (m) |
| `cleanup.detached_margin_m` | 0.05 | a leszakadt apró darab felismerésének távolsága a befoglalótól (m) |

A `cleanup` küszöbök pozitív, véges számok kell legyenek; a hiányzó kulcsokat a beégetett alapértékek pótolják. A jelentés modellenként eltárolja a normalizáláskor érvényes **teljes** configot. Ha a mostani config bármely kulcsa eltér ettől, a `--overwrite` és `--verify-only` nélküli futás az adott (már létező) modellre `Stale/unverified normalized asset ... use --overwrite` hibával áll le; ilyenkor a modellt (vagy az összeset) `--overwrite`-tal újra kell normalizálni. A generátor ezzel szemben a manifestben csak az adott modellre ténylegesen alkalmazott értékeket vizsgálja (lásd [generalas.md](generalas.md)).

## Parancssor

Blenderrel futtatandó, a saját kapcsolók a `--` után jönnek:

```powershell
E:\Blender\blender.exe --background --factory-startup --python-exit-code 1 --python src/generation/normalize_models.py -- --input-dir assets/models --output-dir assets/models_normalized --overwrite
```

| Kapcsoló | Alap | Jelentés |
|---|---|---|
| `--input-dir` | `assets/models` | a forrásmodellek (csak olvassa, soha nem írja) |
| `--output-dir` | `assets/models_normalized` | a kimenet; nem lehet azonos a bemenettel |
| `--config` | `configs/normalization_config.json` | a normalizálási config |
| `--models` | mind | vesszővel elválasztott modellnevek (kiterjesztés nélkül) |
| `--overwrite` | ki | a már létező kimenetet is újragenerálja |
| `--verify-only` | ki | nem normalizál: a **meglévő** kimeneteket újraimportálja, ellenőrzi, és frissíti a `_checks` képeket és a `canonical_checks.json`-t |

`--overwrite` nélkül egy már létező kimenetet a program nem normalizálja újra, hanem ellenőrzi: a kimenet hash-ének, a forrás hash-ének, a normalizáló verziójának és a confignak egyeznie kell a jelentéssel, különben `Stale/unverified normalized asset` hibával leáll (ilyenkor `--overwrite` kell). A nem létező kimenetet normalizálja. `--verify-only` esetén a modelleket a kimeneti mappából veszi (itt csak az `<stem>.glb` nevű fájlok számítanak); a jelentéssel szembeni hash- és verzió-ellenőrzés itt is érvényes. Ha egy régebbi jelentésbejegyzésben még nincs `wheel_contact_gaps_m`, a program a mérést a forrásmodellből (`--input-dir`, a forrás-hashnek egyeznie kell) pótolja, a normalizált fájl módosítása nélkül; ilyenkor a forrásmappa is kell.

A modellnévnek (a fájlnév kiterjesztés nélkül) a `^[A-Za-z0-9][A-Za-z0-9_\-]*$` mintára kell illeszkednie, és egyedinek kell lennie. A forrásmappában minden támogatott formátum (`.glb`, `.gltf`, `.fbx`, `.obj`) számít; a kimenet mindig `<stem>.glb`.

## Új autómodell hozzáadása

1. Másold a modellt (`.glb`, `.gltf`, `.fbx` vagy `.obj`) az `assets/models/` mappába, a névszabálynak megfelelő fájlnévvel (pl. `uj_auto.glb`).
2. Normalizáld csak azt:

   ```powershell
   E:\Blender\blender.exe --background --factory-startup --python-exit-code 1 --python src/generation/normalize_models.py -- --models uj_auto
   ```

3. Nézd meg a `assets/models_normalized/_checks/uj_auto_side.png` és `uj_auto_top.png` képeket: a kerekek a padlón álljanak, az autó eleje a `+Y FRONT` felirat felé nézzen. Ha fordítva áll, add meg a `configs/normalization_config.json`-ban a `yaw_overrides_deg` alatt (`{"uj_auto": 180}`), majd futtasd újra `--overwrite --models uj_auto` kapcsolókkal. Ha az autó kissé lebeg vagy belesüllyed az útba, a `z_offset_m` finomít.
4. Add hozzá az autót a `configs/split_config.json` egyik halmazához: a split szkript hibával leáll, ha egy modell nincs hozzárendelve ([adathalmaz_split.md](adathalmaz_split.md)).
5. Generálj ([generalas.md](generalas.md)). A generátor a megváltozott vagy új modellt automatikusan felismeri, egy már meglévő modell újranormalizálása pedig csak az adott modell áthaladásait érvényteleníti.
6. Ellenőrzés bármikor: `--verify-only`.
