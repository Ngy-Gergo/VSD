# VSD – Vehicle Speed Detection: projektterv

Kis tesztprojekt: egy áthaladó autó sebességének becslése néhány egymást követő képből, neurális hálóval. Az adathalmaz Blenderben, szintetikusan készül. A struktúra a `D:\JRM-O` projekt mintáját követi, a forrás autómodellek is onnan származnak.

A dokumentum a terv; a megvalósítás részletei a `docs/` többi fájljában vannak (`normalizalas.md`, `generalas.md`, `adathalmaz_split.md`, `tanitas.md`, `abrak.md`).

## Jelenet (Blender)

- Egyenes út szaggatott sávfelfestéssel.
- Kamera 5 m magasan, az út fölött. Dőlésszög: 30°–90° (90° = bird's-eye view).
- Az autó állandó sebességgel halad át a kamera alatt (nincs gyorsulás/lassulás).
- Fix fény, napállás, háttér és autószín, nincs zaj vagy elmosódás. Az egyetlen változó az **áthaladási fázis**: az áthaladás **középső képének** pozíciója áthaladásonként más, egy szögenként közös, sebességfüggetlen intervallumban (`seed`-ből számolva, így reprodukálható). Ez azt szolgálja, hogy az autó helyzete a képen ne árulja el a sebességet; az első és utolsó kép pozíciója a sebességgel arányosan eltolódik, így ott gyenge jel maradhat.
- A kamera látómezője (az objektív) szögenként automatikusan illesztett, hogy az autó mind az 5 képen teljesen látszódjon a burkoló bármely pontján. Az objektív csak a szögtől függ, a sebességtől nem.
- A képek 256 × 256 pixeles RGB PNG-k, 30 fps-nek megfelelő időközzel.

## Paraméterrács

| Paraméter | Értékek |
|---|---|
| Autómodell | 10 db `.glb`: forrás az `assets/models/`, normalizált változat az `assets/models_normalized/` mappában |
| Sebesség | 30–130 km/h, 10 km/h lépés (11 érték) |
| Kameraszög | 30°–90°, 10° lépés (7 érték) |
| Képek áthaladásonként | 5 egymást követő kép, fix fps |

10 × 11 × 7 = **770 áthaladás**, 770 × 5 = **3850 kép**. Egy áthaladás = egy tanítóminta.

## Modell-normalizálás

A generálás előtt minden forrásmodellből kanonikus, önálló `.glb` készül (`normalize_models.py`): a modell tisztítva, a hossza 4,5 m, a hossztengelye az Y, a közepe az origóban, a kerekek alja Z = 0-n (a kerekek csúcspontjai alapján, nem a teljes bounding box alapján, hogy az autó ne lebegjen), beágyazott textúrákkal. A generátor csak ilyen modellt fogad el. Az autó elejének +Y irányát vizuális ellenőrzés és szükség esetén kézi forgatás (config) biztosítja.

## Adathalmaz felépítése

```
generated_dataset/
├── <autó_neve>/
│   └── speed_<kmh>_angle_<fok>/
│       ├── frame_0000.png ... frame_0004.png
│       └── ground_truth.json
├── generation_manifest.json
└── metadata.csv
```

`ground_truth.json`: autó, sebesség (km/h), kameraszög, kameramagasság, objektív, fps, képek száma, az áthaladási fázis, képkockánként az autó pozíciója (m).
`metadata.csv`: áthaladásonként egy sor, a JSON-okból generálva.
`generation_manifest.json`: a generálás kalibrációja és a modellek származása; ez teszi lehetővé a biztonságos folytatást és az újragenerálást.

## Split

Autómodell szerint (`configs/split_config.json`): 6 tanító / 2 validációs / 2 teszt autó, így a validáció és a teszt a háló számára ismeretlen autókat tartalmaz. Egy áthaladás képei sosem kerülnek két halmazba.

## Modellek

1. **ResNet-18 + GRU** – képenkénti CNN-jellemzők, időbeli összevetés GRU-val.
2. **R(2+1)D-18** – videós 3D konvolúciós háló (torchvision, Kinetics-előtanítás).
3. **Optical flow + kis CNN** – előre kiszámolt optikai áramlásból tanul.

Mindhárom kiegészítő bemenetként megkapja a kameraszöget. Kimenet: sebesség (km/h), regresszió.

**Kontroll:** a `single_frame` modell (ResNet-18, egyetlen kép: első, középső vagy utolsó) nem lát mozgást. Ha a teszten az átlag-alapvonalnál (a tanítóhalmaz átlagsebességét jósoló modell) érdemben jobb, akkor a sebességre vonatkozó információt nem mozgásból nyeri. A középső képes kontroll a tiszta szivárgásteszt (a középső pozíció sebességfüggetlen); az első/utolsó képes kontroll a végpontok eltolódásából eredő jelet méri.

## Kiértékelés

MAE és RMSE km/h-ban (a tanítóátlag-alapvonallal együtt); becsült vs. valós sebesség, hiba a szög és a sebesség függvényében, MAE autónként. A modellek csak azonos mintahalmazon mért futások alapján hasonlíthatók össze. Grafikonok: `src/project_tools/generate_plots.py` (a JRM-O `generate_plots.py` mintájára).

## Munkafolyamat

Kódrészenként sorban: megvalósítás → kódátnézés → javítás (amíg rendben nincs) → tesztek → magyar dokumentáció. A PPT a legvégén készül.

## Fázisok

1. Modell-normalizálás, Blender-jelenet és generátor (JRM-O alapján)
2. Próbakör: mind a 10 autó, kevés sebességgel és szöggel
3. Teljes adathalmaz (770 áthaladás), ellenőrzés és split
4. Dataset, a három modell és a `single_frame` kontrollok, tanítás
5. Kiértékelés, összehasonlítás, grafikonok
6. Dokumentáció, PPT
