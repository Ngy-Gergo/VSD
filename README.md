# VSD – Vehicle Speed Detection

Kis tesztprojekt: egy áthaladó autó sebességének becslése néhány egymást követő képből, neurális hálóval. Az adathalmaz Blenderben készül: egyenes út, fix kamera 5 m magasan, az autó állandó sebességgel halad át. Egy áthaladás (5 egymást követő kép) egy tanítóminta.

Részletes leírás és eredmények: [projektdokumentáció](docs/VSD_dokumentacio.docx); bemutató: [presentation/VSD_bemutato.pptx](presentation/VSD_bemutato.pptx).

## Követelmények

- Blender 5.1.1 (`E:\Blender\blender.exe`), a generátor ennek beépített Pythonján fut
- Python 3.12.10 (`C:\Users\gergo\AppData\Local\Programs\Python\Python312\python.exe`); a parancspéldákban `py -3.12`
- Csomagok: `torch` és `torchvision` CUDA 12.8-as (`cu128`) változata, továbbá `opencv-python`, `pillow`, `numpy`, `matplotlib`, `pytest` (`requirements.txt`); az `resnet18_gru`, `r2plus1d_18` és `single_frame` első futásához a torchvision előtanított súlyai (ImageNet, Kinetics) kellenek hálózatról vagy a torch hub gyorsítótárból, ennek hiányában `--no-pretrained` (csak füstteszthez).
- Forrás autómodellek (`.glb`, `.gltf`, `.fbx`, `.obj`) az `assets/models/` mappában (a jelenlegi 20 `.glb` a `D:\JRM-O` projektből származik); a normalizálás az `assets/models_normalized/` mappába írja a kanonikus változatukat; a fájlnév csak betűt, számot, `_` és `-` jelet tartalmazhat

A Python-modulokat a projekt gyökeréből, `-m` kapcsolóval kell futtatni (pl. `py -3.12 -m src.training.train`). Ha a `py` nem a 3.12-est indítja (pl. WindowsApps-alias), a telepített Pythont kell közvetlenül hívni:

```powershell
& "C:\Users\gergo\AppData\Local\Programs\Python\Python312\python.exe" -m pytest -q -m "not blender"
```

A `blender` jelölésű (lassú, valódi Blendert futtató) tesztek kimaradnak.

## Gyors indítás

Először normalizálni kell a modelleket, a generátor csak a kanonikus modelleket fogadja el. Az autó elejének irányát a program nem tudja eldönteni: az `assets/models_normalized/_checks` képein ellenőrizni kell, hogy az eleje a +Y felé néz-e.

```powershell
E:\Blender\blender.exe --background --factory-startup --python-exit-code 1 --python src/generation/normalize_models.py -- --input-dir assets/models --output-dir assets/models_normalized --overwrite
```

Próbakör (20 autó, 2 sebesség × 3 szög, a modellek és a jelenet ellenőrzésére):

```powershell
E:\Blender\blender.exe --background --factory-startup --python-exit-code 1 --python src/generation/generate_dataset.py -- --models-dir assets/models_normalized --output-dir generated_dataset_test --speeds 30,130 --angles 30,60,90 --save-blend generated_dataset_test/preview_scene.blend
```

A teljes rács (20 autó × 11 sebesség × 7 szög = 1540 áthaladás, 7700 kép) ugyanezzel a paranccsal készül `--output-dir generated_dataset` mellett, a `--speeds`, `--angles` és `--save-blend` nélkül (lásd „Teljes futtatás", 1. lépés).

A futás megszakítható és ugyanazzal a paranccsal folytatható; a `generation_manifest.json` rögzíti a configot és a modellek ujjlenyomatát, így a megváltozott modell áthaladásait a generátor felismeri. A `--overwrite` a meglévő áthaladásokat újrarendereli, a `--reset` a generátor által létrehozott, ellenőrzött kimenetet törli a generálás előtt. A generátor törlés előtt mindent ellenőriz, hiba esetén nem töröl.

## Mappaszerkezet

```text
VSD/
|-- assets/models/          forrás autómodellek
|-- assets/models_normalized/ normalizált modellek, jelentés, _checks
|-- configs/                generation_, normalization_, split_config.json (10 autós), split_config_20.json, training_config.json
|-- docs/                   projektdokumentáció (VSD_dokumentacio.docx)
|-- generated_dataset/      a teljes adathalmaz, 20 autó (képek, ground_truth.json, metadata.csv, generation_manifest.json)
|-- generated_dataset_test/ próbakör
|-- src/
|   |-- common/             közös, csak szabványkönyvtárat használó fájlsegédek
|   |-- generation/         Blender-generátor (config, fázis, manifest, biztonsági ellenőrzések) és modell-normalizáló
|   |-- dataset/            adathalmaz-ellenőrző, split és közös függvények
|   |-- training/           speed_dataset, modellek, train
|   |-- evaluation/         evaluate, compare_models, reliability (megbízhatósági intervallumok)
|   `-- reporting/          generate_plots (ábrák), make_presentation_media
|-- splits/, splits_20/     10, ill. 20 autós split (train/val/test.csv, split_summary.json)
|-- tests/                  pytest tesztek
|-- training_runs/
|   |-- cars10/             a 10 autós split futásai (checkpoint, metrikák, kiértékelések)
|   `-- cars20/             a 20 autós split futásai
|-- presentation/           bemutató és média
`-- requirements.txt
```

## Split

Autómodell szerint, ugyanabból a 20 autós adathalmazból két split készül. A validációs (`volkswagen_beetle`, `porsche_911_carrera_4`) és teszt (`volvo_s90`, `toyota_land_cruiser_200`) autók mindkettőben azonosak.

- 10 autós split (`configs/split_config.json`, 6/2/2 + `unused`) -> `splits/`.
- 20 autós split (`configs/split_config_20.json`, 16/2/2) -> `splits_20/`.

Mindkét mappában `train.csv`, `val.csv`, `test.csv`, `split_summary.json` található; az autók listája és a darabszámok a `split_summary.json` fájlokban vannak.

## Tanítás

Négy modell (`configs/training_config.json`): `resnet18_gru`, `r2plus1d_18`, `flow_cnn` és a `single_frame` kontroll (`--frame-index first|middle|last`). Mindegyik megkapja a kameraszöget is; a kimenet a sebesség km/h-ban. Egyszerű tanítás: minden réteg az első epochtól tanul, modellenként egy tanulási rátával (AdamW, koszinuszos ütemező, AMP, legfeljebb 30 epoch); a legjobb checkpointot és a korai leállást (türelem: 8 epoch) a validációs MAE adja. A futások splitenként külön mappába kerülnek (`training_runs/cars10`, `training_runs/cars20`), egy futás: `<modell>_run_NNN/` (`best_model.pt`, `last_model.pt`, `metrics.csv`, `training_config.json`). A kapcsolók listája: `py -3.12 -m src.training.train --help`.

## Teljes futtatás

A teljes folyamat sorrendben. Az adathalmaz egy (`generated_dataset`, 20 autó), a tanítás és a kiértékelés splitenként külön futásmappába kerül, így üres futásmappánál minden modell első futása `..._run_001`:

```powershell
# 0. Modellek normalizálása (Blender)
& 'E:\Blender\blender.exe' --background --factory-startup --python-exit-code 1 --python src/generation/normalize_models.py -- --input-dir assets/models --output-dir assets/models_normalized --overwrite

# 1. Teljes adathalmaz, 20 autó (Blender)
& 'E:\Blender\blender.exe' --background --factory-startup --python-exit-code 1 --python src/generation/generate_dataset.py -- --models-dir assets/models_normalized --output-dir generated_dataset

# 2. Ellenőrzés és a két split
py -3.12 -m src.dataset.inspect_dataset --dataset-dir generated_dataset --expected-grid configs/generation_config.json --require-manifest
py -3.12 -m src.dataset.split_dataset --require-manifest
py -3.12 -m src.dataset.split_dataset --require-manifest --split-config configs/split_config_20.json --output-dir splits_20

# 3-5. Splitenként (itt a 10 autós; a 20 autósnál: splits_20 / cars20)
$splits = "splits"; $root = "training_runs/cars10"

# 3. Tanítás: 3 modell + 3 single_frame kontroll
foreach ($m in "resnet18_gru","r2plus1d_18","flow_cnn") {
    py -3.12 -m src.training.train --model $m --splits-dir $splits --output-root $root
}
foreach ($f in "first","middle","last") {
    py -3.12 -m src.training.train --model single_frame --frame-index $f --splits-dir $splits --output-root $root
}

# 4. Kiértékelés a teszthalmazon
foreach ($r in "resnet18_gru","r2plus1d_18","flow_cnn","single_frame_first","single_frame_middle","single_frame_last") {
    py -3.12 -m src.evaluation.evaluate --run-dir "$root/${r}_run_001"
}
# mozgás nélküli ellenőrzés a három időbeli modellre (a single_frame-re nem futtatható)
foreach ($r in "resnet18_gru","r2plus1d_18","flow_cnn") {
    py -3.12 -m src.evaluation.evaluate --run-dir "$root/${r}_run_001" --static-input
}

# 5. Összehasonlítás és ábrák
py -3.12 -m src.evaluation.compare_models --split test --output-root $root
py -3.12 -m src.reporting.generate_plots --runs-root $root --splits-dir $splits --output-dir "$root/figures"
```

Az `evaluate` az `evaluation_test.json` és `predictions_test.csv` fájlt írja a futásmappába (MAE, RMSE, MAPE, R², hiba szög/sebesség/autó szerint, tanítóátlag-alapvonal), a `compare_models` a `training_runs/cars10/model_comparison_test.csv` táblázatba gyűjti az azonos mintahalmazon mért futásokat, és mellé a `model_reliability_test.json` fájlba bootstrap konfidenciaintervallumokat ír. A `--static-input` kiértékelés (`evaluation_test_static.json`) a mozgás eltávolításával ellenőrzi, hogy a modell valóban a mozgást használja; az összehasonlítás ezt kihagyja. Az ábrák a `figures/` mappába kerülnek (`figures/index.md` sorolja fel őket). Az eredmények értékelése a [projektdokumentációban](docs/VSD_dokumentacio.docx) van.

## Verziókezelés

A `.gitignore` szerint:

- **Verziókezelt**: a kód, a configok, a tesztek, a dokumentáció és a kis metaadatok (`metadata.csv`, `generation_manifest.json`, split CSV-k, a futások `training_config.json`/`metrics.csv`/`evaluation_*.json`/`predictions_*.csv` fájljai, a `model_comparison_*.csv/json`, ábrák) és a `presentation/` (kivéve az ignorált `presentation/kuldes/` exportcsomagot).
- **Nem verziókezelt** (nagy vagy újragenerálható): `__pycache__`, `*.blend`, az `assets/models/` 3D-forrásfájljai és textúrái (`*.glb`, `*.gltf`, `*.bin`, `*.fbx`, `*.fbm/`, `*.obj`, `*.mtl`, képfájlok), az `assets/models_normalized/*.glb`, az `_checks` PNG-k és naplók, a `generated_dataset/` képei (`*.png`) és áthaladásonkénti `ground_truth.json` fájljai (a képek nélkül nem használhatók; a generálás újra előállítja őket), a `_flow_cache`, a naplók és ideiglenes fájlok, a `*_dataset_test/` mappák, a `training_runs/**/*.pt` checkpointok, valamint az ideiglenes munkamappák.
- A forrásmodellek a `D:\JRM-O` projektből másolódnak; az `assets/models_normalized/` tartalma a `normalize_models.py`-nal újragenerálható (a `normalization_report.json` és a `canonical_checks.json` sem verziókezelt).

## Korlátok

- **Maradék pozíció-szivárgás az első és utolsó képen**: a középső kép pozíciója sebességfüggetlen, az első/utolsó képé `travel/2`-vel eltolódik, így ott gyenge sebesség-jel maradhat. Mérése a `single_frame` kontrollokkal történik.
- Szintetikus, egyszerű jelenet: kétsávos út (az autó mindig ugyanabban a sávban halad), fix fény és háttér, 20 autómodell.
- A `mercedes_benz_180_ev2` teteje felülről nem látszik (egyoldalú tetőfelület a forrásmodellben), ezért nyitott tetejűnek tűnik; a sziluett, a méret és a mozgás helyes.
