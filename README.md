# VSD – Vehicle Speed Detection

Kis tesztprojekt: egy áthaladó autó sebességének becslése néhány egymást követő képből, neurális hálóval. Az adathalmaz Blenderben, szintetikusan készül: egyenes út, fix kamera 5 m magasan, az autó állandó sebességgel halad át. Egy áthaladás (5 egymást követő kép) egy tanítóminta.

Részletek: [projektterv](docs/projekt_terv.md), [modell-normalizálás](docs/normalizalas.md), [generátor](docs/generalas.md), [split és ellenőrzés](docs/adathalmaz_split.md), [tanítás és kiértékelés](docs/tanitas.md), [ábrák](docs/abrak.md).

## Követelmények

- Blender 5.1.1 (`E:\Blender\blender.exe`), a generátor ennek beépített Pythonján fut
- A python.org-ról telepített Python 3.12.10 (`C:\Users\gergo\AppData\Local\Programs\Python\Python312\python.exe`); a parancspéldákban `py -3.12`
- Csomagok: `torch` és `torchvision` CUDA 12.8-as (`cu128`) változata, továbbá `opencv-python`, `pillow`, `numpy`, `matplotlib`, `pytest` (`requirements.txt`)
- Forrás autómodellek (`.glb`, `.gltf`, `.fbx`, `.obj`) az `assets/models/` mappában (a jelenlegi 10 `.glb` a `D:\JRM-O` projektből származik); a normalizálás az `assets/models_normalized/` mappába írja a kanonikus változatukat, a generátor ezt használja; a fájlnév csak betűt, számot, `_` és `-` jelet tartalmazhat

A Python-modulokat a projekt gyökeréből, `-m` kapcsolóval kell futtatni (pl. `py -3.12 -m src.training.train`). Ha a `py` nem a 3.12-es telepítést indítja (például egy WindowsApps-aliasra mutat), helyette közvetlenül a telepített Pythont kell hívni:

```powershell
& "C:\Users\gergo\AppData\Local\Programs\Python\Python312\python.exe" -m pytest -q -m "not blender"
```

A teljes munkafolyamat a fenti, előre telepített csomagokkal fut; futás közben nincs szükség hálózati letöltésre vagy csomagtelepítésre.

## Gyors indítás

Először a modelleket kell normalizálni (a kerekek a földre kerülnek, a hossz 4,5 m, a hossztengely az Y; lásd [docs/normalizalas.md](docs/normalizalas.md)), a generátor csak a kanonikus modelleket fogadja el. Az autó elejének irányát a program nem tudja eldönteni, ezért az `assets/models_normalized/_checks` képein ellenőrizni kell, hogy az eleje a +Y felé néz-e.

```powershell
E:\Blender\blender.exe --background --factory-startup --python-exit-code 1 --python src/generation/normalize_models.py -- --input-dir assets/models --output-dir assets/models_normalized --overwrite
```

Próbakör: mind a 10 autó, 2 sebesség × 3 szög (a modellek és a jelenet ellenőrzésére):

```powershell
E:\Blender\blender.exe --background --factory-startup --python-exit-code 1 --python src/generation/generate_dataset.py -- --models-dir assets/models_normalized --output-dir generated_dataset_test --speeds 30,130 --angles 30,60,90 --save-blend generated_dataset_test/preview_scene.blend
```

Teljes rács (10 autó × 11 sebesség × 7 szög = 770 áthaladás, 3850 kép):

```powershell
E:\Blender\blender.exe --background --factory-startup --python-exit-code 1 --python src/generation/generate_dataset.py -- --models-dir assets/models_normalized --output-dir generated_dataset
```

A futás megszakítható és ugyanazzal a paranccsal folytatható. A kimenetet a `generation_manifest.json` köti a kalibrációhoz; ha a config vagy egy modell változik, lásd a [generátor leírását](docs/generalas.md) (manifest, `--overwrite`, `--reset`). A generátor a törlés (`--reset`, modell-érvénytelenítés) előtt mindent ellenőriz: a configot, a szögenkénti kamera-/objektívillesztést, a normalizálási jelentéseket és a modellek kanonikus alakját; hiba esetén nem töröl semmit.

Az autó pozíciója áthaladásonként változik (`seed`, `phase_envelope_m`): a **középső kép** pozíciója szögenként közös, a sebességtől független 10 m-es intervallumban egyenletes eloszlású, az első és az utolsó kép ehhez képest `travel/2`-vel tolódik (sebességfüggő). Az objektív szögenként automatikusan illesztett, a sebességtől független.

## Mappaszerkezet

```text
VSD/
|-- assets/models/          forrás autómodellek
|-- assets/models_normalized/ normalizált modellek, normalization_report.json, _checks
|-- configs/
|   |-- generation_config.json   a generátor beállításai
|   |-- normalization_config.json  normalizálás (yaw, z-korrekció, küszöbök)
|   |-- split_config.json        autó -> train/val/test hozzárendelés
|   `-- training_config.json     modellenkénti tanítási beállítások
|-- docs/                   dokumentáció (projekt_terv, normalizalas, generalas, adathalmaz_split, tanitas, abrak)
|-- generated_dataset/      a teljes adathalmaz (képek + ground_truth.json + metadata.csv + generation_manifest.json)
|-- generated_dataset_test/ próbakör kimenete
|-- src/
|   |-- generation/         Blender-generátor és modell-normalizáló
|   |-- dataset_tools/      adathalmaz-ellenőrző és közös függvények
|   |-- training/           split, dataset, modellek, train, evaluate, compare_models
|   `-- project_tools/      generate_plots.py (ábrák)
|-- splits/                 train.csv, val.csv, test.csv, split_summary.json
|-- tests/                  pytest tesztek
|-- training_runs/          tanítási futások (checkpoint, metrikák, kiértékelések)
|-- presentation/           (még üres)
`-- requirements.txt
```

## Split

Autómodell szerint: 6 tanító / 2 validációs / 2 teszt autó (`configs/split_config.json`); egy áthaladás képei sosem kerülnek két halmazba. Kimenet: `splits/train.csv`, `val.csv`, `test.csv`, `split_summary.json`.

```powershell
py -3.12 -m src.dataset_tools.inspect_dataset --dataset-dir generated_dataset --expected-grid configs/generation_config.json --require-manifest
py -3.12 -m src.training.split_dataset --require-manifest
```

Az ellenőrző és a split szkript a `generation_manifest.json` alapján a származást is ellenőrzi (`--require-manifest`: hiba, ha nincs manifest); a split kiírása szakaszos, hiba esetén visszaállítja a korábbi fájlokat. Részletek: [docs/adathalmaz_split.md](docs/adathalmaz_split.md).

## Tanítás

Négy modell (`configs/training_config.json`): `resnet18_gru`, `r2plus1d_18`, `flow_cnn` és a `single_frame` kontroll (`--frame-index first|middle|last`). Mindegyik megkapja a kameraszöget is, a kimenet a sebesség km/h-ban (regresszió).

```powershell
py -3.12 -m src.training.train --model resnet18_gru
py -3.12 -m src.training.train --model r2plus1d_18
py -3.12 -m src.training.train --model flow_cnn
py -3.12 -m src.training.train --model single_frame --frame-index first
```

A futás a `training_runs/<modell>_run_NNN/` mappába kerül (`best_model.pt`, `last_model.pt`, `metrics.csv`, `training_config.json`). Részletek: [docs/tanitas.md](docs/tanitas.md).

## Kiértékelés

```powershell
py -3.12 -m src.training.evaluate --run-dir training_runs/resnet18_gru_run_001
py -3.12 -m src.training.compare_models --split test
```

Az `evaluate` elutasítja az átfedő kiértékelést (pl. a teszt nem fedhet át a tanító/validációs autókkal), a korábbi kóddal mentett checkpointokat újra kell tanítani. Az `evaluate` a futásmappába írja az `evaluation_test.json` és `predictions_test.csv` fájlt (MAE, RMSE, MAPE, R², hiba szög/sebesség/autó szerint, átlag-alapvonal); a `compare_models` a `training_runs/model_comparison_test.csv` táblázatba gyűjti az azonos mintahalmazon mért futásokat.

Tesztek: `py -3.12 -m pytest -q -m "not blender"` (a `blender` jelölésű tesztek a valódi Blendert is futtatják, lassúak).

## Ábrák

Az adathalmazról, a tanításról és az összehasonlításról magyar feliratú PNG ábrák készülnek a `training_runs/figures/` mappába (`index.md` listával): adathalmaz-áttekintés, példaképek, tanítási görbék, becsült és valós sebesség, hibaeloszlás, modell-összehasonlítás (sraffozott kontrollokkal és az átlag-alapvonallal), MAE szög/sebesség/autó szerint.

```powershell
py -3.12 -m src.project_tools.generate_plots
```

Részletek: [docs/abrak.md](docs/abrak.md).

## Teljes futtatás

A teljes folyamat sorrendben (alapmappák: `generated_dataset`, `splits`, `training_runs`; a futásnevek tiszta `training_runs` mappát feltételeznek, ahol minden modell első futása `..._run_001`):

```powershell
# 0. Modellek normalizálása (Blender)
E:\Blender\blender.exe --background --factory-startup --python-exit-code 1 --python src/generation/normalize_models.py -- --input-dir assets/models --output-dir assets/models_normalized --overwrite

# 1. Teljes adathalmaz (Blender)
E:\Blender\blender.exe --background --factory-startup --python-exit-code 1 --python src/generation/generate_dataset.py -- --models-dir assets/models_normalized --output-dir generated_dataset

# 2. Ellenőrzés és split
py -3.12 -m src.dataset_tools.inspect_dataset --dataset-dir generated_dataset --expected-grid configs/generation_config.json --require-manifest
py -3.12 -m src.training.split_dataset --require-manifest

# 3. Tanítás: 3 modell + 3 single_frame kontroll
py -3.12 -m src.training.train --model resnet18_gru
py -3.12 -m src.training.train --model r2plus1d_18
py -3.12 -m src.training.train --model flow_cnn
py -3.12 -m src.training.train --model single_frame --frame-index first
py -3.12 -m src.training.train --model single_frame --frame-index middle
py -3.12 -m src.training.train --model single_frame --frame-index last

# 4. Kiértékelés a teszthalmazon
py -3.12 -m src.training.evaluate --run-dir training_runs/resnet18_gru_run_001
py -3.12 -m src.training.evaluate --run-dir training_runs/r2plus1d_18_run_001
py -3.12 -m src.training.evaluate --run-dir training_runs/flow_cnn_run_001
py -3.12 -m src.training.evaluate --run-dir training_runs/single_frame_first_run_001
py -3.12 -m src.training.evaluate --run-dir training_runs/single_frame_middle_run_001
py -3.12 -m src.training.evaluate --run-dir training_runs/single_frame_last_run_001

# 5. Összehasonlítás és ábrák
py -3.12 -m src.training.compare_models --split test
py -3.12 -m src.project_tools.generate_plots
```

## Verziókezelés

A `.gitignore` szerint:

- **Verziókezelt**: a kód, a configok, a tesztek, a dokumentáció és a kis metaadatok (`ground_truth.json`, `metadata.csv`, `generation_manifest.json`, a split CSV-k, a futások `metrics.csv`/`evaluation_*.json`/`predictions_*.csv` fájljai, az ábrák).
- **Nem verziókezelt** (nagy vagy újragenerálható): `__pycache__`, `*.blend`, az `assets/models/` minden támogatott 3D-forrásformátuma és a hozzájuk tartozó textúrák/anyagfájlok (`*.glb`, `*.gltf`, `*.bin`, `*.fbx`, `*.fbm/`, `*.obj`, `*.mtl`, képfájlok), az `assets/models_normalized/*.glb` (valamint `*.tmp.glb`), az `_checks` PNG-k és naplók, a `generated_dataset/` képei (`*.png`), a `_flow_cache`, a naplók és ideiglenes fájlok, a `*_dataset_test/` mappák (a próbakör teljes kimenete), a `training_runs/**/*.pt` checkpointok, valamint az ideiglenes munkamappák.
- A forrásmodellek (`assets/models/*.glb`) a `D:\JRM-O` projektből másolódnak. Az `assets/models_normalized/` tartalma a `normalize_models.py`-nal bármikor újragenerálható; a `normalization_report.json` és a `canonical_checks.json` sem verziókezelt.

## Korlátok

- **Maradék pozíció-szivárgás az első és utolsó képen**: a középső kép pozíciója sebességfüggetlen, az első/utolsó képé `travel/2`-vel eltolódik, így ott gyenge sebesség-jel maradhat. Mérése a `single_frame` kontrollokkal történik: a `middle` a tiszta szivárgásteszt (ha a teszt-MAE-je érdemben jobb az átlag-alapvonalnál, `mean_baseline_mae_kmh`, a jel nem a mozgásból jön), a `first`/`last` a végpont-jelet mutatja. Lásd [docs/generalas.md](docs/generalas.md) (Korlátok) és [docs/tanitas.md](docs/tanitas.md).
- Szintetikus, egyszerű jelenet: egy sáv, fix fény, szín és háttér, 10 autómodell.
