# Tanítás és kiértékelés

Kód: `src/training/` (`train.py`, `evaluate.py`, `compare_models.py`, `dataset.py`, `model.py`). Beállítás: `configs/training_config.json`. Minden parancs a projekt gyökeréből, a telepített Python 3.12-vel, modulként fut:

```powershell
py -3.12 -m src.training.train --model resnet18_gru
```

## A feladat

Bemenet egy áthaladás: `frames_per_pass` (5) egymást követő 256 × 256-os RGB kép és a kameraszög (fok). Kimenet egy skalár: az autó sebessége km/h-ban (regresszió). A szög skalárként (`szög / 90`) kerül be a modell regressziós fejébe, hogy a háló tudja, milyen nézőpontból látja a mozgást. A tanító halmazon tanulunk, a validációs halmaz MAE-je dönt a legjobb checkpointról és a korai leállásról, a teszthalmaz csak a végső kiértékelésben szerepel. A split autómodell szerint történik ([adathalmaz_split.md](adathalmaz_split.md)), a minták a [generalas.md](generalas.md) szerint készülnek.

## Modellek

Mindegyik modell `(frames, angle)` bemenetből egy normalizált skalárt ad (`[B]` alakú). A fej mindenhol azonos: `Linear(jellemzők + 1, 128) - ReLU - Dropout(0,2) - Linear(128, 1)`; a `+ 1` a kameraszög.

| Modell (`--model`) | Architektúra | Bemenet (tenzor) | Szög |
|---|---|---|---|
| `resnet18_gru` | ResNet-18 (ImageNet-előtanítás) képenként 512 jellemzőt ad, ezeket egy GRU (512 -> 128, az utolsó rejtett állapot) dolgozza fel időben | RGB `[B, T, 3, 256, 256]`, ImageNet-normalizálás | a GRU kimenetéhez fűzve a fejben |
| `r2plus1d_18` | torchvision R(2+1)D-18 (Kinetics-előtanítás), 512 jellemző | RGB `[B, T, 3, H, W]`, belül `[B, 3, T, H, W]`-re forgatva, Kinetics-normalizálás | a 512 jellemzőhöz fűzve |
| `flow_cnn` | kis CNN a számolt optikai áramláson: 4 blokk (Conv3x3 - BatchNorm - ReLU - MaxPool2; 16, 32, 64, 128 csatorna), majd a mozgás-nagysággal súlyozott pooling (hogy a kis autót ne hígítsa az út), 128 jellemző. Nincs előtanított rész | flow `[B, T-1, 2, H, W]`, a hálóban `2*(T-1)` = 8 csatornára simítva | a 128 jellemzőhöz fűzve |
| `single_frame` | kontroll: ugyanaz a ResNet-18 és fej, de **egyetlen** képet lát; nincs időbeli információ | RGB `[B, 1, 3, H, W]`, ImageNet-normalizálás | a 512 jellemzőhöz fűzve |

A globális átlagolás (`GlobalAveragePool`) `mean`-nel készül, hogy a CUDA-visszaterjesztés determinisztikus maradjon.

### `single_frame` kontroll

A `--frame-index first|middle|last` választja ki a képet (alap `first`). Az indexek 5 képnél: `first` = 0, `middle` = 2 (páros számú képnél a két középső közül a későbbi), `last` = 4. A `--frame-index` csak a `single_frame` modellnél engedélyezett. A futásmappa neve `single_frame_<first|middle|last>_run_NNN`. A kontroll célja a szivárgás mérése (lásd lent). Páros képszámnál a generátor "középső" pozíciója két kép közé esik, a `middle` kontroll viszont a későbbi képet használja, ezért a tiszta szivárgásteszt (a sebességfüggetlen középső pozíció) páratlan `frames_per_pass` mellett pontos (alap: 5).

## Optikai áramlás és gyorsítótár

A `flow_cnn` bemenete OpenCV Farnebäck áramlás az egymást követő szürkeárnyalatos képpárokra (`T - 1` = 4 mező, mezőnként 2 csatorna, pixel/kép egységben). Paraméterek: `pyr_scale` 0,5, `levels` 3, `winsize` 15, `iterations` 3, `poly_n` 5, `poly_sigma` 1,2. Az áramlást a program egy **rögzített** `FLOW_SCALE` = 20 pixel/kép értékkel osztja (nem áthaladásonként normalizál, mert az elmosná a sebességkülönbséget).

Az áramlás drága, ezért `.npy` fájlba kerül (float32, alak `(T-1, 2, H, W)`): alapból a `<dataset-dir>/_flow_cache/<relative_pass_path>/flow_<hash>.npy`, vagy a `--cache-dir` mappába. A fájlnév hash-e az algoritmus-paraméterekből, az OpenCV verzióból, a képméretből, az adathalmaz útvonalából és a forrás PNG-k nevéből, méretéből és módosítási idejéből számolódik. Ha a forrás képek változnak, a hash is változik, és új fájl készül; a sérült vagy rossz alakú fájlt a program újraszámolja. Az írás atomikus (ideiglenes fájl, majd átnevezés). Az augmentáció az áramlásra nem vonatkozik.

## Cél-normalizálás

A háló normalizált sebességet tanul: `(v - 80) / 50` (`TARGET_NORMALIZATION`: `center` 80 km/h, `scale` 50 km/h). A konstansok rögzítettek (nem a tanító adatból számolódnak), és a checkpointba, valamint a `preprocessing_spec`-be is bekerülnek. A veszteség a normalizált célon számolódik, a MAE és RMSE pedig a visszaszámolt km/h-n.

## Fagyasztás és finomhangolás

- **`freeze_backbone`**: ha igaz, az előtanított törzs (`backbone`) paraméterei nem tanulnak, csak a fej (és a `resnet18_gru` GRU-ja). Alap: igaz minden előtanított modellnél. A `flow_cnn`-nél nincs fagyasztható törzs, ott a `--freeze-backbone` hiba. Ha hamis, a törzs `backbone_lr` tanulási rátával tanul (a fej `lr`-rel).
- **BatchNorm eval**: fagyasztott törzs esetén a törzs BatchNorm rétegei a tanítás alatt is `eval` módban maradnak (a pretrained statisztikák nem változnak), akkor is, ha később a `layer4`-et feloldják.
- **`unfreeze_last_stage_epoch`**: a megadott (1-től számolt) epochtól a törzs utolsó szakasza (`backbone.layer4`) is tanul `backbone_lr` rátával (addig 0 a rátája az optimalizálóban). Csak fagyasztott törzs mellett és előtanított modellnél engedélyezett, az értéke legalább 1 és **kisebb, mint az `epochs`** (különben a feloldás sosem következne be); `null` = soha. A feloldás epochjában a korai leállás számlálója nullázódik, és a korai leállás **a feloldás epochja előtt nem léphet életbe** (a `patience` addig nem állítja meg a tanítást).
- Az optimalizáló AdamW (`weight_decay`), az ütemező `CosineAnnealingLR` (`T_max` = `epochs`).

## `configs/training_config.json`

Modellenként egy szakasz (`resnet18_gru`, `r2plus1d_18`, `flow_cnn`, `single_frame`), ugyanazokkal a kulcsokkal. A CLI kapcsolók felülírják.

| Kulcs | Jelentés |
|---|---|
| `lr` | a fej (és a flow_cnn teljes hálójának) tanulási rátája |
| `batch_size` | batch-méret |
| `batch_size_note` | szöveges megjegyzés: becsült, nem mért érték 16 GB CUDA-ra AMP-vel; nem befolyásolja a futást |
| `amp` | automatikus kevert pontosság (csak CUDA-n aktív) |
| `freeze_backbone` | a törzs fagyasztása (lásd fent) |
| `unfreeze_last_stage_epoch` | a `layer4` feloldásának epochja vagy `null` |
| `backbone_lr` | a törzs (vagy a feloldott `layer4`) tanulási rátája |
| `fps`, `frames_per_pass` | az elvárt értékek; ha a split CSV eltér, hiba |
| `epochs` | legfeljebb ennyi epoch |
| `weight_decay` | AdamW súlycsökkentés |
| `patience` | ennyi epoch javulás nélkül (validációs MAE) a tanítás leáll; ha van `unfreeze_last_stage_epoch`, csak a feloldás epochjától számítva (a számláló a feloldáskor nullázódik) |

Alapértékek: `resnet18_gru` lr 1e-4, batch 64; `r2plus1d_18` lr 1e-4, batch 32; `flow_cnn` lr 1e-3, batch 64, `freeze_backbone` hamis; `single_frame` lr 1e-4, batch 128; mindenhol `epochs` 30, `patience` 8, `backbone_lr` 1e-5, `weight_decay` 1e-4, `amp` igaz, `unfreeze_last_stage_epoch` null.

## `train.py`

```powershell
py -3.12 -m src.training.train --model resnet18_gru
py -3.12 -m src.training.train --model single_frame --frame-index middle --run-name single_frame_middle_a
py -3.12 -m src.training.train --model resnet18_gru --unfreeze-last-stage-epoch 10
```

| Kapcsoló | Alap | Jelentés |
|---|---|---|
| `--model` | kötelező | `resnet18_gru`, `r2plus1d_18`, `flow_cnn` vagy `single_frame` |
| `--config` | `configs/training_config.json` | a tanítási config |
| `--dataset-dir` | `generated_dataset` | az adathalmaz |
| `--splits-dir` | `splits` | a `train.csv`, `val.csv` (és opcionálisan `test.csv`) mappája |
| `--output-root` | `training_runs` | a futásmappák szülője |
| `--cache-dir` | `<dataset-dir>/_flow_cache` | az áramlás gyorsítótára |
| `--run-name` | automatikus | a futásmappa neve (egyetlen mappanév; ha már létezik, hiba). Nélküle `<modell>_run_NNN` |
| `--frame-index` | `first` | csak `single_frame`: `first`, `middle` vagy `last` |
| `--epochs`, `--batch-size`, `--lr`, `--weight-decay`, `--patience`, `--backbone-lr`, `--unfreeze-last-stage-epoch`, `--fps`, `--frames-per-pass` | config | felülírja a config értékét |
| `--freeze-backbone` / `--no-freeze-backbone` | config | a törzs fagyasztása |
| `--amp` / `--no-amp` | config | kevert pontosság |
| `--num-workers` | 0 | DataLoader worker-ek száma |
| `--seed` | 42 | véletlenmag (determinisztikus algoritmusok bekapcsolva) |
| `--device` | `auto` | `auto`, `cpu`, `cuda` stb. |
| `--loss` | `smooth_l1` | `smooth_l1` vagy `mse` |
| `--no-pretrained` | ki | előtanított súlyok nélkül (gyors füstteszthez); ha nem tölthetők le a súlyok, ez a kapcsoló a megoldás |

A tanító halmazon RGB-augmentáció fut: a fényerő és a kontraszt 0,9–1,1 közötti, az **egész sorozatra közös** véletlen szorzó (így a képek közti különbségek nem torzulnak). A validációs és teszthalmaz nem kap augmentációt.

### A futásmappa tartalma (`training_runs/<futás>/`)

| Fájl | Tartalom |
|---|---|
| `training_config.json` | a futás teljes beállítása: CLI/config értékek, `preprocessing_spec`, `train_mean_speed_kmh`, `split_membership`, `dataset_identity`, `train_sample_fingerprint`, `sample_fingerprint_version`, `dataset_options` |
| `metrics.csv` | epochonként: `epoch`, `train_loss`, `val_loss`, `val_mae_kmh`, `val_rmse_kmh`, `lr`, `backbone_lr`, `time` |
| `best_model.pt` | a legkisebb validációs MAE-jű epoch checkpointja |
| `last_model.pt` | az utolsó epoch checkpointja |
| `evaluation_*.json`, `predictions_*.csv` | az `evaluate.py` kimenete (lásd lent) |

A checkpoint önálló: modellnév, epoch, `val_mae_kmh`, a modell/optimalizáló/ütemező/scaler állapota, a `preprocessing_spec`, a `target_normalization`, a `train_mean_speed_kmh`, a `split_membership` (a train/val/test eredeti összetétele) és a teljes `training_config`.

## `evaluate.py`

```powershell
py -3.12 -m src.training.evaluate --run-dir training_runs/resnet18_gru_run_001
py -3.12 -m src.training.evaluate --run-dir training_runs/resnet18_gru_run_001 --split val
py -3.12 -m src.training.evaluate --checkpoint training_runs/resnet18_gru_run_001/last_model.pt
```

| Kapcsoló | Alap | Jelentés |
|---|---|---|
| `--run-dir` / `--checkpoint` | egyik kötelező | a futásmappa (a `best_model.pt`-t értékeli) vagy egy konkrét checkpoint |
| `--split` | `test` | `train`, `val` vagy `test` |
| `--dataset-dir`, `--splits-dir`, `--cache-dir` | a checkpoint configjából | felülírhatók |
| `--batch-size` | a checkpoint configjából | |
| `--num-workers` | 0 | |
| `--device` | `auto` | |
| `--amp` / `--no-amp` | a checkpoint configjából | |

**Előfeldolgozás a checkpointból.** A kiértékelés nem a kód aktuális alapértékeit használja: a checkpointban tárolt `preprocessing_spec`-et olvassa vissza és ellenőrzi (verzió, mód, képkocka-kiválasztás, képméret, RGB-normalizálás, szögskála, cél-normalizálás, áramlás-paraméterek, futtatási verziók), és ezzel építi a bemenetet. A spec nélküli (régi) checkpoint hibát ad. Ugyanígy hibát ad az a checkpoint is, amelyben nincs `split_membership` (a korábbi kód mentette): az ilyeneket **újra kell tanítani** az aktuális kóddal.

**Split-ellenőrzés.** A kiértékelés a kért halmaz összetételét összeveti a checkpointba mentett eredeti split-összetétellel (`split_membership`: autónevek, modellmappák, az áthaladáslista hash-e): a `--split test` nem fedhet át a tanító **vagy** a validációs autókkal, a `--split val` a tanító autókkal; a `--split train` csak akkor engedett, ha pontosan az eredeti tanítóhalmaz (azonos autók és áthaladáslista). Átfedés esetén `Evaluation <split> overlaps checkpoint ... cars` hiba. Ha a torch/torchvision/OpenCV verziója eltér a mentettől, figyelmeztetést ír.

**Kimenet** (a checkpoint mappájában; a `best_model.pt` esetén `evaluation_<split>.json` és `predictions_<split>.csv`, más checkpointnál `..._<split>_<checkpoint neve>`, pl. `evaluation_test_last_model.json`):

- `evaluation_<...>.json` mezői: `count`, `mae_kmh`, `rmse_kmh`, `mape_percent`, `mape_count`, `r2`, `max_error_kmh`; `mae_per_camera_angle`, `mae_per_speed`, `mae_per_model_name`; `train_mean_speed_kmh`, `mean_baseline_mae_kmh`; `model_name`, `checkpoint`, `checkpoint_sha256`, `checkpoint_epoch`, `split`, `device`, `amp`, `preprocessing_spec`, `frame_selection`, `runtime_versions`, `sample_fingerprint`, `sample_fingerprint_version`, `dataset_identity`, `dataset_dir`, `split_csv`.
- `predictions_<...>.csv` oszlopai: `relative_pass_path`, `model_name`, `camera_angle_deg`, `speed_kmh`, `predicted_kmh`, `error_kmh`, `mean_baseline_kmh`, `mean_baseline_error_kmh`.

**Átlag-alapvonal.** A `mean_baseline_*` azt méri, mennyit hibázna az a "modell", amely mindig a **tanítóhalmaz átlagsebességét** (`train_mean_speed_kmh`) jósolja. A tanult modellnek ezt kell érdemben alulmúlnia; a `mean_baseline_mae_kmh` a vizsgált halmazon számolt MAE ezzel az állandó jóslattal.

## `compare_models.py`

Az értékelt futásokat egy táblázatba gyűjti.

```powershell
py -3.12 -m src.training.compare_models --split test
py -3.12 -m src.training.compare_models --runs training_runs/resnet18_gru_run_001 training_runs/single_frame_first_run_001 --output training_runs/cmp.csv
```

| Kapcsoló | Alap | Jelentés |
|---|---|---|
| `--output-root` | `training_runs` | itt keresi a `*/evaluation_*.json` fájlokat |
| `--runs` | mind | konkrét futásmappák (az összes `evaluation_*.json`-jukat veszi) |
| `--output` | `<output-root>/model_comparison_<split>.csv` | a CSV neve; mellé azonos nevű `.json` is készül |
| `--split` | `test` | melyik halmaz kiértékeléseit hasonlítsa |

A szűrés: az eltérő `split`-ű kiértékelések kimaradnak (figyelmeztetéssel); az olyan kiértékelés is kimarad, amelynek nincs, vagy nem a jelenlegi (4-es) verziójú a `sample_fingerprint`-je (a régi, 3-as verziójú kiértékeléseket újra kell futtatni). A hiányos vagy sérült futásmappa (pl. nincs `metrics.csv`) figyelmeztetéssel kimarad, nem állítja le az összehasonlítást. A megmaradókat **mintaujjlenyomat szerint csoportosítja**, és csak az azonos mintahalmazon mért futásokat veti össze (MAE szerint rendezve). Több csoport esetén külön fájlt ír, a fájlnevet az ujjlenyomattal kiegészítve. A táblázat soronként a futás adatait tartalmazza (modell, `frame_selection`, checkpoint, legjobb/utolsó validációs MAE, `mae_kmh`, `rmse_kmh`, `mape_percent`, `r2`, `max_error_kmh`, átlag-alapvonal, szögenkénti/sebességenkénti/autónkénti MAE stb.).

**Mintaujjlenyomat (v4).** Egy SHA-256, amely a következőkből áll: (1) az adathalmaz azonossága (`dataset_identity`), (2) áthaladásonként az útvonal, a sebesség, a szög, az fps, a képszám, a **teljes képsorozat tartalmi hash-e** (`frames_sha256`: minden `frame_NNNN.png` fájl bájtjainak hash-e, névvel együtt; a fájlméret/időbélyeg alapján gyorsítótárazva), a `passage_phase`, az első kép pozíciója és a `ground_truth.json` hash-e. Így egy újrarenderelt (megváltozott pixelű) minta más ujjlenyomatot ad. A képkocka-kiválasztás **nincs benne**, ezért a `single_frame` kontrollok és az időbeli modellek ugyanazon a renderelt mintákon hasonlíthatók össze.

**Adathalmaz-azonosság (`dataset_identity`).** Ha van `generation_manifest.json`, az azonosság a manifest `invariant_config`-jának, `generator_version`-jének és **csak az adott split modelljeinek** rögzített adatainak (a modellfájl hash-e és a normalizálási rekord: forrás-hash, normalizáló-verzió, alkalmazott beállítás) hash-e. A rács bővítése vagy egy másik split modelljének cseréje így nem változtatja meg. Manifest nélkül a `metadata.csv` bájtjai adják a hash-t.

## Szivárgás elleni védelmek

- **Splitek szétválasztása**: a `train.py` indulás előtt ellenőrzi, hogy a train, val (és ha létezik, test) split között nincs átfedés sem `relative_pass_path`, sem `model_name` szerint (a feloldott, normalizált elérési utakat hasonlítja, így a más írásmódú azonos útvonal sem csúszhat át); átfedés esetén hiba. Az eredeti összetételt a checkpoint `split_membership` mezője őrzi, és az `evaluate` ennek alapján utasítja el az átfedő kiértékelést. A split az autómodell szerint készül, így egy autó sosem szerepel két halmazban.
- **A teszthalmaz nem vesz részt a tanításban**: a `test.csv` a `train.py`-ban csak az átfedés-ellenőrzéshez töltődik be; a checkpoint-választás és a korai leállás a validációs MAE-re épül.
- **Rögzített normalizálás**: a cél-, RGB- és áramlás-normalizálás rögzített konstans, nem a val/test adatból számolódik; a val és test ugyanazt a `preprocessing_spec`-et kapja, mint a tanítás.
- **Augmentáció csak a tanításon**; a fagyasztott törzs BatchNorm rétegei nem frissítik a statisztikájukat.
- **Átlag-alapvonal a tanítóhalmazból**: a `train_mean_speed_kmh` a tanítóhalmazból jön.
- **Összevethetőség**: a `compare_models` csak azonos mintaujjlenyomatú kiértékeléseket vet össze.
- **Fázis-szivárgás**: a generátor a középső kép pozícióját sebességfüggetlen intervallumból veszi, az első és utolsó képé viszont `travel/2`-vel eltolódik ([generalas.md](generalas.md), "Áthaladási fázis"). A `single_frame --frame-index middle` a **tiszta szivárgásteszt**, a `first` és `last` a végpont-jelet mutatja; mindhárom mérhető:

```powershell
foreach ($f in "first","middle","last") { py -3.12 -m src.training.train --model single_frame --frame-index $f }
```

Ezután mindhárom futásra `evaluate` és `compare_models`. Ha a `middle` kontroll MAE-je érdemben kisebb az átlag-alapvonalénál, a modell a mozgáson kívüli (megjelenés, nem szándékolt kapcsolat) jelet használ; a `first`/`last` kontrollnál egy kis javulás a végpont-eltolódás miatt elvárható.
