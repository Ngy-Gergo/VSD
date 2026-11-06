# Ábrák

Kód: `src/project_tools/generate_plots.py`. A mentett adathalmazból és futás-fájlokból statikus PNG ábrákat készít (matplotlib, `Agg` háttér, 150 dpi), magyar feliratokkal. Nem importálja a tanító kódot (torch/OpenCV nélkül is fut), és soha nem tanít vagy értékel újra: csak a már meglévő fájlokat olvassa.

## Futtatás

Két egyenértékű alak (a szkript a projekt gyökerét maga adja a `sys.path`-hoz):

```powershell
py -3.12 -m src.project_tools.generate_plots
py -3.12 src/project_tools/generate_plots.py
```

| Kapcsoló | Alap | Jelentés |
|---|---|---|
| `--runs-root` | `training_runs` | a futásmappák és a `model_comparison_*.json` helye |
| `--dataset-dir` | `generated_dataset` | az adathalmaz (`metadata.csv`, képek) |
| `--splits-dir` | `splits` | a `train.csv`, `val.csv`, `test.csv` mappája |
| `--output-dir` | `training_runs/figures` | ide kerülnek az ábrák és az `index.md` |
| `--split` | `test` | melyik halmaz kiértékelését ábrázolja (`train`, `val`, `test`) |
| `--runs` | mind | konkrét futások (mappanév a `--runs-root` alatt, vagy útvonal) |

Példa a próbakör ábráira:

```powershell
py -3.12 -m src.project_tools.generate_plots --dataset-dir generated_dataset_test --splits-dir generated_dataset_test/_splits --runs-root training_runs --output-dir generated_dataset_test/_figures
```

Futások automatikus keresése: a `--runs-root` azon almappái, amelyekben van `metrics.csv`, `training_config.json`, `evaluation_<split>.json` vagy `predictions_<split>.csv`.

## Bemenetek

| Fájl | Mire kell |
|---|---|
| `<dataset-dir>/metadata.csv` | adathalmaz-áttekintés, példaképek |
| `<dataset-dir>/<áthaladás>/frame_*.png` | példaképek |
| `<splits-dir>/train.csv`, `val.csv`, `test.csv` | az áttekintő ábra színezése (mindhárom kell, és egyezniük kell a `metadata.csv`-vel) |
| `<runs-root>/model_comparison_<split>[_<ujjlenyomat>].json` | a `compare_models` rekordjai (kiegészítő forrás) |
| `<futás>/metrics.csv` | tanítási görbék (`epoch`, `train_loss`, `val_loss`, `val_mae_kmh`) |
| `<futás>/training_config.json` | modellnév, képkocka-kiválasztás (tartalék forrás) |
| `<futás>/evaluation_<split>.json` | metrikák, mintaujjlenyomat, csoportonkénti MAE |
| `<futás>/predictions_<split>.csv` | becslés-ábrák, hiba-eloszlás, alapvonal |

## Az ábrák

| Fájl | Mit mutat |
|---|---|
| `dataset_overview.png` | Három oszlopdiagram: az áthaladások száma autómodell, sebesség és kameraszög szerint, halmazonként színezve (tanító, validációs, teszt; a nem besorolt szürke) |
| `dataset_example_angle_<szög>.png` | Példaáthaladás első és utolsó képkockája; három ábra: a legkisebb, a középső és a legnagyobb szög az adathalmazban. Az adott szög legnagyobb sebességű áthaladását választja (azonos sebességnél modellnév szerint), amelynek mindkét képe olvasható; a cím a szöget, sebességet és autómodellt tartalmazza |
| `run_<futás>_training_curves.png` | Futásonként: a tanítási és validációs veszteség (normalizált) és a validációs MAE (km/h) epochonként |
| `run_<futás>_predicted_vs_true_<split>.png` | Becsült és valós sebesség pontdiagramja, kameraszög szerint színezve, az ideális becslés (y = x) szaggatott egyenesével |
| `run_<futás>_error_distribution_<split>.png` | A becslési hiba (becsült - valós, km/h) hisztogramja, a nulla jelölésével |
| `model_comparison_<split>.png` | MAE és RMSE oszlopok modellenként. A `single_frame` kontrollok **sraffozott** oszlopok, szürke háttéren, kis hézag után; a **szaggatott vízszintes vonal** a tanítóátlag-alapmodell (a tanítóhalmaz átlagsebességét jósoló modell) hibája, a címkében az átlaggal |
| `mae_by_camera_angle_<split>.png` | MAE a kameraszög függvényében, modellenként egy vonal (a kontrollok szaggatottan) |
| `mae_by_speed_<split>.png` | MAE a valós sebesség függvényében, ugyanígy |
| `mae_by_car_model_<split>.png` | MAE autómodellenként, modellenként csoportosított oszlopok (a kontrollok sraffozva); a hiányzó csoport hézag, nem nulla |
| `index.md` | az elkészült ábrák listája fájlnévvel és magyar képaláírással |

A `<futás>` a futásmappa nevéből és az útvonal 10 karakteres hash-éből áll (pl. `resnet18_gru_run_001_fd60d21fab`), hogy a nevek ütközésmentesek legyenek. A modellek címkéi: `ResNet-18 + GRU`, `R(2+1)D-18`, `Optikai áramlás + CNN`, `Egy képkocka – első|középső|utolsó (kontroll)`; ha egy modellből több futás van, a futás neve is szerepel szögletes zárójelben. A színek modellenként rögzítettek.

## Mintaujjlenyomat szerinti csoportosítás

Az összehasonlító ábrák (`model_comparison`, `mae_by_*`) csak azonos mintahalmazon mért futásokat vetnek össze. Egy futás akkor kerül be, ha van kiértékelése a kért halmazra, és annak `sample_fingerprint` értéke 64 hexa karakter, a `sample_fingerprint_version` pozitív egész. Az ábrageneráló **nem** köti a jelenlegi (4-es) verzióhoz: a futásokat `(verzió, ujjlenyomat)` szerint csoportosítja, a `compare_models` viszont csak a 4-es verziót fogadja el. A hiányzót vagy érvénytelent kihagyja (figyelmeztetéssel). Ha több különböző csoport van, külön ábrasorozat készül, a fájlnevek az egész ujjlenyomatot is tartalmazzák (`model_comparison_test_<ujjlenyomat>.png`), és ha többféle verzió is van, `_v<verzió>` is kerül beléjük; az ábra címében az ujjlenyomat első 12 karaktere látszik ("Mintaazonosító").

## Konzisztencia-ellenőrzések és kihagyások

Az ábrák nem készülnek el, ha a bemenet ellentmondásos; ilyenkor a program `Skipping <ábra>: <ok>` üzenetet ír a hibakimenetre, és a többivel folytatja. Ellenőrzések:

- A CSV-k kötelező oszlopai, az áthaladás-útvonalak érvényessége, a duplikátumok, a sebesség > 0 és a szög (0, 90] tartomány; a split CSV-k egyeznek a `metadata.csv`-vel, és egy áthaladás csak egy halmazban szerepelhet.
- `metrics.csv`: egész, egyedi epochok, nemnegatív MAE.
- Predikciók: `error_kmh` = `predicted_kmh` - `speed_kmh`; a sorok száma egyezik az `evaluation.count` értékkel; az áthaladások halmaza egyezik az értékelés `split_csv` fájljáéval, és a sebesség/szög/modell is; az újraszámolt MAE és RMSE legfeljebb 0,001 km/h-val tér el a mentett értéktől.
- **Csoportonkénti MAE újraszámolása**: a szög, a sebesség és az autómodell szerinti MAE-ábrákhoz a program a predikciókból újraszámolja a csoportonkénti MAE-t, és összeveti az `evaluation_*.json` mentett csoportjaival: a csoportok halmaza egyezzen, az értékek legfeljebb 0,001 km/h-val térjenek el; különben az adott futás kimarad az ábráról.
- **Checkpoint-specifikus predikció**: a predikciós fájl a kiértékelés nevéből jön: `evaluation_<split>.json` mellé `predictions_<split>.csv`; ha csak az összehasonlító rekord van meg, annak `evaluation_json` neve (pl. `evaluation_test_last_model.json`) adja a párját (`predictions_test_last_model.csv`), így egy nem a legjobb checkpointra készült kiértékelés sem keveredik a `best_model.pt` predikcióival.
- Az alapmodell hibáját a program a predikciók valós sebességeiből és az `evaluation.train_mean_speed_kmh` értékből számolja újra.
- A `model_comparison_*.json` rekordját csak akkor használja, ha minden azonosító mezője (split, ujjlenyomat, checkpoint hash és epoch, modell, képkocka-kiválasztás, `count`, MAE, RMSE, átlag, alapvonal) egyezik az aktuális kiértékeléssel; ha nincs kiértékelés, a rekord pótolja.
- Az összehasonlító ábrán nem szerepel az a futás, amelynek nincs érvényes metrikája vagy ellenőrzött predikciója.
- Hiányzó adathalmaz-adat esetén csak az arra épülő ábrák maradnak ki (pl. split CSV nélkül nincs áttekintő ábra), a futás-ábrák továbbra is elkészülnek.

Kilépési kód: 0, ha az `index.md` elkészült (akkor is, ha egyes ábrák kimaradtak); 1, ha a kimeneti mappa nem hozható létre, vagy az index nem írható. A végén a program kiírja a mappát, az elkészült ábrák számát és listáját. Ha egyetlen ábra sem készült, az `index.md` ezt jelzi.
