# steel-defect-project

Магістерська робота: порівняння GAN-архітектур (**Pix2Pix**, **SPADE**, **StyleGAN2-ADA**)
для генерації синтетичних зображень дефектів сталі за маскою сегментації та оцінка того,
чи покращують такі дані якість сегментації дефектів (датасет **Severstal: Steel Defect Detection**).

Дослідницьке питання: яка GAN-архітектура створює найкорисніші синтетичні дані для
сегментації і чи корелює візуальна якість генерації (FID) з реальною користю для
downstream-задачі (mIoU)?

Детальний план — [docs/project_plan_v2.md](docs/project_plan_v2.md), хронологічний журнал
рішень, помилок та результатів — [progress_log.md](progress_log.md).

## Підхід

1. **Датасет.** Severstal: зображення 1600×256 з масками 4 класів дефектів. Спліти
   train/val/test зафіксовані у `data/splits/*.csv`. Test не використовується ні для
   навчання GAN, ні для навчання сегментатора (лише для фінальної оцінки та вибору
   чекпоінтів за FID — це зазначено як обмеження в журналі).
2. **Вимірювальний прилад.** U-Net з енкодером ResNet34 (`segmentation_models_pytorch`),
   однаковий у всіх експериментах.
3. **Генеративні моделі** (маска → зображення, 4-канальна one-hot маска, нативна
   роздільність 1600×256, оверсемплінг рідкісного класу class_2):
   - Pix2Pix — U-Net (6 downsampling-блоків) + PatchGAN 70×70, BCE + L1 (λ=100);
   - SPADE — просторово-адаптивна нормалізація маски на кожному шарі генератора;
   - StyleGAN2-ADA — власна реалізація на чистому PyTorch (генератор з умовою на маску,
     residual-дискримінатор, ADA, lazy R1, EMA).
4. **Синтетичні дані.** Нові маски будуються вставкою дефектів із реальних масок
   (`make_synthetic_masks.py`) лише з **train**-розмітки; кожна GAN генерує сірі (R=G=B) PNG;
   `score_synthetic.py` рахує для кожного зображення узгодженість із маскою (толерантний
   recall базового U-Net), що дозволяє відфільтрувати синтетику.
5. **Експерименти зі змішуванням** (`train_mixed.py`): частка синтетики 25 / 50 / 75 %
   при однаковому бюджеті кроків навчання, контролі (лише реальні дані з тим самим
   перезважуванням class_2) та кілька seed для оцінки шуму.

## Ключові результати

### Класи (Severstal, `scripts/analyze_class_distribution.py`)

| клас | % зображень з дефектами | % площі дефектів |
|---|---|---|
| class_1 | 13,5 % | 2,4 % |
| class_2 | **3,7 %** | **0,5 %** |
| class_3 | 77,3 % | 80,3 % |
| class_4 | 12,0 % | 16,8 % |

Рідкісний клас — **class_2**; саме він обраний ціллю оверсемплінгу. Метрика IoU
рахується на рівні датасету (накопичення tp/fp/fn по всьому test, потім ділення); попередня
версія з усередненням по зображеннях завищувала IoU рідкісних класів (mIoU 0,879 проти 0,634).

### FID (raw, test: 1000 реальних / 5000 згенерованих; class_2: 49 / 245)

| модель | overall | class_2 |
|---|---|---|
| Pix2Pix (100 еп.) | 80,39 | 170,49 |
| SPADE (100 еп.) | 68,13 | 152,11 |
| StyleGAN2-ADA (55 еп.) | **≈ 43–45** | **≈ 107–109** |

Для StyleGAN2-ADA наведено діапазон по сусідніх чекпоінтах (еп. 50: 42,64 / 109,18;
еп. 55: 44,93 / 107,07). Bias-corrected FID не використовується: N < 2048
(розмірності ознак InceptionV3), екстраполяція Chong & Forsyth ненадійна.

### Відповідність масці (U-Net як суддя, mIoU на згенерованих зображеннях)

| | mIoU (fake) | fake/real |
|---|---|---|
| реальні зображення (стеля) | 0,6336 | 1 |
| Pix2Pix | 0,3513 | 0,554 |
| SPADE | 0,3702 | 0,584 |
| StyleGAN2-ADA | 0,3451 | 0,545 |

Найкращий FID (StyleGAN2-ADA) не дає найкращої відповідності масці: кожна модель
найкраща для різних класів (SPADE — class_2/3, Pix2Pix — class_4, StyleGAN2-ADA — class_1).
Для SPADE виявлено артефакти («прожектор» яскравості, кольоровий шум, завищений контраст).

### Сегментація зі змішаними даними (test mIoU, seed 0)

| частка синтетики | Pix2Pix | SPADE | StyleGAN2-ADA |
|---|---|---|---|
| 25 % | 0,611 | 0,622 | 0,616 |
| 50 % | 0,606 | 0,598 | 0,592 |
| 75 % | 0,523 | 0,543 | 0,528 |
| 50 %, відфільтровано за узгодженістю | 0,588 | 0,612 | 0,594 |

Базова лінія (лише реальні, 3 seed): 0,615 / 0,632 / 0,632; контроль (реальні +
перезважування class_2): 0,621 / 0,627. Шум між seed (~0,01–0,02) порівнянний з ефектом:
у поточній конфігурації синтетика **не покращує** mIoU, а при великій частці (75 %)
помітно погіршує, насамперед class_2. Фільтрація допомагає лише SPADE.
Повні числа — у `experiments/matrix/*/results.json` (`src/analysis/collect_results.py`).

## Структура

```
configs/       YAML-конфіги моделей (pix2pix, spade, stylegan2_ada, unet_segmentation)
data/          raw / processed / splits / synthetic (крім splits — не в git)
docker/        Dockerfile та docker-compose (ROCm)
docs/          план проєкту
experiments/   чекпоінти, FID, mask-consistency, матриця запусків (не в git)
scripts/       препроцесинг, аналіз класів, фігури, run_matrix.sh, run_filtered.sh
src/
  datasets/    Severstal-датасет, синтетичні маски, змішаний датасет
  gans/        pix2pix/, spade/, stylegan2_ada/, common/ (генерація, оцінка, losses)
  segmentation/ U-Net, train, train_mixed, evaluate, analyze_errors
  metrics/     FID, метрики сегментації
  analysis/    збір результатів експериментів
  article/     скрипти фігур і аналізу для статті/дипломної
  demo/        Streamlit-демо
progress_log.md  журнал роботи
```

## Середовище

- Ubuntu 24.04, ROCm 7.2 (AMD GPU), PyTorch (ROCm-збірка), Docker-образ
  `rocm/pytorch:rocm7.2.1_ubuntu24.04_py3.12_pytorch_release_2.9.1`;
- `segmentation-models-pytorch`, `albumentations`, `clean-fid`, `pytorch-fid`,
  `mlflow`, `streamlit` (див. [requirements.txt](requirements.txt));
- дані та MLflow-база лежать у `/opt/steel-defect-data` (монтується в контейнер).

## Швидкий старт

```bash
docker compose -f docker/docker-compose.yml build
docker compose -f docker/docker-compose.yml up -d
docker compose -f docker/docker-compose.yml exec ml-dev bash
```

JupyterLab:

```bash
docker compose -f docker/docker-compose.yml exec ml-dev \
    jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root
```

MLflow UI:

```bash
mlflow ui --backend-store-uri sqlite:////opt/steel-defect-data/mlflow/mlflow.db --host 0.0.0.0 --port 5000
```

## Відтворення пайплайну (усередині контейнера, з `/workspace`)

```bash
# 1. Препроцесинг Severstal та спліти
python scripts/preprocess_severstal.py
python scripts/analyze_class_distribution.py

# 2. Базова сегментація та оцінка (виправлений IoU)
python -m src.segmentation.train
python -m src.segmentation.evaluate --checkpoint <шлях до чекпоінта>

# 3. Навчання GAN
python -m src.gans.pix2pix.train
python -m src.gans.spade.train
python -m src.gans.stylegan2_ada.train

# 4. FID
python -m src.gans.pix2pix.compute_fid --checkpoint <generator.pth>
#   аналогічно для spade та stylegan2_ada; mask-consistency: src/gans/common/compare_mask_consistency.py

# 5. Синтетичні дані (з train-масок) та оцінка узгодженості
python -m src.datasets.make_synthetic_masks
python -m src.gans.common.generate_synthetic --gan spade --checkpoint <generator.pth>
python -m src.gans.common.score_synthetic --gan-dirs <каталоги> --unet-checkpoint <unet.pth>

# 6. Матриця експериментів зі змішуванням
bash scripts/run_matrix.sh          # DRY_RUN=1 — лише показати запуски
bash scripts/run_filtered.sh        # варіанти з фільтрацією за узгодженістю

# 7. Фігури та зведення результатів
python -m src.analysis.collect_results
python scripts/plot_chapter3.py
```

Зупинити матрицю коректно: `touch experiments/matrix/STOP` (поточний запуск
завершиться, нові не стартують). Запуск вважається завершеним, якщо існує
`experiments/matrix/<run>/results.json`.

## Відомі обмеження

- Pix2Pix: помірний артефакт «шахівниці» від `ConvTranspose2d` (три спроби виправлення
  відхилено, див. журнал) — може завищувати його FID.
- Вибір чекпоінтів за FID виконувався на test-спліті; по одному запуску навчання на модель.
- U-Net-«суддя» сам слабкий на class_1/class_2, тому значущі лише відношення fake/real.
- Для class_2 у test лише 49 масок — широкі довірчі інтервали.
- Для багатьох експериментів один seed; шум між seed порівнянний з ефектом.
