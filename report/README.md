# Сводка результатов

Папка работает самостоятельно. Для обычной сборки достаточно Python 3.11, Pillow и Matplotlib. GPU и веса моделей не используются. Скопируйте сюда три папки summary_stage1, summary_stage2 и summary_stage3 от участников. Их можно также указать абсолютными путями в том же порядке.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install pillow==11.1.0 matplotlib==3.10.0
python run_report.py summary_stage1 summary_stage2 summary_stage3
```

В runs/comparison/report/ появятся results.csv, baselines.csv, report.md, training.png, grid.png, prompts.json и slides.html. Открывайте слайды вместе с PNG. При повторной сборке используйте новую папку через --out.

В таблице шесть моделей: baseline (SD 2.1), tiny_pretrained (исходный BK-SDM-Tiny v2), kd, lift, place и adaptive. Строки SD 2.1 и исходного Tiny взяты из первой сводки. Ускорение каждого студента считается по времени учителя на его карте. Все три пары замеров SD 2.1 и исходного Tiny есть в baselines.csv. Отчёт показывает изменение качества каждого метода относительно исходного Tiny и сравнения методов между собой. Если версии моделей, настройки или выборки различаются, сборка прерывается. Проверьте revisions.json и config.json участников, не смешивайте --smoke и основные запуски.

Для старых сводок без tiny_pretrained сначала повторите запуск каждой стадии обновлённым кодом с прежними настройками. Завершённое обучение не повторяется: добавляется недостающая оценка исходного студента и пересобирается сводка.

## Повторное измерение скорости и памяти

Дополнительно можно использовать одну GPU и полные результаты с весами U-Net. Установите зависимости из requirements.txt. Укажите три пути к папкам запусков, каждая должна содержать training/ и свою summary_stageN/. Пример для Linux и CUDA 12.4

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python run_report.py /path/one/runs/block1 /path/two/runs/block1 /path/three/runs/block1 --rebench --gpu 0 --out runs/single_gpu
```

Для этого режима требуется доступ к SD 2.1 Base и исходному U-Net BK-SDM-Tiny v2 в сохранённых ревизиях. Качество берётся из готовых сводок. Обучение повторно не запускается.

## Сохранённые результаты stage2

В [summary_stage2](summary_stage2/) сохранена готовая сводка основного запуска: SD 2.1, исходный BK-SDM-Tiny v2, LIFT и LIFT + PLACE. Она содержит конфигурацию и ревизии моделей, метрики на 500 парах COCO, замеры скорости и памяти, логи 3000 шагов каждого обучения и по пять примеров изображений. Датасеты, веса и состояния оптимизатора не включены.

Для общего отчёта добавьте `summary_stage1` и `summary_stage3` с совпадающим идентификатором эксперимента и выполните из папки `report`:

```bash
python run_report.py summary_stage1 summary_stage2 summary_stage3
```
