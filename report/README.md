# Сводка результатов

Папка работает самостоятельно. Для обычной сборки достаточно Python 3.11, Pillow и Matplotlib. GPU и веса моделей не используются. Скопируйте сюда три папки summary_stage1, summary_stage2 и summary_stage3 от участников. Их можно также указать абсолютными путями в том же порядке.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install pillow==11.1.0 matplotlib==3.10.0
python run_report.py summary_stage1 summary_stage2 summary_stage3
```

В runs/comparison/report/ появятся results.csv, baselines.csv, report.md, training.png, grid.png, prompts.json и slides.html. Открывайте слайды вместе с PNG. При повторной сборке используйте новую папку через --out.

В таблице пять моделей. Основная строка SD 2.1 взята из первой сводки. Ускорение каждого студента считается по времени учителя на его карте. Все три замера учителя есть в baselines.csv. Если версии моделей, настройки или выборки различаются, сборка прерывается. Проверьте revisions.json и config.json участников, не смешивайте --smoke и основные запуски.

## Повторное измерение скорости и памяти

Дополнительно можно использовать одну GPU и полные результаты с весами U-Net. Установите зависимости из requirements.txt. Укажите три пути к папкам запусков, каждая должна содержать training/ и свою summary_stageN/. Пример для Linux и CUDA 12.4

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python run_report.py /path/one/runs/block1 /path/two/runs/block1 /path/three/runs/block1 --rebench --gpu 0 --out runs/single_gpu
```

Для этого режима требуется доступ к SD 2.1 Base в той же ревизии. Качество берётся из готовых сводок. Обучение повторно не запускается.
