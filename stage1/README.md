# 1 · Данные, baseline и обычная KD

Запуск из корня после настройки окружения и RUNS_DIR из главного README.

```bash
python run.py --stage 1 --download
```

Флаг --download нужен для публичных архивов BK-SDM preprocessed_11k и COCO val2014. Для готовых данных уберите флаг. В config.json задайте train_csv (CSV UTF-8 со столбцами file_name,text, пути относительно CSV или абсолютные), coco_images и coco_annotations (captions_val2014.json). При разных клонах обеспечьте доступ к файлам изображений всем участникам. Скачивание по умолчанию пишет в data/ первого клона. Не удаляйте data/downloads/laion11k.

- download.py и prepare.py готовят 10 000 пар LAION-Aesthetics и 500 разных объектов COCO с одной подписью на изображение. Манифесты фиксируют выборку, seed и пути.
- GPU 0 генерирует baseline SD 2.1 Base. GPU 1 проводит пилот KD и обучает Tiny с MSE предсказаний из kd.py. Общие циклы находятся в shared/.
- budget.py выбирает число шагов один раз по среднему времени KD после прогрева. До 6 секунд — 3000, до 18 — 1000, иначе целая часть 18000 / время шага при стандартном бюджете. Поле steps в конфиге переопределяет этот выбор. Сборка не требует кода стадий 2 и 3.
- При нехватке памяти уменьшите micro_batch с 8 до 4 или 2 и используйте новое имя --run. Batch должен делиться на micro_batch.

Перед передачей проверьте stage1.done.json, config.json, train.json, coco.json, budget.json, images/baseline/ и training/kd/. Передайте доступ ко всему каталогу эксперимента и исходным данным.
