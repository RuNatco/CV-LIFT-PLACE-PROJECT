# SD 2.1 и обычная дистилляция

[Экспериментальная часть, графики и сравнение изображений](results/README.md)

Задача — измерить выигрыш по времени и памяти при переходе от SD 2.1 Base к BK-SDM-Tiny v2 и изменение качества генерации после дообучения студента.

В kd.py реализована MSE между предсказаниями учителя и студента. Обучение в train.py сочетает её с диффузионной потерей и MSE признаков четырёх совместимых блоков U-Net. Учитель, VAE и текстовый энкодер заморожены.

В итоговой таблице три строки — baseline, tiny_pretrained и kd. Сравните FID, CLIPScore и время генерации. Для отчёта достаточно передать runs/block1/summary_stage1/.

baseline — SD 2.1 Base. tiny_pretrained — исходный опубликованный BK-SDM-Tiny v2, уже обученный авторами обычной дистилляцией, без наших дополнительных шагов. Для него загружается U-Net из той же student_revision, с которой начинается дообучение. VAE, текстовый энкодер, DDIM, подписи COCO и seed одинаковы с дообученными вариантами. Это позволяет измерить изменение качества относительно начального студента.

## Установка и запуск

Скопируйте эту папку целиком на сервер и откройте в ней терминал. Внешние файлы проекта не требуются. Нужна одна NVIDIA GPU с BF16, расчёт на A100 80 ГБ. Пример для Linux, Python 3.11.9+ и драйвера с поддержкой CUDA 12.4.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python run_stage1.py --gpu 0
```

При одной видимой карте можно опустить --gpu. Укажите номер своей карты, если он отличается от примера. Добавьте --plan для просмотра параметров без скачивания. Для короткой проверки добавьте --smoke. Этот режим скачивает настоящие модели и архивы, но использует лишь 8 обучающих пар, 4 подписи COCO, 3 шага обучения и 2 шага DDIM.

## Данные и конфигурация

Скрипт загружает открытые архивы BK-SDM preprocessed_11k и COCO val2014. Модели и метрики требуют доступа к Hugging Face и Torch Hub либо подготовленных кешей. Ориентир по свободному месту с запасом на архивы и чекпойнты — 100 ГБ. Для готовых данных задайте в config.json поля train_csv, coco_images, coco_annotations и добавьте --local-data. CSV должен содержать file_name и text в UTF-8. Пути изображений задаются относительно CSV или абсолютными. Для COCO нужны каталог val2014 и captions_val2014.json.

По умолчанию используются 10 000 пар LAION-Aesthetics, 500 подписей COCO, разрешение 512 × 512, seed 42, batch 32 и 3 000 шагов на вариант. Не меняйте параметры, если планируете объединять результаты с другими экспериментами. Для фиксации конкретных коммитов моделей в config.json доступны teacher_revision, student_revision, clip_revision. Точные версии сохраняются в revisions.json.

## Результаты и восстановление

В runs/block1/results.csv записываются FID, CLIPScore, медианное время на изображение, пиковая память GPU, число параметров U-Net и ускорение относительно SD 2.1 на той же карте. Генерация использует DDIM, 25 шагов и CFG 7.5. Время измеряется при batch 1 после 3 прогревов на 50 генерациях. CLIPScore равен 100 × max(0, средний косинус) для ViT-B/32. FID на 500 примерах даёт предварительную оценку.

В runs/block1/ также находятся logs/, training/, images/, metrics/ и benchmark/. При обрыве повторите исходную команду для продолжения с latest.pt. Для новых параметров укажите новое имя через --run. Короткая проверка использует отдельный каталог block1_smoke.

Если запуск завершён старой версией кода без tiny_pretrained, повторите ту же команду с прежними настройками: готовое обучение и оценки будут использованы повторно, добавится оценка исходного Tiny и обновится summary_stage1. Для неё не создаётся каталог training/tiny_pretrained.

## Источники

[Статья LIFT и PLACE](https://openaccess.thecvf.com/content/CVPR2026/papers/Han_LIFT_and_PLACE_A_Simple_Stable_and_Effective_Knowledge_Distillation_CVPR_2026_paper.pdf) · [Реализация авторов](https://github.com/Hyun-s/LIFT_PLACE/blob/main/BK_SDM_EXP/src/kd_t2i.py) · [BK-SDM](https://github.com/Nota-NetsPresso/BK-SDM) · [SD 2.1 Base](https://huggingface.co/sd2-community/stable-diffusion-2-1-base) · [Tiny v2](https://huggingface.co/nota-ai/bk-sdm-v2-tiny)
