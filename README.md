# Local fine-tuning: Stack Overflow technology classifier

Учебный проект по подготовке датасета и локальному LoRA-файнтюну модели для классификации технологий в вопросах Stack Overflow.

## Задача

Модель получает вопрос разработчика и возвращает ровно один JSON-ответ:

```json
{"category":"python"}
```

Допустимые категории: `python`, `javascript`, `java`, `csharp`, `sql`.

## Содержимое

- `outputs/train.jsonl` — 48 подготовленных train-примеров;
- `outputs/eval.jsonl` — 12 отложенных eval-примеров;
- `scripts/validate_dataset.py` — проверка JSONL и структуры сообщений;
- `outputs/baseline_report.md` — результаты baseline локальных моделей;
- `outputs/evaluation_criteria.md` — метрики и протокол сравнения;
- `scripts/train_lora.py` — безопасный клиент подготовки/запуска MLX-LM LoRA.

Все примеры получены из публичных вопросов Stack Overflow. Связь каждого примера с источником и лицензией сохранена в `outputs/source_manifest.jsonl`.

## Проверка данных

```bash
python3 scripts/validate_dataset.py outputs/train.jsonl outputs/eval.jsonl
```

## Подготовка локального LoRA

```bash
python3 scripts/train_lora.py
```

Команда выше выполняет только dry-run. Для реального обучения потребуются MLX-LM и локально доступная совместимая Qwen-модель; запуск обучения выполняется только с флагом `--run`.
