# Практическая работа №11

## Развёртывание модели классификации изображений на NVIDIA Triton Inference Server

Проект демонстрирует контейнеризацию и развёртывание модели классификации изображений с использованием:

- NVIDIA Triton Inference Server;
- ONNX Runtime backend;
- FastAPI;
- Docker Compose;
- Prometheus;
- Grafana.

## Структура проекта

```text
triton_image_classification_project/
├── api/
│   ├── Dockerfile
│   ├── main.py
│   └── requirements.txt
├── examples/
│   ├── test1.jpg
│   ├── test2.jpg
│   └── test3.jpg
├── grafana/
│   ├── dashboards/
│   │   └── triton.json
│   └── provisioning/
├── model_repository/
│   └── image_classifier/
│       ├── config.pbtxt
│       └── 1/
│           └── model.onnx
├── prometheus/
│   └── prometheus.yml
├── scripts/
│   └── export_keras_to_onnx.py
├── classes.json
├── model_meta.json
├── docker-compose.yml
├── requirements-export.txt
├── test_client.py
└── load_test.py
```

## Экспорт модели в ONNX

Создайте виртуальное окружение:

```bash
python -m venv venv
```

Активируйте окружение.

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Git Bash:

```bash
source venv/Scripts/activate
```

Установите зависимости для экспорта:

```bash
pip install -r requirements-export.txt
```

Запустите экспорт:

```bash
python scripts/export_keras_to_onnx.py
```

После выполнения появится файл:

```text
model_repository/image_classifier/1/model.onnx
```

Также автоматически обновится:

```text
model_repository/image_classifier/config.pbtxt
```

## Запуск контейнеров

```bash
docker compose up -d --build
```

Если нужно посмотреть логи:

```bash
docker compose logs -f
```

Остановить контейнеры:

```bash
docker compose down
```

## Проверка сервисов

Triton HTTP API:

```text
http://localhost:8000/v2/health/ready
```

FastAPI:

```text
http://localhost:8080/docs
```

Prometheus:

```text
http://localhost:9090
```

Grafana:

```text
http://localhost:3000
```

Логин и пароль Grafana по умолчанию:

```text
admin / admin
```

## Проверка предсказания

Через Swagger:

1. Откройте `http://localhost:8080/docs`;
2. выберите endpoint `POST /predict`;
3. загрузите изображение;
4. выполните запрос.

Через Python-клиент:

```bash
python test_client.py examples/test.jpg
```

## Нагрузочный тест

```bash
python load_test.py examples/test.jpg
```

---

# Автор

Ольга Шульга

Магистратура:
«Анализ больших пространственных данных»

---

# Лицензия

Проект создан в учебных целях.

