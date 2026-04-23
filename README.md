## FAQ-ассистент с RAG (FAISS) и GigaChat

Пример проекта FAQ-ассистента для сайта: данные FAQ → RAG через FAISS → backend на FastAPI → виджет чата на фронтенде.

За счёт автоматизации ответов на вопросы клиентов через ИИ-Ассистента, среднее время ответ отдела тех поддержки уменьшилось на 25%.

### Структура проекта

- `backend/`
  - `app.py` — FastAPI-сервер, эндпоинт `/chat`, интеграция с GigaChat и поиск по FAISS.
  - `build_index.py` — скрипт построения RAG-индекса из FAQ-данных.
  - `rag_index.py` — функции загрузки индекса и поиска похожих ответов.
- `data/`
  - `faqs.json` — пример данных FAQ (вопрос–ответ).
  - `faiss_index.bin`, `faqs_metadata.npy` — будут созданы скриптом `build_index.py`.
- `frontend/`
  - `index.html` — простая страница с виджетом чата.
- `requirements.txt` — зависимости Python.

### Подготовка окружения

1. Установите Python 3.10+.
2. В корне проекта создайте файл `.env`:

```env
GIGACHAT_API_KEY=ваш_ключ_gigachat
# опционально:
# GIGACHAT_BASE_URL=https://gigachat.devices.sberbank.ru/api/v1
# GIGACHAT_AUTH_URL=https://ngw.devices.sberbank.ru:9443/api/v2/oauth
# GIGACHAT_SCOPE=GIGACHAT_API_PERS
# GIGACHAT_VERIFY_SSL=false
# GIGACHAT_CHAT_MODEL=GigaChat-2
# GIGACHAT_EMBEDDING_MODEL=Embeddings
```

3. Установите зависимости:

```bash
pip install -r requirements.txt
```

### 1. Подготовка данных и построение RAG-индекса (FAISS)

Отредактируйте `data/faqs.json` под свой бизнес (список объектов `{ "question": "...", "answer": "..." }`).

Затем запустите скрипт построения индекса:

```bash
python -m backend.build_index
```

Скрипт:
- посчитает эмбеддинги для текстов `вопрос + ответ` через GigaChat;
- создаст FAISS-индекс `faiss_index.bin`;
- сохранит метаданные вопросов/ответов в `faqs_metadata.npy`.

### 2. Запуск backend-сервера

```bash
uvicorn backend.app:app --reload --host 0.0.0.0 --port 8000
```

Эндпоинты:
- `POST /chat` — основной чат с RAG:
  - вход: JSON `{ "message": "текст вопроса", "top_k": 3 }`;
  - выход: `{ "answer": "...", "context": [ { "question": "...", "answer": "..." }, ... ] }`.
- `GET /health` — проверка статуса.

### 3. Frontend-виджет чата

Файл `frontend/index.html` содержит:
- плавающую кнопку-виджет (`chat-launcher`) в правом нижнем углу;
- всплывающее окно чата с историей сообщений, индикатором печати и отправкой запросов на `http://localhost:8000/chat`.

Чтобы протестировать локально:

1. Убедитесь, что backend запущен на `http://localhost:8000`.
2. Откройте файл `frontend/index.html` в браузере (двойной клик или через локальный web-server).
3. Нажмите на круглую кнопку с иконкой 💬 и задайте вопрос.

### Как это работает (коротко)

1. **Данные FAQ** (`data/faqs.json`) → скрипт `backend/build_index.py` создаёт эмбеддинги и FAISS-индекс.
2. **Запрос пользователя** → backend (`/chat`) получает текст, считает эмбеддинг, ищет ближайшие FAQ в FAISS.
3. **RAG**: найденные FAQ передаются в `system + user` промпт для модели GigaChat.
4. Модель генерирует короткий ответ на русском, используя контекст FAQ, и возвращает его во фронтенд-виджет.


