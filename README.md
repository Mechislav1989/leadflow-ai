# LeadFlow AI

Автоматичний пошук B2B-лідів для тестового завдання Robomate.
Ніша: невеликі інтернет-магазини на **Shopify/WooCommerce (UA/PL)**,
яким можна запропонувати автоматизацію обробки замовлень або впровадження CRM.

Система **без ручного втручання** шукає сайти в пошуку (кілька запитів
під ICP), збирає публічні сигнали, кваліфікує через LLM, пише чернетку
персонального листа, **незалежно верифікує** результат і вивантажує лідів
в Airtable (або локальний JSONL).

## Як це працює (без ручного втручання)

```mermaid
flowchart LR
    S["DuckDuckGo / Serper пошук
(5 запитів під ICP, UA/PL)"] --> D
    B["seed-файл
(bootstrap, опціональний)"] --> D["Discovery
дедуп доменів"]
    D --> E["Enrichment
robots.txt, /products.json,
платформа, каталог, контакти,
публічний e-mail"]
    E --> Q["Qualification
LLM (JSON mode) / heuristic"]
    Q --> V["Verification
hard/soft правила,
перевірка evidence"]
    V --> S2[("Storage
SQLite / PostgreSQL")]
    V --> O["Outreach
чернетка листа: LLM / template"]
    O --> C[("CRM: Airtable / JSONL")]
```

- **Discovery** — пошук увімкнений за замовчуванням: 5 запитів під нішу
  (UA/PL, налаштовуються через `DISCOVERY_SEARCH_QUERIES`), rate-limit
  між запитами, дедуп за доменом, результати запитів перемішуються
  round-robin. Відомі домени та домени в cooldown виключаються ДО
  застосування ліміту (пошук виконується із запасом `limit×3`), домени з
  негативним результатом не повертаються `DISCOVERY_COOLDOWN_DAYS` днів.
  Бекенди: безкоштовний DuckDuckGo-HTML (за замовчуванням; із серверних
  IP часто капча/таймаут — тоді пайплайн прозоро перемикається на seeds)
  або [Serper.dev](https://serper.dev) (справжній Google API із
  безкоштовним лімітом — для серверних запусків:
  `DISCOVERY_SEARCH_PROVIDER=serper` + `SERPER_API_KEY`). Seed-файл
  лишається детермінованим bootstrap для офлайн-демо і страховкою на
  випадок недоступності пошуку; порожня відповідь запиту логується явно
  (`search_no_results`).
- **Enrichment** — паралельно (`asyncio.gather` + семафор), із
  дотриманням robots.txt (per-origin кеш), стримінговим лімітом розміру
  сторінки та UTF-8 фолбеком для невідомого charset. Сторінки контактів
  і «про нас» шукаються за **якорями головної** (href із `contact` /
  `kontakt` / `контакт` і `about` / `o-nas` / `про-нас` — у Shopify це
  `/pages/contact` і `/pages/about`), а не перебором шляхів — тому
  контакт більше не «губиться». Зі сторінки контактів і головної
  витягується **публічний e-mail** (`mailto:`; пріоритет — рольові
  адреси на кшталт `info@`/`sales@`); він потрапляє в ліда і в CRM.
  Для Shopify розмір каталогу береться з публічного
  `/products.json?limit=250` (обрізаний за лімітом байтів JSON дає
  нижню межу підрахунком `handle`), а не підрахунком посилань.
- **Qualification** — `LLMQualifier` (JSON-mode, temperature=0, повтор
  при невалідній відповіді, нормалізація «косметичних» порушень схеми —
  надто довгі цитати обрізаються, а не ламають виклик) або
  детермінований `HeuristicQualifier`. Якщо обрано
  `LLM_PROVIDER=openrouter`, а ключа немає — застосунок не падає:
  warning у логах і автоматичний перехід на heuristic (менш точно,
  але прогін продовжує працювати).
- **Verification** — hard-правила: qualified без evidence або без ознак
  магазину (платформа / e-commerce DOM-маркери / каталог) — rejected;
  soft: посилання на сторінку поза `fetched_urls` (після нормалізації
  scheme/www/query) і вигадана цитата — needs_review.
- **Outreach (AI-крок)** — для кожного ліда, що йде в CRM, генерується
  персональний лист; за недоступного LLM спрацьовує детермінований
  шаблон (`FallbackOutreachWriter`) — пуш у CRM не блокується. У лист
  потрапляють лише перевірювані факти, без внутрішнього score, і
  **лише дві можливості продукту** (замовлення в одному місці та
  автоматичні повідомлення клієнтам) — LLM-листи більше не вигадують
  фічі. Листи — лише чернетки: ніхто і нічого не надсилає автоматично.
- **CRM-outbox** — лід спочатку зберігається в БД, потім пушиться в CRM;
  збій пуша не втрачає ліда, а відкладає доставку до наступного прогону.

## Демо-прогін (реальні сайти, режим без ключів)

`python -m src run --limit 13` → [результат](docs/demo/run-result.json)

| Показник | Значення |
|---|---|
| кандидатів / збагачено | 13 / 13 |
| qualified (пішли в CRM з AI-листом) | 7 |
| not_qualified (збережені в БД) | 5 |
| rejected верифікацією | 1 — `rbtnk.com`: «Company name is empty» (hard rule) |
| помилок | 0 |
| час | ~25 с роботи пайплайна (+75 с таймаутів пошуку, див. нижче) |

Повторний прогін показує ідемпотентність: **12 з 13 доменів —
дублікати, пропущені ДО enrichment** (жодного HTTP-запиту й LLM-виклику);
заново збагачується лише rejected-домен.

Повний лог прогону — [docs/demo/run-stderr.log](docs/demo/run-stderr.log),
вивантажені ліди (з чернетками листів) —
[docs/demo/leads.jsonl](docs/demo/leads.jsonl).

> Примітка: в мережі, де знімалися артефакти, DuckDuckGo недоступний —
> у логу видно, як кожен пошуковий запит падає з таймаутом, а пайплайн
> прозоро перемикається на seed-фолбек (саме так це й задумано). У
> звичайній мережі пошук — основне джерело кандидатів.

## Швидкий старт (демо без секретів)

```bash
pip install -e ".[dev]"          # або просто: pip install -e .
python -m src run --limit 13    # SQLite + JSONL + heuristic-оцінка
```

Жодних ключів не потрібно: без `OPENROUTER_API_KEY` працює
heuristic-провайдер, без Airtable-ключів ліди пишуться у
`data/leads.jsonl`.

Інші команди:

```bash
python -m src leads --limit 20  # останні ліди з БД (JSON)
python -m src init-db           # створити таблиці окремо
python -m src run --dry-run     # без запису в БД/CRM
python -m src redeliver-crm     # перенести qualified-ліди в поточний CRM
```

## «Справжні» режими (через env / .env)

Скопіюйте `.env.example` → `.env` і заповніть потрібне:

| Що ввімкнути | Змінні |
|---|---|
| LLM-кваліфікація + LLM-листи через [OpenRouter](https://openrouter.ai) | `LLM_PROVIDER=openrouter`, `OPENROUTER_API_KEY` ([ключі](https://openrouter.ai/keys)), `LLM_MODEL=openai/gpt-4o-mini` (формат `vendor/model`; `OPENROUTER_BASE_URL` — інший OpenAI-сумісний endpoint, `LLM_JSON_MODE=false` — для моделей без json-mode). **Без ключа не падає**: warning у логах + автоматичний heuristic-фолбек |
| Airtable замість JSONL | `AIRTABLE_API_KEY`, `AIRTABLE_BASE_ID`, `AIRTABLE_TABLE` |
| PostgreSQL замість SQLite | `DATABASE_URL=postgresql+asyncpg://…` або `docker compose up --build` |
| Свої пошукові запити | `DISCOVERY_SEARCH_QUERIES` (JSON-масив або `запит1\|запит2`) |
| Пошук через Serper API (серверні IP, де DDG віддає капчу) | `DISCOVERY_SEARCH_PROVIDER=serper`, `SERPER_API_KEY` ([serper.dev](https://serper.dev), безкоштовний ліміт) |
| Cooldown невдалих доменів | `DISCOVERY_COOLDOWN_DAYS=7` — скільки днів не повертати rejected/not_qualified/unreachable домени |
| Повідомлення про прогони у Slack | `SLACK_WEBHOOK_URL` — застосунок сам постить зведення прогону (кваліфіковані ліди + шлях до звіту). **Лише одна сторона**: якщо повідомляє n8n — лишіть порожнім |
| Вимкнути пошук (лише seeds) | `DISCOVERY_SEARCH=false` |
| Паралельність кандидатів | `PIPELINE_CONCURRENCY=3` |
| Автозапуск за розкладом | `SCHEDULER_ENABLED=true`, `PIPELINE_CRON` — **5-польний crontab у UTC**: `0 6 * * *` (щодня о 06:00 UTC), `0 */3 * * *` (кожні 3 години), `30 9 * * 1-5` (будні о 09:30 UTC). Некоректне значення (наприклад, `0 */3`) відхиляється на старті з чіткою помилкою, а не падінням десь усередині lifespan |

### Retry-політика: exponential backoff + full jitter

Усі мережеві клієнти (сторінки при enrichment, DuckDuckGo, LLM-виклики
OpenRouter, Airtable) ретраять transient-збої (429 / 5xx / таймаути) через
один спільний шар `src/resilience.py`: експоненційний backoff із повним
jitter (`uniform(0, min(max, initial*2^n))`), лише transient-помилки,
вбудований retry openai SDK вимкнено — політика живе в одному місці.
Параметри: `HTTP_RETRY_ATTEMPTS=3`, `HTTP_RETRY_INITIAL_WAIT=1.0`,
`HTTP_RETRY_MAX_WAIT=10.0`.

### API-режим

```bash
uvicorn src.api.main:app --port 8000
curl -X POST localhost:8000/pipeline/run -H 'Content-Type: application/json' -d '{"limit": 10}'
curl 'localhost:8000/leads?status=passed&limit=20'
curl localhost:8000/health
```

`POST /pipeline/run` синхронний (типовий прогін — десятки секунд);
конкурентний запуск безпечний: поки йде прогін, другий виклик отримує
**409**, вбудований scheduler пропускає тік. Відповідь містить
`outcomes` (що сталося з кожним доменом) і `report_path` — див.
[Звіти про прогони](#звіти-про-прогони-й-повідомлення).

## Звіти про прогони й повідомлення

Кожен прогін — незалежно від тригера (CLI, HTTP, cron, n8n) — залишає
артефакт:

- **JSON-звіт**: `REPORTS_DIR/<run_id>.json` (default
  `data/reports/`, у docker — `./data/reports/` на хості). Атомарний
  запис (tmp + rename); збій диска не роняє прогін.
- **`outcomes`** у відповіді API та у звіті: по кожному домену —
  платформа, score, статус верифікації, qualified, публічний e-mail,
  `crm_record_id` (Airtable `rec…`) і помилка, якщо була. Сюди ж
  потрапляють outbox-ределівери того ж прогону.
- **Slack** (опційно): `SLACK_WEBHOOK_URL` — застосунок сам постить
  зведення з підсумками та шляхом до звіту. Якщо повідомляє n8n-workflow
  (він формує таке саме повідомлення з відповіді API) — лишіть змінну
  порожньою, щоб не було дублікатів.

Приклад повідомлення:

```
LeadFlow run 31dc8379a7ec (openrouter:openai/gpt-4o-mini → airtable) in 6.1s
Candidates: 29 | duplicates: 0 | enriched: 28
Qualified: 7 | needs review: 18 | not qualified: 3 | rejected: 1
Pushed to CRM: 7 | outbox retried: 0 | errors: 0

Qualified leads:
• hrushenka.com — 60/100 → recA1b2C3
• rosabella.ua — 60/100 → recD4e5F6

Full report: data/reports/31dc8379a7ec.json
```

### Перенесення лідів після зміни CRM-бекенда

Qualified-ліди, доставлені в попередній бекенд (наприклад, у локальний
JSONL до увімкнення Airtable), мають «чужі» маркери доставки, і outbox
їх більше не чіпає. Одна команда переносить їх у поточний бекенд
(повторно використовує збережені чернетки, без нових LLM-викликів):

```bash
docker compose exec app python -m src redeliver-crm
# локально: python -m src redeliver-crm
```

Скидаються лише маркери `local-…`/`legacy-…` у qualified-лідів;
реальні Airtable-id (`rec…`) не чіпаються — дублікатів в Airtable не буде.

## Запуск через Docker Compose

### 1. Лише пайплайн (PostgreSQL + API)

```bash
cp .env.example .env    # за потреби заповніть ключі
docker compose up --build
```

Підіймаються два сервіси:

- **db** — PostgreSQL 16 (volume `pgdata`);
- **app** — LeadFlow API на http://localhost:8000 із вбудованим
  APScheduler-розкладом (`PIPELINE_CRON`, UTC).

Перевірка: `curl localhost:8000/health` → `{"status":"ok"}`.
Ручний прогін: `curl -X POST localhost:8000/pipeline/run -H
'Content-Type: application/json' -d '{"limit": 10}'`.

### 2. Разом з n8n

```bash
docker compose -f docker-compose.yml -f docker-compose.n8n.yml --profile n8n up --build
```

Додається третій сервіс — **n8n** (UI: http://localhost:5678). Ядро
LeadFlow від n8n не залежить: без нього все працює (CLI, HTTP API,
вбудований APScheduler).

Налаштування workflow:

1. Відкрийте n8n UI → **Workflows → Import from File** →
   `n8n/leadflow-workflow.json`.
2. У вузлах `Notify Success` / `Notify Problem` замініть URL на свій
   Slack Incoming Webhook (або будь-який інший endpoint). Якщо n8n
   запущено зі змінною `LEADFLOW_WEBHOOK_URL`, URL підставиться сам:
   `={{ $env.LEADFLOW_WEBHOOK_URL }}`.
3. Натисніть **Activate** — workflow буде спрацьовувати за розкладом.

Workflow демонструє:

- **Schedule Trigger** — розклад (cron, UTC);
- **HTTP Request** — виклик `POST http://app:8000/pipeline/run` із
  таймаутом 5 хв (прогін на ~100 кандидатів триває хвилини, не секунди);
- **IF-галуження** — успішний прогін vs помилка/409;
- **onError: continue** — 409 «pipeline busy» не валить workflow, а
  йде у гілку повідомлення;
- **вебхук-повідомлення** — повний підсумок прогону з відповіді API:
  лічильники, список qualified-лідів з їхніми record-id та шлях до
  JSON-звіту (`outcomes` + `report_path`) — видно «де
  результат».

Чому ядро не в n8n: логіку верифікації, outbox і ретраїв із jitter
зручно типізувати, тестувати й ревʼюїти саме в Python; n8n
лишається тонким шаром оркестрації поверх HTTP-контракту.

> Два розклади: якщо розклад задає n8n, вимкніть вбудований scheduler —
> `SCHEDULER_ENABLED=false` у `.env` (інакше можливий подвійний прогін
> о 06:00 — він безпечний: другий виклик отримає 409, але зайвий виклик
> краще прибрати).

## Архітектура

- **Discovery** — мультизапитний DuckDuckGo-пошук + seed-bootstrap,
  дедуп за доменом, трасування запиту (`source_query`), retry на
  transient-помилки.
- **Enrichment** — httpx (стримінг, ліміт байт) + BeautifulSoup,
  robots.txt, пошук сторінок за якорями головної, детектори
  платформи/чат-віджетів/e-commerce сигналів, реальний розмір каталогу
  Shopify, retry на transient-помилки (backoff+jitter).
- **Qualification** — `LLMQualifier` (JSON-mode, ізоляція недовіреного
  тексту в промпті) або `HeuristicQualifier`. Один Protocol.
- **Verification** — 4 hard + 4 soft правила + дублікат: LLM не може
  «продати» ліда без evidence, а блог — «продати» як магазин.
- **Outreach** — `LLMOutreachWriter` / `TemplateOutreachWriter`
  (один LLM-компонент на скоринг і листи).
- **Storage** — SQLAlchemy 2.x async, unique за domain,
  `ON CONFLICT DO NOTHING`, outbox-колонки доставки в CRM.
- **CRM** — Airtable (pyairtable, retry на 429/5xx з backoff+jitter)
  або JSONL-фолбек.
- **Звіти й повідомлення** — JSON-артефакт кожного прогону
  (`data/reports/<run_id>.json`), `outcomes` в API-відповіді, опційний
  Slack.

Повна схема даних і контракти: [docs/contracts.md](docs/contracts.md),
діаграма і потік: [docs/architecture.md](docs/architecture.md).

## Схема таблиці Airtable «Leads»

| Поле | Тип | Джерело |
|---|---|---|
| Company | Single line text | name або domain |
| Domain | Single line text | домен |
| Website | URL | сайт |
| Platform | Single select | shopify / woocommerce / custom / unknown |
| Score | Number | 0–100 |
| Reason | Single line text | перша причина |
| Status | Single select | passed / needs_review / rejected |
| Evidence | Long text | claims через « \| » |
| Missing Info | Long text | що не вдалося визначити |
| Source Query | Single line text | пошуковий запит, що знайшов сайт |
| Contact Email | Email | публічний рольовий e-mail зі сторінки контактів |
| Draft By | Single line text | `llm:<model>` / `template` |
| Outreach Subject | Single line text | тема листа |
| Outreach Body | Long text | чернетка листа |

## Якість

- **281 тест**, `pytest -q` — зелені; покриття `src` — ~94%
  (правила верифікації, евристика, seeds, parsers — 100%; migration
  і attempts-store покриті інтеграційно; звіти/повідомлення/redelivery —
  окремі модулі з тестами).
- `ruff check` + `ruff format` — чисто.
- `mypy --strict` — 62 файли без помилок.
- QA-звіт: [docs/qa-report.md](docs/qa-report.md).

```bash
python -m pytest -q --cov=src
python -m ruff check . && python -m ruff format --check .
python -m mypy   # strict, конфіг у pyproject.toml
```

## Структура репозиторію

```
src/
├── contracts.py        # моделі + Protocols (єдине джерело правди)
├── config.py           # env-налаштування (pydantic-settings)
├── runtime.py          # збірка залежностей (CLI і API)
├── discovery/          # мультизапитний DDG-пошук + seeds
├── enrichment/         # httpx-стримінг, robots.txt, детектори
├── qualification/      # LLM + heuristic, промпт з ізоляцією
├── outreach/           # AI-листи: LLM + template
├── verification/       # hard/soft правила (fetched_urls, цитати)
├── storage/            # SQLAlchemy async + outbox
├── crm/                # Airtable + JSONL фолбек
├── pipeline/           # orchestrator (lock, outbox, паралельність),
│                       # factory, звіти (report), повідомлення (notify)
├── api/                # FastAPI
├── scheduler.py        # APScheduler
└── __main__.py         # CLI (run | leads | init-db | redeliver-crm)
tests/                  # 281 тест + фікстури
n8n/                    # опціональний workflow + інструкція
```

## Обмеження демо-режиму

- Heuristic-оцінка грубіша за LLM: вона дивиться лише на сигнали
  збагачення — чесно відображено в `qualifier`-полі RunResult. Для LLM
  використовуйте `LLM_PROVIDER=openrouter` (чернетки листів також
  стануть LLM-генерованими); якщо ключ не заданий — warning у логах і
  автоматичний відкат на heuristic.
- DuckDuckGo HTML-пошук крихкий і з серверних IP часто блокується
  (капча/таймаут) — тому резервний селектор, кілька запитів,
  seed-фолбек і **опціональний Serper API**
  (`DISCOVERY_SEARCH_PROVIDER=serper` + `SERPER_API_KEY`) для
  серверних запусків.
- E-mail витягується лише з публічних `mailto:`-посилань (пріоритет —
  рольові адреси на кшталт `info@`/`sales@`); пошук персональних
  контактів — усвідомлений non-goal (приватність). Листи-чернетки
  нікуди не надсилаються автоматично.
- `docker compose up` розрахований на PostgreSQL-режим; локально записи
  перевірялися на SQLite (одна й та сама схема через SQLAlchemy).
- Доставка в CRM — at-least-once: якщо push вдався, а фіксація
  `crm_record_id` впала, наступний прогін може створити дубль запису.
