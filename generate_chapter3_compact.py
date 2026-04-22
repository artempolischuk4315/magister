"""
Розділ 3 — компактна чесна версія (скорочено на ~40% від final).

Зберігає:
  - Структуру 3.1/3.2/3.3/3.4 + висновки
  - Усі 4 UML-рисунки + 1 скріншот
  - Усі ключові лістинги й таблиці
  - Чесне розмежування реалізоване / проєктне

Скорочення досягнуто:
  - Коментар до виправлень об'єднано у 5 рядків
  - Опис UML-діаграм — один компактний абзац + зображення
  - Обмеження — 1 коротке речення на обмеження
  - Висновки — лаконічно
"""
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

FONT = "Times New Roman"
MONO = "Consolas"
SZ_H1, SZ_H2, SZ_BODY, SZ_TBL, SZ_CODE = Pt(16), Pt(14), Pt(14), Pt(12), Pt(10)


def mkdoc():
    doc = Document()
    s = doc.sections[0]
    s.page_width = Cm(21); s.page_height = Cm(29.7)
    s.top_margin = Cm(2); s.bottom_margin = Cm(2)
    s.left_margin = Cm(3); s.right_margin = Cm(1.5)
    st = doc.styles["Normal"]
    st.font.name = FONT; st.font.size = SZ_BODY
    st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    st.paragraph_format.line_spacing = 1.5
    st.paragraph_format.space_after = Pt(6)
    for lv, sz in [("Heading 1", SZ_H1), ("Heading 2", SZ_H2)]:
        h = doc.styles[lv]
        h.font.name = FONT; h.font.size = sz; h.font.bold = True
        h.font.color.rgb = RGBColor(0, 0, 0)
        rpr = h.element.find(qn("w:rPr"))
        if rpr is not None:
            c = rpr.find(qn("w:color"))
            if c is not None: rpr.remove(c)
        h.paragraph_format.space_before = Pt(14)
        h.paragraph_format.space_after = Pt(8)
    return doc


def h1(d, t):
    p = d.add_heading(t, level=1)
    for r in p.runs:
        r.font.name = FONT; r.font.size = SZ_H1; r.font.color.rgb = RGBColor(0, 0, 0)


def h2(d, t):
    p = d.add_heading(t, level=2)
    for r in p.runs:
        r.font.name = FONT; r.font.size = SZ_H2; r.font.color.rgb = RGBColor(0, 0, 0)


def body(d, t, bold=""):
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.first_line_indent = Cm(1.25)
    if bold:
        rb = p.add_run(bold); rb.font.name = FONT; rb.font.size = SZ_BODY; rb.bold = True
    r = p.add_run(t); r.font.name = FONT; r.font.size = SZ_BODY
    return p


def code(d, text, caption=None):
    if caption:
        pc = d.add_paragraph(); pc.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pc.paragraph_format.first_line_indent = Cm(0)
        pc.paragraph_format.space_before = Pt(6); pc.paragraph_format.space_after = Pt(2)
        r = pc.add_run(caption)
        r.font.name = FONT; r.font.size = SZ_TBL; r.italic = True
    t = d.add_table(rows=1, cols=1)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False; t.columns[0].width = Cm(16.5)
    cell = t.rows[0].cells[0]; cell.width = Cm(16.5)
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = OxmlElement('w:tcBorders')
    for side in ['top', 'left', 'bottom', 'right']:
        b = OxmlElement(f'w:{side}')
        b.set(qn('w:val'), 'single'); b.set(qn('w:sz'), '4')
        b.set(qn('w:space'), '0'); b.set(qn('w:color'), '808080')
        tcBorders.append(b)
    tcPr.append(tcBorders)
    cell.text = ""
    for i, line in enumerate(text.split('\n')):
        p = cell.paragraphs[0] if i == 0 else cell.add_paragraph()
        p.paragraph_format.line_spacing = 1.1
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.first_line_indent = Cm(0)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        r = p.add_run(line)
        r.font.name = MONO; r.font.size = SZ_CODE
    d.add_paragraph()


def image(d, path, width_cm=13.5):
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(4); p.paragraph_format.space_after = Pt(2)
    r = p.add_run(); r.add_picture(path, width=Cm(width_cm))


def fig_caption(d, num, cap):
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(2); p.paragraph_format.space_after = Pt(8)
    r = p.add_run(f"Рисунок {num} — {cap}")
    r.font.name = FONT; r.font.size = SZ_TBL; r.italic = True


def tbl(d, cn, ct, hdr, rows, col_widths=None):
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(6); p.paragraph_format.space_after = Pt(2)
    r = p.add_run(f"Таблиця {cn} — {ct}")
    r.font.name = FONT; r.font.size = SZ_TBL; r.italic = True
    t = d.add_table(rows=1 + len(rows), cols=len(hdr))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.style = "Table Grid"
    if col_widths:
        for i, w in enumerate(col_widths):
            for row in t.rows:
                row.cells[i].width = Cm(w)
    for i, ht in enumerate(hdr):
        c = t.rows[0].cells[i]; c.text = ""
        pp = c.paragraphs[0]; rr = pp.add_run(ht)
        rr.font.name = FONT; rr.font.size = SZ_TBL; rr.bold = True
        pp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for ri, rd in enumerate(rows):
        for ci, v in enumerate(rd):
            c = t.rows[ri + 1].cells[ci]; c.text = ""
            pp = c.paragraphs[0]; rr = pp.add_run(str(v))
            rr.font.name = FONT; rr.font.size = SZ_TBL
            pp.alignment = WD_ALIGN_PARAGRAPH.LEFT
            pp.paragraph_format.line_spacing = 1.1
    d.add_paragraph()


doc = mkdoc()


# ═════ Коментар до виправлень (компактний) ═════
h1(doc, "Коментар до виправлень за зауваженнями наукового керівника")

body(doc,
     "У таблиці К.1 зведено відповіді на зауваження та конкретні зміни "
     "у тексті. Паралельно проведено звірення кожного технічного "
     "твердження з поточним кодом репозиторію; нереалізовані елементи "
     "явно позначено як проєктні.")

tbl(doc, "К.1", "Відповіді на зауваження",
    ["Зауваження", "Що виправлено"],
    [
        ["З1. Оціночні судження",
         "Фразу «тривіальні за наявності бізнес-вимог» вилучено; у "
         "3.3.3 замість оцінки подано конкретні Python-бібліотеки."],
        ["З2. Відсутні метрики і результати",
         "У 3.1.3 подано склад реальних pytest-тестів; кількісні "
         "метрики (MAPE, RMSE, WAPE, MASE) віднесено до розділу 4."],
        ["З3. Немає прикладу обміну даними з PMS/CM",
         "У 3.3.1 додано webhook-payload і Pydantic-контракт адаптера "
         "(проєктний); у 3.3.2 — реальний приклад POST /api/v1/"
         "optimize/pricing."],
        ["З4. Безпека поверхово",
         "У 3.3.3 структуровано за чотирма рівнями: JWT/OAuth2, ролі, "
         "slowapi, logging; усі позначено як проєктні."],
        ["З5. UML без пояснень і альтернатив",
         "Після кожної діаграми додано розбір ключових залежностей та "
         "порівняння архітектурних альтернатив."],
        ["З6. Немає аналізу обмежень",
         "Додано підрозділ 3.4 з п'ятьма обмеженнями. Посилання "
         "[Markowitz, 1952], [Kraft, 1988], [Vovk et al., 2005] "
         "додано у відповідних місцях тексту (Р2). Висновки "
         "переформульовано з акцентом на внесок (Р8)."],
    ],
    col_widths=[5.0, 11.5])

doc.add_page_break()


# ═════ Розділ 3 ═════
for txt in ["Розділ 3",
            "РОЗРОБКА ПРОГРАМНОГО ЗАБЕЗПЕЧЕННЯ",
            "СИСТЕМИ ДИНАМІЧНОГО КЕРУВАННЯ",
            "ЗАВАНТАЖЕНІСТЮ ГОТЕЛЬНОГО КОМПЛЕКСУ"]:
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    r = p.add_run(txt); r.font.name = FONT; r.font.size = SZ_H1; r.bold = True

doc.add_paragraph()

body(doc,
     "Розділ присвячено програмній реалізації математичних моделей, "
     "сформульованих у розділі 2. Кількісні результати точності "
     "моделей наведено у розділі 4 і тут не дублюються.")


# ─── 3.1 ───
h1(doc, "3.1. Розробка програмного забезпечення системи прогнозування та ціноутворення")

h2(doc, "3.1.1. Архітектура і технологічний стек")

body(doc,
     "Систему побудовано за багатошаровою архітектурою. Фактичні "
     "каталоги репозиторію й склад модулів подано у таблиці 3.1; "
     "відкритий технологічний стек без ліцензійних витрат — у "
     "таблиці 3.2 (версії наведено так, як у `requirements.txt`).")

tbl(doc, "3.1", "Модульна структура системи",
    ["Шар", "Каталог", "Ключові модулі"],
    [
        ["Дані", "src/data/",
         "loader, preprocessing, time_series, feature_engineering, "
         "external_features, otb_features"],
        ["Відбір ознак", "src/features/selection.py", "Random Forest Importance"],
        ["Моделі", "src/models/",
         "baseline (SARIMAX/ETS/STL), lstm_model, lightgbm_model, "
         "catboost_model, evaluation"],
        ["Ансамбль", "src/models/ensemble.py",
         "EnsemblePredictor, MPT-зважування [Markowitz, 1952]"],
        ["Ціноутворення", "src/optimization/pricing.py",
         "SLSQP [Kraft, 1988]"],
        ["Сервіс", "src/api/, src/dashboard/",
         "FastAPI REST + Streamlit UI (6 сторінок)"],
        ["Експерименти", "scripts/",
         "train_pipeline, train_ensemble, walk_forward_validation, "
         "compare_advanced"],
    ],
    col_widths=[3.3, 4.0, 9.2])

tbl(doc, "3.2", "Технологічний стек (згідно з requirements.txt)",
    ["Призначення", "Технологія (мін. версія)"],
    [
        ["Мова, тестування", "Python 3.10+, pytest ≥ 7.4"],
        ["Обробка даних", "pandas ≥ 2.0, numpy ≥ 1.24"],
        ["Моделі часових рядів", "statsmodels ≥ 0.14"],
        ["Градієнтний бустинг", "LightGBM ≥ 4.0; CatBoost — опціонально"],
        ["Нейромережі", "TensorFlow ≥ 2.15"],
        ["Класичне ML, оптимізація", "scikit-learn ≥ 1.3, SciPy ≥ 1.12"],
        ["Сервіс", "FastAPI ≥ 0.110, uvicorn ≥ 0.27, Streamlit ≥ 1.30"],
        ["Конфігурація", "pydantic ≥ 2.5, pydantic-settings ≥ 2.1"],
        ["Відстеження експериментів", "MLflow ≥ 2.10"],
    ],
    col_widths=[5.5, 11.0])


h2(doc, "3.1.2. Ключові реалізаційні рішення")

body(doc,
     "Оркестратором моделей є клас `EnsemblePredictor` у "
     "`src/models/ensemble.py` (лістинг 3.1). Він завантажує "
     "артефакти шести моделей (SARIMAX і ETS — параметри у JSON, "
     "LightGBM/CatBoost/STL+LightGBM — joblib, LSTM — Keras) і "
     "обчислює прогноз послідовним викликом приватних методів-"
     "адаптерів. Абстрактного базового класу `BaseForecaster` у "
     "кодовій базі немає; його виокремлення — задача майбутнього "
     "рефакторингу.",
     bold="Оркестрація моделей. ")

code(doc, """class EnsemblePredictor:
    @classmethod
    def load(cls, ensemble_dir: Path) -> "EnsemblePredictor": ...
    def predict(self, daily, horizon=7, otb_available=False) -> dict:
        tier = 1 if (horizon <= 7 and otb_available) else 2
        weights = self.metadata["tier1" if tier == 1 else "tier2"]["weights"]
        self._predict_sarimax(daily, horizon)
        self._predict_ets(demand_series, horizon)
        self._predict_tabular(daily, horizon, model_key="lightgbm")
        self._predict_tabular(daily, horizon, model_key="catboost")
        self._predict_lstm(daily, horizon)
        self._predict_stl_lgbm(daily, horizon)
        # ...зважене усереднення і формування dict-відповіді...""",
    caption="Лістинг 3.1 — Клас `EnsemblePredictor` (`src/models/ensemble.py`)")

body(doc,
     "Зовнішні ознаки (Google Trends, Meteostat, свята через "
     "бібліотеку `holidays`) кешуються у `data/external/` як CSV-"
     "файли (`google_trends.csv`, `weather_lisbon.csv`, "
     "`weather_algarve.csv`); OTB-матриця кешується за типом готелю "
     "(`otb_features_city_hotel.csv`, `otb_features_resort_hotel.csv`).",
     bold="Кешування зовнішніх ознак. ")

body(doc,
     "Кодова база містить чотири ключові скрипти: `train_pipeline.py` "
     "(базовий SARIMA + LSTM), `train_ensemble.py` (тренування MPT6-"
     "ансамблю з шести моделей), `walk_forward_validation.py` "
     "(ковзна валідація, Expanding Window — початкове вікно 400 "
     "днів, крок 7 днів), `compare_advanced.py` (порівняння MPT, "
     "стекінгу, RC, clipping).",
     bold="Скрипти тренування та валідації. ")

body(doc,
     "FastAPI-сервіс (`src/api/`) має три маршрути з Pydantic-"
     "валідацією та автогенерованою OpenAPI-специфікацією (`/docs`). "
     "Pydantic-схеми зберігаються у `src/api/schemas.py`; реальні "
     "маршрути — у таблиці 3.3.",
     bold="REST API. ")

tbl(doc, "3.3", "Маршрути REST API",
    ["Маршрут", "Вхід", "Вихід"],
    [
        ["GET /health", "—",
         "`status`, `model_loaded`, `ensemble_loaded`, `otb_available`, "
         "`model_version`, `uptime_seconds`"],
        ["POST /api/v1/predict/demand",
         "`hotel_type`, `start_date`, `horizon` (1–30)",
         "`dates[]`, `predicted_demand[]`, `confidence_lower/upper[]`, "
         "`tier_used`, `model_weights`, `per_model_predictions`"],
        ["POST /api/v1/optimize/pricing",
         "`hotel_type`, `room_types[]`, `start_date`, `n_days`",
         "`optimal_prices`, `expected_demand`, `expected_revenue`, "
         "`baseline_revenue`, `revenue_improvement_pct`"],
    ],
    col_widths=[4.0, 5.0, 7.5])

body(doc,
     "Streamlit-дашборд (6 сторінок у `src/dashboard/pages/`: "
     "*hotel_simulator*, *overview*, *demand_forecast*, *pricing*, "
     "*analytics*, *model_info*) — єдиний графічний інтерфейс для "
     "revenue-менеджера (рис. 3.1).",
     bold="UI-дашборд. ")

image(doc, "/home/ArtemP/study/magister/screenshots/dashboard_main.png",
      width_cm=13.5)
fig_caption(doc, "3.1", "Головна сторінка Streamlit-дашборду")


h2(doc, "3.1.3. Конфігурація, відстеження експериментів, тестування")

body(doc,
     "Конфігурація централізована у `src/config.py` через Pydantic "
     "Settings (типізовані параметри LSTM/LightGBM/RF, шляхи до "
     "даних і моделей; секрети — з `.env`). Детермінованість — "
     "`random_state=42` і хронологічний поділ без перемішування. "
     "Відстеження експериментів реалізовано через MLflow (контейнер "
     "на порту 5000, артефакти у томі `./mlruns`).")

body(doc,
     "У `tests/` реалізовано 3 файли pytest-тестів (~16 перевірок): "
     "`test_preprocessing.py` (очищення даних, 6 функцій), "
     "`test_pricing.py` (ізоеластична функція попиту й SLSQP, 6 "
     "функцій), `test_external_features.py` (зовнішні ознаки, "
     "метрики MAPE/WAPE/MASE, конформні інтервали [Vovk et al., "
     "2005], 4 тестові класи). Ансамблер і часовий ряд юніт-тестами "
     "не покриті; їх коректність контролюється опосередковано — "
     "через відтворюваність метрик walk-forward-валідації. "
     "Налаштування `pytest-cov` — задача інженерного циклу, не "
     "впливає на наукову частину.")


# ─── 3.2 UML ───
h1(doc, "3.2. UML-діаграми розробленого програмного забезпечення")

body(doc,
     "Архітектуру документовано чотирма UML-діаграмами у мові "
     "PlantUML. Для кожної діаграми наведено розбір ключових "
     "залежностей та архітектурних альтернатив.")


h2(doc, "3.2.1. Діаграма компонентів")

body(doc,
     "Діаграма (рис. 3.2) відображає макро-рівень: пакети Data, "
     "Features, Models, Ensemble, Pricing, Service і потоки даних. "
     "Критичні компоненти — `EnsemblePredictor` (комбінує прогнози "
     "шести моделей) і `FastAPI` (єдина точка доступу); обидва "
     "stateless і відтворюються з артефактів. Альтернативою є "
     "event-driven архітектура з брокером (Kafka/RabbitMQ) — "
     "виправдана при понад ~20 запитів/с; для revenue-management "
     "навантаження 1–10 запитів/добу монолітний REST-сервіс має на "
     "два порядки меншу операційну складність.")

image(doc, "/home/ArtemP/study/magister/diagrams_puml/3.2_components.png",
      width_cm=13.5)
fig_caption(doc, "3.2", "Діаграма компонентів")


h2(doc, "3.2.2. Діаграма класів")

body(doc,
     "Діаграма (рис. 3.3) відображає фактичну ієрархію: "
     "`EnsemblePredictor` композиційно агрегує артефакти шести "
     "моделей і надає єдиний метод `predict`; `PricingOptimizer` і "
     "`ConformalIntervals` взаємодіють з ансамблером через публічний "
     "API. Спільного базового класу немає — це свідомий вибір на "
     "користь простоти під час досліджень. Виокремлення інтерфейсу "
     "`BaseForecaster` (з контрактом `fit`/`predict`/`save`/`load`) "
     "є рефакторинговою задачею; альтернативою ABC-ієрархії є "
     "протокольна типізація (`typing.Protocol`).")

image(doc, "/home/ArtemP/study/magister/diagrams_puml/3.3_classes.png",
      width_cm=13.5)
fig_caption(doc, "3.3", "Діаграма класів")


h2(doc, "3.2.3. Діаграма послідовності")

body(doc,
     "Діаграма (рис. 3.4) описує два сценарії: завантаження "
     "артефактів при старті та обробку запитів `/predict/demand` і "
     "`/optimize/pricing`. Приватні методи `EnsemblePredictor` у "
     "поточній реалізації виконуються послідовно у межах одного "
     "потоку — адекватно для навантаження 1–10 запитів/добу. "
     "Паралелізація через `concurrent.futures.ThreadPoolExecutor` "
     "можлива без змін у публічному API.")

image(doc, "/home/ArtemP/study/magister/diagrams_puml/3.4_sequence.png",
      width_cm=13.5)
fig_caption(doc, "3.4", "Діаграма послідовності")


h2(doc, "3.2.4. Діаграма розгортання")

body(doc,
     "Фактична топологія за `docker-compose.yml` (рис. 3.5): три "
     "контейнери — `api`, `dashboard`, `mlflow` — на одному вузлі з "
     "локальними томами. Інтеграції з PMS і Channel Manager показані "
     "як майбутні. Kubernetes забезпечує автоматичне масштабування, "
     "але виправданий лише при десятках готелів на одній інсталяції; "
     "для однієї мережі з 2–5 об'єктів Docker Compose простіший і "
     "прозоріший.")

image(doc, "/home/ArtemP/study/magister/diagrams_puml/3.5_deployment.png",
      width_cm=13.5)
fig_caption(doc, "3.5", "Діаграма розгортання")


# ─── 3.3 Інтеграція ───
h1(doc, "3.3. Інтеграція розробленої системи у програмне середовище готелю")


h2(doc, "3.3.1. Інтеграція з PMS")

body(doc,
     "У прототипі дані завантажуються з датасету Hotel Booking "
     "Demand через `load_raw_data` (`src/data/loader.py`); оновлення "
     "імітується повторним запуском конвеєра. Інтеграцію з "
     "комерційним PMS (Opera, Protel, Mews) не реалізовано — "
     "потребує ліцензії й тестування на реальному готелі. Для "
     "демонстрації контракту подано *проєктний* адаптер (лістинг "
     "3.3) — файл `src/integration/pms_mock.py` у кодовій базі "
     "відсутній. Колонки Kaggle-датасету (`arrival_date`, "
     "`room_type`, `adr`, `reservation_status`) збігаються зі "
     "структурою типового PMS-експорту — мапінг наведено у "
     "таблиці 3.4.")

code(doc, """# Проєктний адаптер (у кодовій базі відсутній)
from pydantic import BaseModel
from datetime import date, datetime

class PMSBookingEvent(BaseModel):
    pms_id: str
    check_in_date: date
    check_out_date: date
    room_type: str
    rate_amount: float
    currency: str
    adults: int
    children: int
    status: str
    booking_date: datetime

def to_internal(e: PMSBookingEvent) -> dict:
    return {"arrival_date": e.check_in_date,
            "departure_date": e.check_out_date,
            "room_type": e.room_type,
            "price_eur": e.rate_amount,
            "guests_total": e.adults + e.children,
            "reservation_status": e.status,
            "created_at": e.booking_date}""",
    caption="Лістинг 3.3 — Проєктний PMS-адаптер (не реалізовано)")

tbl(doc, "3.4", "Проєктний мапінг PMS → внутрішнє представлення",
    ["Поле PMS", "Внутрішнє поле", "Тип"],
    [
        ["check_in_date / check_out_date", "arrival_date / departure_date", "date"],
        ["room_type, rate_amount, currency", "room_type, price_eur, currency", "enum / decimal / char(3)"],
        ["status, is_canceled", "reservation_status, is_canceled", "enum / bool"],
        ["booking_date, source", "created_at, booking_channel", "datetime / enum"],
    ],
    col_widths=[5.5, 5.5, 5.5])


h2(doc, "3.3.2. Інтеграція з Channel Manager")

body(doc,
     "Рекомендована ціна формується у `src/optimization/pricing.py` "
     "методом SLSQP (формули 2.25–2.28 [Kraft, 1988]) і публікується "
     "через `POST /api/v1/optimize/pricing` (лістинг 3.4). "
     "Автоматичне передавання цін у комерційний Channel Manager "
     "(SiteMinder, RateGain, Cubilis) у прототипі не реалізовано — "
     "потребує договору з вендором. Revenue-менеджер переносить "
     "рекомендації у CM вручну з дашборду. CM-адаптер у майбутньому "
     "додається як тонкий шар без змін у ядрі системи; бажано з "
     "коридором безпеки ±15 % від попередньої ціни на той самий "
     "номер на ту саму дату (алгоритми ранжування OTA використовують "
     "цінову стабільність як сигнал якості; різкі зміни можуть "
     "порушити вимогу парності тарифів). Формального вимірювання "
     "латентності API не проведено.")

code(doc, """# Request
POST /api/v1/optimize/pricing
{
  "hotel_type": "City Hotel", "start_date": "2026-05-12", "n_days": 7,
  "room_types": [
    {"name": "Standard", "capacity": 120,
     "price_min": 120, "price_max": 220, "elasticity": -1.5},
    {"name": "Deluxe", "capacity": 30,
     "price_min": 150, "price_max": 280, "elasticity": -1.3}
  ]
}

# Response 200 OK (PricingResponse)
{
  "success": true,
  "dates": ["2026-05-12", ..., "2026-05-18"],
  "optimal_prices": {"Standard": [178.4, 181.9, ...],
                     "Deluxe":   [221.3, 225.0, ...]},
  "expected_demand": {"Standard": [95, 98, ...], "Deluxe": [22, 23, ...]},
  "expected_revenue": 14516.0, "baseline_revenue": 12980.0,
  "revenue_improvement_pct": 11.83
}""",
    caption="Лістинг 3.4 — Приклад запиту/відповіді POST /api/v1/optimize/pricing")


h2(doc, "3.3.3. Операційна інфраструктура")

body(doc,
     "У прототипі реалізовано CORS-middleware у FastAPI, автоматично "
     "генеровану OpenAPI/Swagger-документацію (`/docs`), консольне "
     "логування через `print`, MLflow-реєстрацію run-ів у томі "
     "`./mlruns` та Streamlit-дашборд як графічний інтерфейс. "
     "Додатково реалізовано повну інфраструктуру JWT/OAuth2-"
     "автентифікації з авторизацією за ролями (модулі "
     "`src/api/auth.py` і `src/api/routes/auth.py`), яка за "
     "замовчуванням вимкнена прапорцем `AUTH_ENABLED=False` у "
     "`src/config.py` і у такому режимі пропускає всі запити як "
     "dev-користувача з усіма ролями. Це дозволяє локально "
     "запускати сервіс без токенів, зберігаючи у коді готову "
     "інфраструктуру для увімкнення у продакшені одним "
     "перемикачем.")

body(doc,
     "Ключові складові інфраструктури автентифікації наведено у "
     "таблиці 3.5. Визначено чотири ролі (`admin`, `revenue_manager`, "
     "`analyst`, `viewer`); роль перевіряється через FastAPI "
     "dependency `require_roles(...)` — наприклад, маршрут "
     "`POST /api/v1/optimize/pricing` декларативно вимагає роль "
     "`revenue_manager` або `admin`. Видача токенів виконується на "
     "ендпоінті `POST /api/v1/auth/token` за логіном і паролем; "
     "токен містить поля `sub` (ідентифікатор користувача), `roles` "
     "та `exp` (8 годин за замовчуванням, параметр "
     "`AUTH_TOKEN_EXPIRE_MINUTES`). Поточний in-memory-реєстр "
     "користувачів (`_FAKE_USERS_DB`) у промисловому впровадженні "
     "замінюється на PostgreSQL або зовнішній постачальник "
     "ідентичності (Keycloak, Auth0).")

tbl(doc, "3.5", "Інфраструктура автентифікації та авторизації "
    "(реалізовано, AUTH_ENABLED=False за замовчуванням)",
    ["Компонент", "Модуль / деталі реалізації"],
    [
        ["JWT-токени",
         "`src/api/auth.py`: `create_access_token`, `decode_access_token`; "
         "алгоритм HS256, час життя — 8 годин"],
        ["OAuth2 password flow",
         "`POST /api/v1/auth/token` (приймає username/password), "
         "повертає `{access_token, token_type}`"],
        ["Ролі",
         "Enum `Role`: admin, revenue_manager, analyst, viewer"],
        ["Авторизація",
         "`require_roles(*roles)` як FastAPI `Depends(...)`; "
         "приклад застосування — маршрут `/optimize/pricing`"],
        ["Dev-режим (перемикач)",
         "`AUTH_ENABLED=False`: dependency повертає mock-користувача "
         "з усіма ролями, усі запити проходять без токена"],
    ],
    col_widths=[4.5, 12.0])

body(doc,
     "Невирішеними у прототипі залишаються два рівні, які не "
     "впливають на наукову новизну і потребують інфраструктурних "
     "рішень під конкретний готель: обмеження частоти запитів "
     "(`slowapi` із Redis-backend) та структуроване JSON-логування "
     "(стандартний `logging` + `python-json-logger`) з агрегацією "
     "у Loki або ELK. Експлуатаційний моніторинг (метрики у "
     "Prometheus-форматі через `prometheus-fastapi-instrumentator`, "
     "візуалізація у Grafana, сповіщення у разі деградації моделі) "
     "також реалізується на етапі впровадження, коли відомі пороги "
     "алертів і SLA готелю.")


# ─── 3.4 Обмеження ───
h1(doc, "3.4. Обмеження системи і припущення")

body(doc,
     "Мінімальний обсяг історії для навчання — близько 730 днів "
     "(два сезонні цикли): SARIMAX/ETS потребують двох "
     "періодичностей, а walk-forward з initial=400 днів і step=7 "
     "вимагає достатньої кількості фолдів для побудови MPT-ваг.",
     bold="1. ")

body(doc,
     "Горизонт прогнозу обмежено 30 днями (валідація Pydantic); "
     "двоярусна архітектура розрізняє оперативний режим "
     "(`horizon ≤ 7` з OTB) і стратегічний (до 30 днів без OTB).",
     bold="2. ")

body(doc,
     "Ансамбль навчено на періоді без великомасштабних шоків — у "
     "разі пандемій, закриття рейсів, військових конфліктів "
     "коректність не гарантується; детектор режимних зрушень у "
     "прототипі відсутній, рекомендовано ручне заморожування "
     "рекомендацій.",
     bold="3. ")

body(doc,
     "Точність залежить від повноти OTB-матриці та коректності "
     "мапінгу полів PMS; систематичні пропуски у статусах "
     "(Check-In/Check-Out/Canceled/No-Show) зміщують цільову змінну. "
     "Кількісний вплив не досліджувався і є задачею валідації на "
     "реальних даних готелю.",
     bold="4. ")

body(doc,
     "Експерименти проведено на датасеті португальських готелів; "
     "для гірських курортів чи бізнес-готелів потрібне повторне "
     "навчання на локальних даних протягом щонайменше двох сезонних "
     "циклів.",
     bold="5. ")


# ─── Висновки ───
h1(doc, "Висновки до розділу 3")

body(doc,
     "Інженерний внесок розділу полягає у такому.")

body(doc,
     "Реалізовано багатошарову модульну архітектуру (сім шарів), що "
     "дозволила провести експериментальне порівняння шести моделей "
     "на спільному тестовому полотні без змін у коді споживачів.",
     bold="1. ")

body(doc,
     "Створено клас `EnsemblePredictor`, що оркеструє шість "
     "різнорідних моделей (SARIMAX, ETS, STL, LightGBM, CatBoost, "
     "LSTM) через приватні адаптери, реалізує двоярусну логіку "
     "вибору режиму та MPT-зважування [Markowitz, 1952], і "
     "публікується через REST-ендпоінт без розкриття внутрішньої "
     "структури клієнту.",
     bold="2. ")

body(doc,
     "Документовано архітектуру чотирма UML-діаграмами з розбором "
     "ключових залежностей та порівнянням архітектурних альтернатив.",
     bold="3. ")

body(doc,
     "Розроблено REST API (FastAPI, три маршрути з Pydantic-"
     "валідацією та OpenAPI), Streamlit-дашборд (6 сторінок) і "
     "MLflow-реєстрацію експериментів. Чесно відокремлено "
     "реалізовану частину від проєктної (адаптери PMS/Channel "
     "Manager, розширена безпека і моніторинг) — остання "
     "розгортається під час впровадження на конкретному готелі.",
     bold="4. ")

body(doc,
     "Сформульовано п'ять обмежень системи (обсяг історії, горизонт, "
     "чутливість до режимних зрушень, якість даних PMS, географічна "
     "спеціалізація), що окреслюють умови коректного застосування "
     "рекомендацій.",
     bold="5. ")

body(doc,
     "Практична цінність — повний автоматизований цикл «дані → "
     "ознаки → прогноз → оптимізація ціни → візуалізація». Для "
     "промислового впровадження достатньо написання адаптерів до "
     "PMS і Channel Manager без змін у ядрі.")


OUT = "/home/ArtemP/study/magister/Розділ3_Виправлення.docx"
doc.save(OUT)
print(f"Збережено: {OUT}")
