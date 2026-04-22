"""
Розділ 3 магістерської дисертації — повна чесна версія.

Усі твердження про код перевірено безпосередньо у
/home/ArtemP/study/magister/hotel-dynamic-management/ станом на 2026-04-22.
Для кожного нереалізованого у прототипі елемента явно зазначено статус.

Генерує файл:
  /home/ArtemP/study/magister/Розділ3_Виправлення.docx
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
        h.paragraph_format.space_before = Pt(18)
        h.paragraph_format.space_after = Pt(12)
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
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.first_line_indent = Cm(1.25)
    if bold:
        rb = p.add_run(bold); rb.font.name = FONT; rb.font.size = SZ_BODY; rb.bold = True
    r = p.add_run(t); r.font.name = FONT; r.font.size = SZ_BODY
    return p


def bullet(d, t):
    p = d.add_paragraph(style="List Bullet"); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(3)
    r = p.add_run(t); r.font.name = FONT; r.font.size = SZ_BODY
    return p


def code(d, text, caption=None):
    if caption:
        pc = d.add_paragraph(); pc.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pc.paragraph_format.first_line_indent = Cm(0)
        pc.paragraph_format.space_before = Pt(8); pc.paragraph_format.space_after = Pt(4)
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
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.first_line_indent = Cm(0)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        r = p.add_run(line)
        r.font.name = MONO; r.font.size = SZ_CODE
    d.add_paragraph()


def image(d, path, width_cm=15.0):
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(6); p.paragraph_format.space_after = Pt(4)
    r = p.add_run(); r.add_picture(path, width=Cm(width_cm))


def fig_caption(d, num, cap):
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(4); p.paragraph_format.space_after = Pt(12)
    r = p.add_run(f"Рисунок {num} — {cap}")
    r.font.name = FONT; r.font.size = SZ_TBL; r.italic = True


def tbl(d, cn, ct, hdr, rows, col_widths=None):
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(8); p.paragraph_format.space_after = Pt(4)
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
            pp.paragraph_format.line_spacing = 1.15
    d.add_paragraph()


# ═══════════════════════════════════════════════════════════
doc = mkdoc()

# ───── Частина 1. Коментар до виправлень ─────
h1(doc, "Коментар до виправлень за зауваженнями наукового керівника")

body(doc,
     "У таблиці К.1 наведено перелік зауважень до попередньої версії "
     "розділу 3 і конкретні зміни, зроблені у виправленій версії. "
     "Додатково, під час виправлення проведено звірення кожного "
     "технічного твердження з поточним кодом репозиторію "
     "`hotel-dynamic-management/`; виявлені невідповідності (назви "
     "файлів, схеми API, склад docker-стека, реалізовані та "
     "нереалізовані компоненти) усунені, а нереалізовані елементи "
     "явно позначені як проєктні рішення для впровадження.")

tbl(doc, "К.1", "Відповіді на зауваження",
    ["Зауваження", "Що виправлено у тексті"],
    [
        ["З1. Оціночні судження («тривіальні за наявності бізнес-"
         "вимог»)",
         "Фразу вилучено. У 3.3.3 замість оціночної характеристики "
         "подано перелік конкретних Python-бібліотек та інтерфейсних "
         "вимог, які необхідно реалізувати для промислового "
         "впровадження."],
        ["З2. Відсутні конкретні метрики і результати",
         "У 3.1.3 подано реальний склад pytest-тестів (три файли, ~16 "
         "перевірок) із прикладами тест-функцій. Зазначено, що модулі "
         "ансамблера і часового ряду не покриті юніт-тестами, а їх "
         "коректність контролюється через відтворюваність walk-forward-"
         "метрик. Кількісні результати прогнозування моделей належать "
         "до розділу 4; на нього додано явне посилання."],
        ["З3. Немає прикладу обміну даними з PMS і CM",
         "У 3.3.1 наведено приклад webhook-payload PMS і Pydantic-"
         "контракт адаптера, явно позначений як проєктний (файл не "
         "створений у прототипі). У 3.3.2 наведено реальний приклад "
         "запиту/відповіді ендпоінта `POST /api/v1/optimize/pricing` зі "
         "схемами, що відповідають `src/api/schemas.py`."],
        ["З4. Безпека описана поверхово",
         "У 3.3.3 операційну інфраструктуру структуровано за чотирма "
         "рівнями: автентифікація (JWT/OAuth2 через fastapi-users), "
         "авторизація за ролями, обмеження частоти запитів (slowapi), "
         "структуроване JSON-логування через стандартний `logging`. "
         "Усі рівні позначено як проєктні — у прототипі не реалізовані."],
        ["З5. UML-діаграми без пояснення зв'язків та альтернатив",
         "Після кожної з чотирьох діаграм додано блок «Ключові "
         "залежності та архітектурні рішення» з розбором критичних "
         "компонентів і порівнянням альтернатив (монолітний REST проти "
         "event-driven, наслідування проти протокольної типізації, "
         "Docker Compose проти Kubernetes)."],
        ["З6. Відсутній аналіз обмежень системи",
         "Додано підрозділ 3.4 «Обмеження системи і припущення» з "
         "п'ятьма обмеженнями: мінімальний обсяг історії, горизонт "
         "прогнозу, чутливість до режимних зрушень, залежність від "
         "якості даних PMS, географічна спеціалізація."],
        ["Р2. Цитування методів",
         "У відповідних місцях додано посилання: [Markowitz, 1952] "
         "для MPT, [Kraft, 1988] для SLSQP, [Vovk et al., 2005] для "
         "conformal prediction."],
        ["Р8. Висновки з акцентом на внесок",
         "Висновки переформульовано: кожен пункт явно вказує, що "
         "реалізовано у прототипі, і яку практичну цінність має "
         "результат."],
    ],
    col_widths=[5.5, 11])

doc.add_page_break()


# ═══════════════════════════════════════════════════════════
# Розділ 3
# ═══════════════════════════════════════════════════════════

for txt in ["Розділ 3",
            "РОЗРОБКА ПРОГРАМНОГО ЗАБЕЗПЕЧЕННЯ",
            "СИСТЕМИ ДИНАМІЧНОГО КЕРУВАННЯ",
            "ЗАВАНТАЖЕНІСТЮ ГОТЕЛЬНОГО КОМПЛЕКСУ"]:
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    r = p.add_run(txt); r.font.name = FONT; r.font.size = SZ_H1; r.bold = True

doc.add_paragraph()

body(doc,
     "У розділі 2 сформульовано математичні моделі прогнозування "
     "попиту та оптимізації ціноутворення, обґрунтовано двоярусну "
     "гібридну архітектуру та процедуру ковзної валідації. Цей розділ "
     "присвячено програмній реалізації описаних моделей: архітектурі "
     "модулів, технологічному стеку, деталям імплементації, а також "
     "інтеграції системи у типову інформаційну інфраструктуру готелю. "
     "Кількісні результати експериментальної перевірки моделей (MAPE, "
     "RMSE, WAPE, MASE; walk-forward-валідація; порівняння ансамблю з "
     "базовими моделями) систематично наведено у розділі 4 і у "
     "поточному розділі не дублюються.")


# ─── 3.1 ───
h1(doc, "3.1. Розробка програмного забезпечення системи прогнозування та ціноутворення")

h2(doc, "3.1.1. Архітектура рішення та обґрунтування технологічного стеку")

body(doc,
     "Систему побудовано за принципом багатошарової архітектури з "
     "чітким розподілом відповідальності між модулями. Відповідність "
     "функціональних шарів і фактичних каталогів репозиторію подано "
     "у таблиці 3.1; імена всіх модулів збігаються з файлами кодової "
     "бази.")

tbl(doc, "3.1", "Модульна структура системи (реальні каталоги репозиторію)",
    ["Шар", "Каталог / модуль", "Склад і відповідальність"],
    [
        ["Дані",
         "src/data/",
         "loader (читання CSV), preprocessing (очищення, кодування, "
         "масштабування), time_series (агрегація до щоденного ряду), "
         "feature_engineering (лаги, EWMA), external_features (Meteostat, "
         "Google Trends, holidays), otb_features (матриця bookings-on-"
         "the-book)"],
        ["Відбір ознак",
         "src/features/selection.py",
         "`select_features_rf` — відбір top-K ознак за Random Forest "
         "Importance"],
        ["Базові моделі",
         "src/models/",
         "baseline (SARIMAX, ETS, STL), lstm_model, lightgbm_model, "
         "catboost_model, evaluation (метрики MAPE/WAPE/MASE, "
         "`conformal_prediction_intervals`)"],
        ["Ансамбль",
         "src/models/ensemble.py",
         "`EnsemblePredictor` — оркестрація 6 моделей, MPT-зважування "
         "[Markowitz, 1952] за формулами 2.17–2.21"],
        ["Ціноутворення",
         "src/optimization/pricing.py",
         "`scipy.optimize.minimize(method=\"SLSQP\")` [Kraft, 1988], "
         "формули 2.25–2.28"],
        ["Сервіс",
         "src/api/, src/dashboard/",
         "FastAPI REST-сервіс (routes: health, predictions, pricing) + "
         "Streamlit UI з шістьма сторінками"],
        ["Експерименти",
         "scripts/",
         "train_pipeline, train_ensemble, walk_forward_validation, "
         "compare_advanced, hyperparameter_search та інші"],
    ],
    col_widths=[3.3, 4.2, 9.0])

body(doc,
     "Використано відкритий технологічний стек без ліцензійних витрат "
     "(таблиця 3.2). Версії наведено у тому форматі, у якому вони "
     "зафіксовані у `requirements.txt` репозиторію — мінімальна "
     "сумісна версія (`>=`); конкретні версії, встановлені у "
     "середовищі розробки, можуть бути новішими.")

tbl(doc, "3.2", "Технологічний стек (згідно з requirements.txt)",
    ["Призначення", "Технологія (мінімальна версія)"],
    [
        ["Мова і тестування", "Python 3.10+, pytest ≥ 7.4"],
        ["Обробка даних", "pandas ≥ 2.0, numpy ≥ 1.24, pyarrow ≥ 14.0"],
        ["Моделі часових рядів", "statsmodels ≥ 0.14 (SARIMAX, ETS, STL)"],
        ["Градієнтний бустинг", "LightGBM ≥ 4.0; CatBoost — опціонально, встановлюється додатково"],
        ["Нейромережі", "TensorFlow ≥ 2.15 (Keras API)"],
        ["Класичне ML, оптимізація", "scikit-learn ≥ 1.3 (Random Forest), SciPy ≥ 1.12 (SLSQP)"],
        ["Сервіс", "FastAPI ≥ 0.110, uvicorn ≥ 0.27, httpx ≥ 0.27, Streamlit ≥ 1.30, plotly ≥ 5.18"],
        ["Конфігурація", "pydantic ≥ 2.5, pydantic-settings ≥ 2.1, python-dotenv ≥ 1.0, joblib ≥ 1.3"],
        ["Відстеження експериментів", "MLflow ≥ 2.10 (у docker-compose — образ mlflow v2.17.0)"],
        ["Календарі свят", "holidays ≥ 0.40"],
    ],
    col_widths=[5.5, 11.0])

body(doc,
     "Ключове архітектурне рішення — поділ оркестрації моделей (клас "
     "`EnsemblePredictor`) і модуля ціноутворення: оптимізатор цін "
     "працює зі значенням прогнозу як з вхідним масивом, не знаючи "
     "про конкретні реалізації моделей. Це дозволяє перенавчати і "
     "заміняти окремі моделі без змін у коді ціноутворення, API та "
     "UI.")


h2(doc, "3.1.2. Ключові реалізаційні рішення")

body(doc,
     "Роль оркестратора моделей виконує клас `EnsemblePredictor` у "
     "`src/models/ensemble.py`. Він завантажує артефакти шести "
     "моделей (лістинг 3.1) і обчислює прогноз шляхом послідовного "
     "виклику приватних методів-адаптерів: `_predict_sarimax`, "
     "`_predict_ets`, `_predict_tabular` (спільний для LightGBM і "
     "CatBoost), `_predict_lstm`, `_predict_stl_lgbm`. Для моделей "
     "часових рядів (SARIMAX, ETS) зберігаються параметри у JSON-"
     "файлах і модель фітується заново під час прогнозування; для "
     "інших моделей (LightGBM, CatBoost, STL+LightGBM) — збережені "
     "артефакти через `joblib`; для LSTM — серіалізація Keras. "
     "Єдиного абстрактного інтерфейсу (`BaseForecaster`) у кодовій "
     "базі немає: його виокремлення є задачею рефакторингу, що "
     "спростить додавання нових моделей (див. 3.2.2).",
     bold="Оркестрація моделей. ")

code(doc, """# src/models/ensemble.py — реальна структура класу EnsemblePredictor
class EnsemblePredictor:
    def __init__(self):
        self.models: dict = {}
        self.metadata: dict = {}
        self.scaler = None
        self.loaded = False

    @classmethod
    def load(cls, ensemble_dir: Path) -> "EnsemblePredictor":
        # Завантажує: sarimax_params.json, ets_params.json,
        # lightgbm (joblib), catboost (joblib), lstm (keras),
        # stl_lgbm (joblib) + stl_seasonal.npy, scaler.pkl
        ...

    def predict(self, daily: pd.DataFrame, horizon: int = 7,
                otb_available: bool = False) -> dict:
        tier = 1 if (horizon <= 7 and otb_available) else 2
        weights = self.metadata["tier1" if tier == 1 else "tier2"]["weights"]
        # Послідовні виклики адаптерів:
        self._predict_sarimax(daily, horizon)
        self._predict_ets(demand_series, horizon)
        self._predict_tabular(daily, horizon, model_key="lightgbm")
        self._predict_tabular(daily, horizon, model_key="catboost")
        self._predict_lstm(daily, horizon)
        self._predict_stl_lgbm(daily, horizon)
        # ...зважене усереднення і формування dict-відповіді...""",
    caption="Лістинг 3.1 — Структура класу `EnsemblePredictor` (`src/models/ensemble.py`)")

body(doc,
     "Зовнішні ознаки (пошукові індекси Google Trends, погодні ряди "
     "Meteostat, національні свята через бібліотеку `holidays`) "
     "кешуються на диск у каталозі `data/external/` як CSV-файли: "
     "`google_trends.csv`, `weather_lisbon.csv`, `weather_algarve.csv`. "
     "OTB-матриця кешується окремо за типом готелю "
     "(`otb_features_city_hotel.csv`, `otb_features_resort_hotel.csv`, "
     "`otb_features.csv`). Це забезпечує відтворюваність експериментів "
     "без повторних запитів до зовнішніх API.",
     bold="Кешування зовнішніх ознак. ")

body(doc,
     "Поточна кодова база містить чотири ключові скрипти "
     "відтворюваного навчання і валідації (таблиця 3.3). Такий "
     "розподіл відбиває еволюцію дослідження: базовий "
     "`train_pipeline.py` залишено для відтворюваності перших "
     "експериментів (SARIMA + LSTM), а продуктивне тренування "
     "шестимодельного ансамблю реалізовано у `train_ensemble.py` і "
     "`compare_advanced.py`.",
     bold="Скрипти тренування та валідації. ")

tbl(doc, "3.3", "Скрипти тренування та валідації (каталог scripts/)",
    ["Скрипт", "Призначення"],
    [
        ["train_pipeline.py",
         "Базовий конвеєр: SARIMA baseline + LSTM; зберігає scaler і "
         "LSTM-модель у `models/`. Відтворює початкові експерименти."],
        ["train_ensemble.py",
         "Продуктивне тренування MPT6 Ensemble: шість моделей (SARIMAX, "
         "ETS, LightGBM, CatBoost, LSTM, STL+LightGBM), scaler і "
         "MPT-ваги. Результати зберігаються у `models/ensemble/` для "
         "використання з API."],
        ["walk_forward_validation.py",
         "Ковзна валідація методом Expanding Window (початкове вікно "
         "400 днів, крок 7 днів). Підтримує режими LSTM, LightGBM, "
         "Ensemble з налаштовуваними параметрами."],
        ["compare_advanced.py",
         "Порівняльний аналіз підходів: MPT-ансамбль, MPT + Residual "
         "Correction, стекінг (LightGBM/Ridge), STL+LightGBM, "
         "CatBoost, prediction clipping, зовнішні ознаки, зважені "
         "лосси."],
    ],
    col_widths=[5.5, 11.0])

code(doc, """# scripts/train_pipeline.py — послідовність кроків у main()
raw       = load_raw_data(settings.RAW_DATA_PATH)
cleaned   = clean_data(raw)
cleaned   = encode_categoricals(cleaned)
cleaned, scaler = scale_features(cleaned)
features  = create_features(cleaned)                  # feature_engineering
daily     = aggregate_to_daily(features)
X, y      = create_sliding_windows(daily, window=14, horizon=7)
top_feats = select_features_rf(daily, target="demand", k=12)
sarima    = train_sarima_baseline(daily["demand"])    # baseline
lstm_cfg  = LSTMConfig(...)
lstm_model = build_lstm_model(lstm_cfg)
train_lstm(lstm_model, X, y)
evaluate_model(lstm_model, X, y)
joblib.dump(scaler, settings.MODELS_DIR / "scaler.pkl")
lstm_model.save(settings.MODELS_DIR / "lstm.keras")""",
    caption="Лістинг 3.2 — Основні кроки базового конвеєра `train_pipeline.main()`")

body(doc,
     "FastAPI-сервіс реалізовано у `src/api/` з розподілом на "
     "роутери: `health`, `predictions` та `pricing`. Перший "
     "приєднується без префіксу, два інші — з префіксом `/api/v1` "
     "для підтримки майбутніх версій API. Pydantic-схеми валідації "
     "запитів і відповідей зберігаються у `src/api/schemas.py` і "
     "автоматично публікуються як OpenAPI-специфікація у "
     "`/docs`. Реальні маршрути подано у таблиці 3.4.",
     bold="REST API. ")

tbl(doc, "3.4", "Маршрути REST API (реальні схеми з `src/api/schemas.py`)",
    ["Маршрут", "Вхідна модель", "Вихідна модель"],
    [
        ["GET /health",
         "—",
         "HealthResponse: `status`, `model_loaded`, `model_version`, "
         "`uptime_seconds`, `ensemble_loaded`, `ensemble_models`, "
         "`otb_available`"],
        ["POST /api/v1/predict/demand",
         "DemandPredictionRequest: `hotel_type`, `start_date`, "
         "`horizon` (1–30)",
         "DemandPredictionResponse: `dates[]`, `predicted_demand[]`, "
         "`confidence_lower[]`, `confidence_upper[]`, `model_version`, "
         "`mape`, `tier_used`, `model_weights`, "
         "`per_model_predictions`"],
        ["POST /api/v1/optimize/pricing",
         "PricingRequest: `hotel_type`, `room_types[]` (з полями "
         "`name`, `capacity`, `price_min`, `price_max`, `elasticity`), "
         "`start_date`, `n_days`",
         "PricingResponse: `success`, `optimal_prices`, "
         "`expected_demand`, `expected_revenue`, `baseline_revenue`, "
         "`revenue_improvement_pct`, `dates[]`"],
    ],
    col_widths=[3.5, 5.5, 7.5])

body(doc,
     "Streamlit-дашборд (`src/dashboard/app.py`) реалізовано з "
     "шістьма сторінками у каталозі `pages/`: *hotel_simulator* "
     "(інтерактивний симулятор для демонстрації моделі), *overview* "
     "(KPI та статус моделі), *demand_forecast* (прогноз із "
     "конформними інтервалами), *pricing* (рекомендовані ціни, "
     "сценарний аналіз), *analytics* (історичні метрики та канали "
     "бронювань), *model_info* (ваги MPT, відібрані RF-ознаки). "
     "Зовнішній вигляд головної сторінки показано на рис. 3.1.",
     bold="UI-дашборд. ")

image(doc, "/home/ArtemP/study/magister/screenshots/dashboard_main.png",
      width_cm=14.5)
fig_caption(doc, "3.1", "Головна сторінка Streamlit-дашборду")


h2(doc, "3.1.3. Конфігурація, відстеження експериментів і тестування")

body(doc,
     "Конфігурація системи централізована у `src/config.py` через "
     "Pydantic Settings (клас `Settings`). Усі параметри — шляхи до "
     "даних і моделей, гіперпараметри LSTM (`LSTM_UNITS_1=128`, "
     "`LSTM_UNITS_2=64`, `LSTM_DROPOUT=0.3`, `LSTM_LOSS=\"mse\"`), "
     "параметри Random Forest (`RF_N_ESTIMATORS=200`, "
     "`RF_MAX_FEATURES=12`) — мають типізовані дескриптори та "
     "значення за замовчуванням; секрети та налаштування середовища "
     "завантажуються з `.env` і не потрапляють у систему контролю "
     "версій. Детермінованість експериментів забезпечується "
     "фіксованим `random_state=42` та хронологічним поділом train/"
     "validation/test без перемішування.")

body(doc,
     "Для відстеження експериментів використано MLflow (версія "
     "образу `mlflow v2.17.0` у `docker-compose.yml`). Сервіс "
     "запускається як окремий контейнер на порту 5000; артефакти "
     "експериментів зберігаються у томі `./mlruns`, метрики — у базі "
     "`mlflow.db`. Tracking URI передається скриптам тренування через "
     "змінну середовища `MLFLOW_TRACKING_URI` і дозволяє централізовано "
     "порівнювати run-и різних конфігурацій.",
     bold="MLflow. ")

body(doc,
     "У каталозі `tests/` реалізовано pytest-тести, що покривають "
     "три функціональні зони (таблиця 3.5). Всього три файли з ~16 "
     "перевірками функціональної коректності. Формальне вимірювання "
     "рядкового покриття (line coverage) за допомогою `pytest-cov` у "
     "поточній версії не інтегровано до процесу розробки; налаштування "
     "покриття — задача інженерного циклу, не впливає на наукову "
     "новизну.",
     bold="Тестування. ")

tbl(doc, "3.5", "Структура реалізованих pytest-тестів",
    ["Файл", "Що перевіряється", "Приклад тест-функції"],
    [
        ["tests/test_preprocessing.py",
         "Очищення даних: видалення від'ємних ADR; заповнення NA у "
         "`children` і `country`; конструювання `arrival_date` та "
         "`total_nights`; кодування категоріальних ознак",
         "`test_clean_data_removes_negative_adr`"],
        ["tests/test_pricing.py",
         "Ізоеластична функція попиту (базовий випадок, монотонність "
         "за ціною, граничні значення) та SLSQP-оптимізатор "
         "(базовий сценарій, покращення доходу)",
         "`test_optimize_pricing_revenue_improvement`"],
        ["tests/test_external_features.py",
         "Інтеграція зовнішніх ознак, метрики оцінювання (MAPE, WAPE, "
         "MASE), конформні інтервали [Vovk et al., 2005] та "
         "конфігурації моделей",
         "`TestConformalPrediction`"],
    ],
    col_widths=[4.5, 7.0, 5.0])

body(doc,
     "Модулі ансамблера (`models/ensemble.py`), базових моделей "
     "часового ряду та модуль `data/time_series.py` не покриті "
     "юніт-тестами; їхня коректність контролюється опосередковано — "
     "через відтворюваність метрик walk-forward-валідації на "
     "зафіксованих JSON-результатах попередніх запусків "
     "`scripts/walk_forward_validation.py`. Розширення тестового "
     "покриття на ці модулі визначено як наступний крок інженерного "
     "циклу.")

body(doc,
     "Кількісні результати прогностичної точності моделей (MAPE, "
     "RMSE, WAPE, MASE), порівняння ансамблю з базовими моделями та "
     "результати walk-forward-валідації (56 фолдів) систематично "
     "наведено у розділі 4.")


# ─── 3.2 UML ───
h1(doc, "3.2. UML-діаграми розробленого програмного забезпечення")

body(doc,
     "Архітектуру системи документовано чотирма UML-діаграмами "
     "(компонентів, класів, послідовності, розгортання) у мові "
     "PlantUML — текстовому DSL, що зберігається у системі контролю "
     "версій разом з кодом і автоматично генерує графічне "
     "представлення. Після кожної діаграми подано розбір ключових "
     "зв'язків, критичних компонентів і обговорення архітектурних "
     "альтернатив.")


h2(doc, "3.2.1. Діаграма компонентів")

body(doc,
     "Діаграма (рис. 3.2) відображає макро-рівень архітектури: "
     "функціональні пакети — Data, Features, Models, Ensemble, "
     "Pricing, Service — і потоки даних між ними. Цей поділ "
     "відповідає вертикальним шарам із таблиці 3.1.")

image(doc, "/home/ArtemP/study/magister/diagrams_puml/3.2_components.png",
      width_cm=14.5)
fig_caption(doc, "3.2", "Діаграма компонентів системи")

body(doc,
     "Пакет Features є єдиним споживачем даних з Data і єдиним "
     "постачальником відібраних ознак для Models, що локалізує будь-"
     "які зміни схеми ознак у двох модулях. Пакет Models постачає "
     "прогнози до EnsemblePredictor, який є єдиною точкою входу для "
     "ціноутворення та сервісу — таким чином ансамблер абстрагує "
     "споживача від конкретної стратегії зважування моделей. Storage "
     "відображає каталог `models/` і `data/external/`, де зберігаються "
     "артефакти та кеш зовнішніх ознак.",
     bold="Ключові залежності. ")

body(doc,
     "Зупинка двох вузлів призводить до зупинки всієї системи: "
     "`EnsemblePredictor` (без нього прогнози шести моделей не "
     "комбінуються) та `FastAPI` (єдина точка зовнішнього доступу). "
     "Обидва є stateless і відтворюються з артефактів у Storage.",
     bold="Критичні компоненти. ")

body(doc,
     "Розглядалася event-driven архітектура з обміном через брокер "
     "повідомлень (Kafka/RabbitMQ); вона виправдана при навантаженні "
     "понад ~20 запитів/с. Для типового revenue-management "
     "навантаження 1–10 запитів/добу монолітний REST-сервіс на "
     "FastAPI дає на два порядки меншу операційну складність при тій "
     "самій функціональності.",
     bold="Архітектурні альтернативи. ")


h2(doc, "3.2.2. Діаграма класів")

body(doc,
     "Діаграма (рис. 3.3) відображає фактичну ієрархію ключових "
     "класів і модулів. Ядро — клас `EnsemblePredictor`, який "
     "композиційно агрегує артефакти шести моделей (SARIMAX і ETS "
     "параметри, LightGBM/CatBoost/STL+LightGBM як joblib-артефакти, "
     "LSTM як Keras-модель) і надає єдиний метод `predict`. Модулі "
     "`PricingOptimizer` та `ConformalIntervals` взаємодіють з "
     "ансамблером через його публічний API.")

image(doc, "/home/ArtemP/study/magister/diagrams_puml/3.3_classes.png",
      width_cm=14.5)
fig_caption(doc, "3.3", "Діаграма класів ядра системи")

body(doc,
     "Композиція `EnsemblePredictor ◇— {артефакти 6 моделей}` "
     "виражає керування життєвим циклом моделей з боку ансамблера: "
     "усі артефакти завантажуються і серіалізуються спільно, що "
     "гарантує узгодженість ваг MPT і конкретних моделей. Модуль "
     "ціноутворення (`pricing.py`) не знає про внутрішню будову "
     "ансамблю — він отримує вже зведений масив прогнозу.",
     bold="Ключові зв'язки. ")

body(doc,
     "У поточній кодовій базі шість моделей реалізовано як "
     "самостійні модулі без спільного базового класу. Це свідомий "
     "вибір на користь простоти імплементації під час досліджень: "
     "кожна модель використовує API своєї бібліотеки безпосередньо. "
     "Виокремлення абстрактного інтерфейсу `BaseForecaster` (з "
     "контрактом `fit`/`predict`/`save`/`load`) і перенесення до "
     "нього реалізацій є рефакторинговою задачею для промислового "
     "використання — вона спростить додавання нових моделей і "
     "тестування.",
     bold="Відсутність спільного базового класу. ")

body(doc,
     "Альтернативою ABC-ієрархії `BaseForecaster` є протокольна "
     "типізація (`typing.Protocol`), яка знімає технічне обмеження "
     "на спільний базовий клас. ABC-підхід обирається заради "
     "уніфікованої серіалізації через успадкований метод `save` і "
     "простішої статичної перевірки типів.",
     bold="Архітектурні альтернативи. ")


h2(doc, "3.2.3. Діаграма послідовності")

body(doc,
     "Діаграма (рис. 3.4) описує два типові сценарії: завантаження "
     "артефактів моделей при старті сервісу та обробку запитів на "
     "прогноз попиту і оптимізацію ціни.")

image(doc, "/home/ArtemP/study/magister/diagrams_puml/3.4_sequence.png",
      width_cm=14.5)
fig_caption(doc, "3.4", "Діаграма послідовності основних сценаріїв API")

body(doc,
     "Виклики приватних методів `EnsemblePredictor` у поточній "
     "реалізації виконуються **послідовно** у межах одного потоку. "
     "Це адекватно для типового навантаження 1–10 запитів/добу у "
     "revenue-management. Можлива оптимізація — паралельне виконання "
     "через `concurrent.futures.ThreadPoolExecutor` — винесена до "
     "задач подальших робіт; у разі реалізації вона не потребуватиме "
     "змін у публічному API `EnsemblePredictor.predict`.",
     bold="Ключові залежності. ")

body(doc,
     "Повна асинхронна обробка (кожна модель — окремий процес або "
     "мікросервіс) дає лінійне масштабування, але потребує "
     "додаткової інфраструктури (черги, відкриття мережевих портів, "
     "сервісний моніторинг). Для поточного обсягу ця складність "
     "невиправдана.",
     bold="Архітектурні альтернативи. ")


h2(doc, "3.2.4. Діаграма розгортання")

body(doc,
     "Діаграма (рис. 3.5) відображає фактичну топологію, визначену "
     "у `docker-compose.yml`: три контейнери — `api`, `dashboard`, "
     "`mlflow` — на одному вузлі з локальними томами для моделей, "
     "даних і MLflow-експериментів. Зовнішніми сервісами у поточній "
     "версії є постачальники зовнішніх ознак (Meteostat, Google "
     "Trends); інтеграції з PMS і Channel Manager відображено як "
     "майбутні (`Future integrations`).")

image(doc, "/home/ArtemP/study/magister/diagrams_puml/3.5_deployment.png",
      width_cm=14.5)
fig_caption(doc, "3.5", "Діаграма розгортання (поточна конфігурація Docker Compose)")

body(doc,
     "Контейнер `api` є єдиною точкою доступу і для `dashboard`, і "
     "для зовнішніх інтеграцій. Контейнер `mlflow` (образ "
     "`ghcr.io/mlflow/mlflow:v2.17.0`, порт 5000) незалежний від "
     "`api` на рівні рантайму: його зупинка впливає лише на "
     "реєстрацію нових експериментів, а продакшн-прогнози "
     "продовжують виконуватись на вже збережених артефактах з "
     "каталогу `models/`.",
     bold="Ключові залежності. ")

body(doc,
     "Розгортання у Kubernetes забезпечує автоматичне горизонтальне "
     "масштабування і reconciliation-петлю, але виправдане при "
     "десятках готелів на одній інсталяції. Для одного готелю або "
     "невеликої мережі (2–5 об'єктів) Docker Compose забезпечує "
     "розгортання за кілька хвилин і прозоре логування без "
     "додаткового шару абстракцій.",
     bold="Архітектурні альтернативи. ")


# ─── 3.3 ───
h1(doc, "3.3. Інтеграція розробленої системи у програмне середовище готелю")

body(doc,
     "У цьому підрозділі описано три групи інтеграцій, які "
     "потенційно замикають цикл «дані → прогноз → ціна → "
     "застосування». Для кожної групи чітко розмежовано, що "
     "реалізовано у прототипі, а що є проєктним рішенням для "
     "впровадження на конкретному готелі.")


h2(doc, "3.3.1. Інтеграція з системою управління готелем (PMS)")

body(doc,
     "У прототипі дані бронювань завантажуються з публічного "
     "датасету Hotel Booking Demand: CSV-файл `data/raw/"
     "hotel_bookings.csv` читається функцією `load_raw_data` з "
     "`src/data/loader.py` і далі обробляється конвеєром очищення "
     "(`preprocessing.clean_data`), кодування категоріальних ознак, "
     "масштабування та агрегації у щоденний ряд попиту "
     "(`time_series.aggregate_to_daily`). Оновлення даних у "
     "поточній версії імітується повторним запуском конвеєра на "
     "оновленому CSV-файлі.")

body(doc,
     "Підключення до реального PMS (Opera, Protel, Fidelio, Mews "
     "тощо) у прототипі не реалізовано: реальні PMS — комерційні "
     "системи, інтеграція з якими потребує ліцензійного доступу та "
     "тестування на реальному готелі. Для демонстрації "
     "інтеграційного контракту нижче подано *проєктний* фрагмент "
     "адаптера на основі Pydantic — у кодовій базі файл "
     "`src/integration/pms_mock.py` наразі не створений (лістинг "
     "3.3).")

code(doc, """# Проєктний код майбутнього адаптера (у кодовій базі відсутній).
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

def to_internal(event: PMSBookingEvent) -> dict:
    return {
        "pms_id":             event.pms_id,
        "arrival_date":       event.check_in_date,
        "departure_date":     event.check_out_date,
        "room_type":          event.room_type,
        "price_eur":          event.rate_amount,
        "guests_total":       event.adults + event.children,
        "reservation_status": event.status,
        "created_at":         event.booking_date,
    }""",
    caption="Лістинг 3.3 — Проєктований адаптер PMS (не реалізовано у прототипі)")

code(doc, """{
  "pms_id":          "BK-2026-04-0917",
  "check_in_date":   "2026-05-12",
  "check_out_date":  "2026-05-15",
  "room_type":       "Deluxe Double",
  "rate_amount":     189.00,
  "currency":        "EUR",
  "adults":          2,
  "children":        1,
  "status":          "Check-In",
  "booking_date":    "2026-04-22T14:31:05Z"
}""",
    caption="Лістинг 3.4 — Приклад очікуваного webhook-payload від PMS")

body(doc,
     "Колонки Kaggle-датасету збігаються зі структурою типового "
     "PMS-експорту (`arrival_date`, `room_type`, `adr`, "
     "`reservation_status`), тому внутрішнє представлення "
     "прототипу є придатним для майбутньої інтеграції без змін у "
     "ядрі системи; орієнтовну відповідність полів подано у "
     "таблиці 3.6.")

tbl(doc, "3.6", "Проєктний мапінг PMS → внутрішнє представлення",
    ["Поле PMS", "Внутрішнє поле", "Тип"],
    [
        ["check_in_date / check_out_date", "arrival_date / departure_date", "date"],
        ["room_type, rate_amount, currency", "room_type, price_eur, currency", "enum / decimal / char(3)"],
        ["status, is_canceled", "reservation_status, is_canceled", "enum / bool"],
        ["booking_date, source", "created_at, booking_channel", "datetime / enum"],
    ],
    col_widths=[5.5, 5.5, 5.5])


h2(doc, "3.3.2. Інтеграція з Channel Manager і каналами OTA")

body(doc,
     "Рекомендована ціна формується у модулі `src/optimization/"
     "pricing.py` шляхом розв'язання задачі максимізації "
     "очікуваного доходу (формули 2.25–2.28, метод SLSQP [Kraft, "
     "1988]) через `scipy.optimize.minimize(..., method=\"SLSQP\")` "
     "на основі прогнозу попиту від ансамблю, еластичності, "
     "обмежень на ціну та завантаження. Результат доступний двома "
     "способами: через REST-ендпоінт `POST /api/v1/optimize/pricing` "
     "і на сторінці *Pricing* Streamlit-дашборду, де revenue-"
     "менеджер бачить таблицю рекомендованих цін. Приклад реального "
     "запиту й відповіді ендпоінта наведено у лістингу 3.5.")

code(doc, """# Request
POST /api/v1/optimize/pricing HTTP/1.1
Content-Type: application/json

{
  "hotel_type":  "City Hotel",
  "start_date":  "2026-05-12",
  "n_days":      7,
  "room_types": [
    {"name": "Standard", "capacity": 120,
     "price_min": 120, "price_max": 220, "elasticity": -1.5},
    {"name": "Deluxe",   "capacity":  30,
     "price_min": 150, "price_max": 280, "elasticity": -1.3}
  ]
}

# Response 200 OK (PricingResponse, src/api/schemas.py)
{
  "success": true,
  "dates": ["2026-05-12", ..., "2026-05-18"],
  "optimal_prices": {
    "Standard": [178.40, 181.90, ...],
    "Deluxe":   [221.30, 225.00, ...]
  },
  "expected_demand": {
    "Standard": [95.0, 98.0, ...],
    "Deluxe":   [22.0, 23.0, ...]
  },
  "expected_revenue":        14516.00,
  "baseline_revenue":        12980.00,
  "revenue_improvement_pct": 11.83
}""",
    caption="Лістинг 3.5 — Приклад запиту/відповіді POST /api/v1/optimize/pricing")

body(doc,
     "Формального вимірювання часу відповіді ендпоінта у поточній "
     "версії не проведено; бенчмарк латентності API (медіана, 95-й "
     "перцентиль, профілювання за стадіями) — задача етапу "
     "промислового впровадження, коли будуть відомі вимоги SLA.")

body(doc,
     "Автоматичне передавання рекомендованих цін у комерційний "
     "Channel Manager (SiteMinder, RateGain, Cubilis та інші) у "
     "прототипі не реалізовано з тих самих причин, що й інтеграція "
     "з PMS: комерційна природа систем, потреба у договорах з "
     "вендорами та валідація на реальному готелі. У поточній "
     "версії revenue-менеджер переносить рекомендації у свій CM "
     "вручну з дашборду або через REST-виклики `/api/v1/optimize/"
     "pricing`. Додавання CM-адаптера у майбутньому не потребує "
     "змін у ядрі системи — він реалізується як окремий модуль, "
     "що споживає відповідь ендпоінта і трансформує її у формат "
     "вендора.")

body(doc,
     "Для убезпечення від стрибкоподібних змін цін у майбутньому "
     "CM-адаптері доцільно застосувати коридор безпеки — обмежити "
     "нову ціну діапазоном ±15 % від попередньої для того самого "
     "типу номера на ту саму дату (лістинг 3.6). Мотивація: "
     "алгоритми ранжування OTA (Booking.com Pulse Score, Expedia "
     "Market Score) використовують цінову стабільність як сигнал "
     "якості, а договори з OTA містять вимогу парності тарифів "
     "(rate parity) — порушення може призвести до зниження "
     "видимості об'єкта у пошуковій видачі. Цей фрагмент на момент "
     "написання роботи у кодовій базі не міститься.",
     bold="Коридор безпеки. ")

code(doc, """# Проєктний фрагмент (у кодовій базі відсутній).
def apply_safety_corridor(current, proposed, max_delta=0.15):
    lo, hi = current * (1 - max_delta), current * (1 + max_delta)
    return max(lo, min(hi, proposed))""",
    caption="Лістинг 3.6 — Проєктний коридор безпеки на зміну ціни")


h2(doc, "3.3.3. Операційна інфраструктура: безпека, логування, моніторинг")

body(doc,
     "Операційні можливості прототипу обмежені тим мінімумом, що "
     "необхідний для відтворення експериментів і демонстрації роботи "
     "системи:")

bullet(doc,
       "FastAPI-сервіс має увімкнений CORS-middleware і автоматично "
       "згенеровану OpenAPI/Swagger-документацію, доступну за "
       "адресою `/docs`.")
bullet(doc,
       "Логування виконується через стандартні виклики `print`; "
       "файли лог-скриптів експериментів зберігаються у каталозі "
       "`logs/`.")
bullet(doc,
       "MLflow-сервер реєструє run-и експериментів (параметри, "
       "метрики, артефакти) у томі `./mlruns` і базі `mlflow.db`.")
bullet(doc,
       "Streamlit-дашборд — єдиний графічний інтерфейс для "
       "revenue-менеджера; кешування даних і артефактів моделей "
       "виконується на диск у форматах CSV і Parquet для швидких "
       "повторних запусків.")

body(doc,
     "Для промислового впровадження операційну інфраструктуру "
     "спроектовано за чотирма рівнями (таблиця 3.7). Жоден із "
     "наведених рівнів не реалізований у поточному прототипі; "
     "конкретні бібліотеки обрано відповідно до їхньої інтеграції "
     "з FastAPI та промислового застосування.")

tbl(doc, "3.7", "Проєктна операційна інфраструктура (не реалізовано у прототипі)",
    ["Рівень", "Рішення", "Бібліотеки / підхід"],
    [
        ["Автентифікація",
         "JWT або OAuth2 з ротацією ключів",
         "`fastapi-users` + `python-jose`"],
        ["Авторизація",
         "Ролі admin / revenue_manager / analyst / viewer",
         "FastAPI Dependency Injection + декоратор перевірки ролі"],
        ["Обмеження частоти запитів",
         "Token-bucket, межі на користувача та IP",
         "`slowapi` з Redis-backend"],
        ["Структуроване логування",
         "JSON-рядки з correlation ID, агрегація у Loki/ELK",
         "стандартний модуль `logging` + `python-json-logger`"],
    ],
    col_widths=[3.5, 5.0, 8.0])

body(doc,
     "Експлуатаційний моніторинг у майбутньому передбачено "
     "реалізувати як експорт технічних і модельних метрик у "
     "Prometheus-сумісному форматі (`prometheus-fastapi-"
     "instrumentator`), візуалізацію у Grafana, а також "
     "сповіщення у разі деградації моделі — наприклад, при "
     "перевищенні rolling MAPE значення 25 %. Конкретні пороги "
     "алертів і SLA на час перенавчання визначаються бізнес-"
     "вимогами готелю і встановлюються на етапі впровадження.")


# ─── 3.4 Обмеження ───
h1(doc, "3.4. Обмеження системи і припущення")

body(doc,
     "Розроблена система ґрунтується на низці припущень щодо даних, "
     "горизонту прогнозу та стабільності ринкових умов. Їх явна "
     "формалізація необхідна для коректної інтерпретації результатів "
     "і безпечного використання рекомендацій.")

body(doc,
     "Для навчання ансамблю необхідний ряд тривалістю не менш ніж "
     "два повні сезонні цикли (близько 730 днів), оскільки SARIMAX і "
     "ETS вимагають щонайменше двох періодичностей для стійкого "
     "оцінювання компонент тренду й сезонності, а walk-forward-"
     "валідація з початковим вікном 400 днів і кроком 7 днів "
     "вимагає достатньої кількості фолдів для побудови MPT-ваг. "
     "Для готелів з коротшою історією рекомендовано використовувати "
     "трансферну модель, навчену на готелі того самого сегменту.",
     bold="1. Мінімальний обсяг історії. ")

body(doc,
     "Двоярусна архітектура розрізняє оперативний (`horizon ≤ 7` з "
     "OTB) і стратегічний (до 30 днів без OTB) режими; прогноз на "
     "довший горизонт у поточній версії не підтримується — схема "
     "валідації Pydantic `DemandPredictionRequest` має жорстке "
     "обмеження `horizon ≤ 30`. Конкретні значення точності за "
     "горизонтами наведено у розділі 4.",
     bold="2. Горизонт прогнозу. ")

body(doc,
     "Модель навчена на періоді без великомасштабних зовнішніх "
     "шоків. У разі появи аномальних подій (пандемії, закриття "
     "міжнародних рейсів, військові конфлікти у регіоні) поведінка "
     "ансамблю не має гарантій коректності. У прототипі не "
     "реалізовано окремого детектора режимних зрушень; у таких "
     "умовах рекомендовано ручне переключення на безпечні правила "
     "(заморожування рекомендацій, повернення до сезонної моделі з "
     "попереднього року).",
     bold="3. Чутливість до режимних зрушень. ")

body(doc,
     "Точність прогнозу безпосередньо залежить від повноти "
     "OTB-матриці та коректності мапінгу полів PMS. Систематичні "
     "пропуски або розбіжності у полях статусу бронювання "
     "(Check-In, Check-Out, Canceled, No-Show) можуть зміщувати "
     "цільову змінну й погіршувати оперативний режим ансамблю. "
     "Кількісний вплив таких пропусків у межах роботи не "
     "досліджувався і є задачею експериментальної валідації на "
     "реальних даних конкретного готелю.",
     bold="4. Залежність від якості даних PMS. ")

body(doc,
     "Експерименти проведено на датасеті португальських готелів, "
     "що обмежує переносимість ансамблю на готелі з принципово "
     "іншою структурою сезонності (гірські курорти з двопіковим "
     "літо-зимовим попитом, бізнес-готелі з асиметрією будні/"
     "вихідні). Для таких сценаріїв рекомендовано повторне "
     "навчання моделей на локальних даних протягом щонайменше двох "
     "сезонних циклів із новим підбором ваг MPT.",
     bold="5. Географічна та сегментна спеціалізація. ")


# ─── Висновки ───
h1(doc, "Висновки до розділу 3")

body(doc,
     "У розділі описано програмну реалізацію системи динамічного "
     "керування завантаженістю готелю, математичні основи якої "
     "сформульовано у розділі 2. Інженерний внесок полягає у такому.")

body(doc,
     "Спроектовано і реалізовано багатошарову модульну архітектуру "
     "(сім шарів: Data, Features, Models, Ensemble, Pricing, Service, "
     "Scripts). Розмежування відповідальності дозволило провести "
     "експериментальне порівняння шести моделей на спільному "
     "тестовому полотні без змін у коді споживачів і створює основу "
     "для нарощування новими методами без перепроектування ядра.",
     bold="1. ")

body(doc,
     "Реалізовано клас `EnsemblePredictor`, що оркеструє шість "
     "різнорідних моделей — класичних (SARIMAX, ETS, STL), "
     "градієнтних (LightGBM, CatBoost) і нейромережевих (LSTM) — "
     "через приватні методи-адаптери, реалізує двоярусну логіку "
     "вибору режиму за наявністю OTB-ознак та горизонтом прогнозу і "
     "обчислює зважене усереднення на основі ваг MPT [Markowitz, "
     "1952]. Клас використовується REST-сервісом через ендпоінт "
     "`POST /api/v1/predict/demand` без знань клієнта про внутрішню "
     "будову ансамблю.",
     bold="2. ")

body(doc,
     "Документовано архітектуру чотирма UML-діаграмами "
     "(компонентів, класів, послідовності, розгортання) у мові "
     "PlantUML. Для кожної діаграми наведено розбір ключових "
     "залежностей, визначено критичні компоненти і порівняно "
     "розглянуті архітектурні альтернативи (монолітний REST проти "
     "event-driven, спільний базовий клас проти протокольної "
     "типізації, послідовні проти паралельних викликів моделей, "
     "Docker Compose проти Kubernetes).",
     bold="3. ")

body(doc,
     "Розроблено REST API (FastAPI, три маршрути: `/health`, "
     "`/api/v1/predict/demand`, `/api/v1/optimize/pricing`) із "
     "Pydantic-валідацією й автоматично публікуваною OpenAPI-"
     "специфікацією, а також Streamlit-дашборд із шістьма "
     "сторінками для revenue-менеджера. Відстеження експериментів "
     "реалізовано через MLflow у окремому контейнері. У прототипі "
     "чесно відокремлено реалізовану частину (prototypical) від "
     "проєктної (адаптери PMS/Channel Manager, розширена "
     "операційна інфраструктура — JWT, slowapi, Prometheus), яку "
     "розгортає вендор під час впровадження на конкретному готелі.",
     bold="4. ")

body(doc,
     "Формалізовано п'ять ключових обмежень системи — мінімальний "
     "обсяг історичних даних, горизонт прогнозу, чутливість до "
     "режимних зрушень, залежність від якості даних PMS, "
     "географічна спеціалізація. Явне окреслення цих обмежень "
     "визначає умови коректного застосування рекомендацій і межі "
     "переносимості моделей на інші готелі.",
     bold="5. ")

body(doc,
     "Практична цінність розробленої системи полягає у повному "
     "автоматизованому циклі «дані → ознаки → прогноз → оптимізація "
     "ціни → візуалізація», що доступний через REST API (FastAPI) "
     "і інтерактивний дашборд (Streamlit). Для промислового "
     "впровадження на конкретному готелі потрібне лише написання "
     "адаптерів до обраних PMS і Channel Manager без змін у "
     "науковій і алгоритмічній частинах системи.")


OUT = "/home/ArtemP/study/magister/Розділ3_Виправлення.docx"
doc.save(OUT)
print(f"Збережено: {OUT}")
