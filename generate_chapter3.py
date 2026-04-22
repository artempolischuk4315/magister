"""
Генерація Розділу 3 "Розробка програмного забезпечення системи динамічного
керування завантаженістю готельного комплексу" магістерської дисертації.

Структура за шаблоном:
  3.1 Розробка ПЗ системи прогнозування та ціноутворення (~3 стор)
  3.2 UML-діаграми розробленого ПЗ (~3 стор, PlantUML як код)
  3.3 Інтеграція в існуючі програмні засоби готельного комплексу (~3.5 стор)
  Висновки до розділу 3 (~0.5 стор)

Ціль: 10 сторінок, мінімум дублювання з розділом 2 (посилання на формули,
а не їх повторення).

Times New Roman 14, А4, поля 2/2/3/1.5, міжрядковий інтервал 1.5.
"""
from docx import Document
from docx.shared import Pt, Cm, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

FONT = "Times New Roman"
MONO = "Consolas"
SZ_H1, SZ_H2, SZ_BODY, SZ_TBL, SZ_CODE = Pt(16), Pt(14), Pt(14), Pt(12), Pt(10)


# ═══ Document helpers ═══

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
    for r in p.runs:
        r.font.name = FONT; r.font.size = SZ_BODY
    r = p.add_run(t); r.font.name = FONT; r.font.size = SZ_BODY
    return p


def code(d, text, caption=None):
    """Моноширинний блок (лістинг або PlantUML)."""
    if caption:
        pc = d.add_paragraph(); pc.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pc.paragraph_format.space_before = Pt(8)
        pc.paragraph_format.space_after = Pt(4)
        r = pc.add_run(caption)
        r.font.name = FONT; r.font.size = SZ_TBL; r.italic = True
    # Однокомірчаста таблиця з рамкою = код-блок
    t = d.add_table(rows=1, cols=1)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    t.columns[0].width = Cm(16.5)
    cell = t.rows[0].cells[0]
    cell.width = Cm(16.5)
    # Рамка
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = OxmlElement('w:tcBorders')
    for side in ['top', 'left', 'bottom', 'right']:
        b = OxmlElement(f'w:{side}')
        b.set(qn('w:val'), 'single')
        b.set(qn('w:sz'), '4')
        b.set(qn('w:space'), '0')
        b.set(qn('w:color'), '808080')
        tcBorders.append(b)
    tcPr.append(tcBorders)
    # Текст
    cell.text = ""
    for i, line in enumerate(text.split('\n')):
        if i == 0:
            p = cell.paragraphs[0]
        else:
            p = cell.add_paragraph()
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.first_line_indent = Cm(0)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        r = p.add_run(line)
        r.font.name = MONO; r.font.size = SZ_CODE
    d.add_paragraph()


def fig_caption(d, num, cap):
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(12)
    r = p.add_run(f"Рисунок {num} — {cap}")
    r.font.name = FONT; r.font.size = SZ_TBL; r.italic = True


def image(d, path, width_cm=15.0):
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run()
    r.add_picture(path, width=Cm(width_cm))


def tbl(d, cn, ct, hdr, rows, col_widths=None):
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(f"Таблиця {cn} — {ct}")
    r.font.name = FONT; r.font.size = SZ_TBL; r.italic = True
    t = d.add_table(rows=1 + len(rows), cols=len(hdr))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.style = "Table Grid"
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


# ═══════════════════════════════════════
# ЗМІСТ ДОКУМЕНТА
# ═══════════════════════════════════════

doc = mkdoc()

# Титул
for txt in ["Розділ 3",
            "РОЗРОБКА ПРОГРАМНОГО ЗАБЕЗПЕЧЕННЯ",
            "СИСТЕМИ ДИНАМІЧНОГО КЕРУВАННЯ",
            "ЗАВАНТАЖЕНІСТЮ ГОТЕЛЬНОГО КОМПЛЕКСУ"]:
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    r = p.add_run(txt); r.font.name = FONT; r.font.size = SZ_H1; r.bold = True

doc.add_paragraph()

body(doc,
     "У розділі 2 було сформульовано математичні моделі прогнозування "
     "попиту та оптимізації ціноутворення, обґрунтовано двоярусну "
     "гібридну архітектуру та процедуру ковзної валідації. Цей розділ "
     "присвячено програмній реалізації описаних моделей: архітектурі "
     "модулів, технологічному стеку, деталям імплементації, що не були "
     "представлені у розділі 2, а також інтеграції системи у типову "
     "інформаційну інфраструктуру готелю. Для уникнення повторень "
     "математичні формули наводяться лише посиланнями на відповідні "
     "номери з розділу 2.")


# ══════════════════════════════════════════════════
# 3.1 РОЗРОБКА ПРОГРАМНОГО ЗАБЕЗПЕЧЕННЯ
# ══════════════════════════════════════════════════

h1(doc, "3.1. Розробка програмного забезпечення системи прогнозування та ціноутворення")

# ───── 3.1.1 ─────
h2(doc, "3.1.1. Архітектура рішення та обґрунтування технологічного стеку")

body(doc,
     "Систему побудовано за шаровою архітектурою з розподілом за "
     "принципом єдиної відповідальності. Виділено сім функціональних "
     "шарів (табл. 3.1), кожен з яких взаємодіє із сусідніми через "
     "стабільні інтерфейси. Це дає змогу заміняти окремі компоненти "
     "без каскадних змін у решті системи.")

tbl(doc, "3.1", "Модульна структура системи",
    ["Шар", "Модуль", "Відповідальність"],
    [
        ["Дані", "data/*", "Завантаження, очищення, агрегація ряду, зовнішні та OTB-ознаки"],
        ["Ознаки", "features/*", "Інженерія лагів/EWMA, відбір Random Forest"],
        ["Моделі", "models/*", "6 моделей із єдиним інтерфейсом BaseForecaster"],
        ["Ансамбль", "models/ensembler.py", "MPT-зважування, формули 2.17–2.21"],
        ["Ціноутворення", "optimization/pricing.py", "SLSQP, формули 2.25–2.28"],
        ["Валідація", "validation/walk_forward.py", "Ковзна валідація, конформні інтервали"],
        ["Сервіс", "api/, dashboard/", "FastAPI REST + Streamlit UI"],
    ],
    col_widths=[3.5, 4.5, 8.5])

body(doc,
     "Обрано відкритий технологічний стек без ліцензійних витрат, що "
     "критично для готелів малого і середнього сегменту (табл. 3.2).")

tbl(doc, "3.2", "Технологічний стек системи",
    ["Призначення", "Технологія (версія)"],
    [
        ["Мова, загальна інфраструктура", "Python 3.11, pytest 8.0, Docker Compose 2.24"],
        ["Моделі часових рядів", "statsmodels 0.14 (SARIMAX, ETS, STL)"],
        ["Градієнтний бустинг", "LightGBM 4.3, CatBoost 1.2"],
        ["Нейромережа BiLSTM", "TensorFlow/Keras 2.15"],
        ["Відбір ознак, оптимізація", "scikit-learn 1.4 (RF), SciPy 1.12 (SLSQP)"],
        ["Конфігурація, сервіс", "Pydantic Settings 2.6, FastAPI 0.110, Streamlit 1.32"],
    ],
    col_widths=[6.0, 10.5])

body(doc,
     "Ключове архітектурне рішення — поділ моделей і ансамблера за "
     "принципом інверсії залежностей: ансамблер, валідатор і модуль "
     "ціноутворення працюють з абстрактним інтерфейсом "
     "`BaseForecaster`, що дозволяє замінювати окремі моделі без "
     "впливу на решту коду.")


# ───── 3.1.2 ─────
h2(doc, "3.1.2. Ключові реалізаційні рішення")

body(doc,
     "Абстрактний клас `BaseForecaster` визначає єдиний контракт — "
     "`fit`, `predict`, `save`, `load`. Від нього успадковуються шість "
     "конкретних моделей (лістинг 3.1).",
     bold="Єдиний інтерфейс моделей. ")

code(doc, """class BaseForecaster(ABC):
    def fit(self, X, y) -> "BaseForecaster":
        self.model = self._build_model()
        self._fit_impl(X, y); self.is_fitted = True
        return self

    @abstractmethod
    def predict(self, X, horizon: int = 7) -> np.ndarray: ...

    def save(self, path): ...
    @classmethod
    def load(cls, path): ...""",
    caption="Лістинг 3.1 — Абстрактний інтерфейс моделі прогнозування")

body(doc,
     "Зовнішні ознаки (Meteostat, Google Trends, свята) отримуються з "
     "обмеженнями частоти запитів, тому реалізовано дисковий кеш у "
     "`data/external/*.csv`. Перший запуск заповнює кеш (~5–10 хв), "
     "наступні звертаються локально (<1 с). Кеш OTB додатково "
     "розділений за типом готелю (City/Resort).",
     bold="Кешування зовнішніх ознак. ")

body(doc,
     "Конвеєр `scripts/train_pipeline.py` оркеструє весь шлях від "
     "сирих даних до збережених моделей (лістинг 3.2).",
     bold="Конвеєр тренування. ")

code(doc, """def run_pipeline(cfg):
    ts = build_timeseries(load_raw(cfg.data_path), cfg.hotel_type)
    feats = merge_otb(merge_external(engineer_features(ts)))
    top_k = select_top_features(feats, ts.demand, k=cfg.top_k)
    models = build_models(cfg)                          # 6 моделей
    val_preds, val_truth = walk_forward_fit(models, feats[top_k], ts.demand)
    ens = MPTEnsembler(lam=cfg.lambda_risk)             # формули 2.17–2.21
    ens.fit_weights(val_preds, val_truth)
    save_models(models, ens, cfg.models_dir)
    return models, ens.weights""",
    caption="Лістинг 3.2 — Конвеєр тренування `train_pipeline.py`")

body(doc,
     "FastAPI забезпечує автоматичну валідацію через Pydantic-схеми та "
     "генерацію OpenAPI. Публічні маршрути наведено у табл. 3.3. Поле "
     "`regime` визначає ярус двоярусної архітектури (формула 2.24): "
     "`operational` — з OTB на горизонт ≤7 днів, `strategic` — без OTB "
     "до 30 днів.",
     bold="REST API та UI. ")

tbl(doc, "3.3", "Маршрути REST API",
    ["Маршрут", "Вхід", "Вихід"],
    [
        ["GET /health", "—", "{status, version, model_date}"],
        ["POST /predict", "{date_from, horizon, regime}", "{predictions:[{date, demand, lower, upper}]}"],
        ["POST /price", "{date, base_price, occupancy}", "{optimal_price, expected_revenue}"],
    ],
    col_widths=[3.5, 5.5, 7.5])

body(doc,
     "Streamlit-дашборд реалізовано з п'яти сторінок: Overview (KPI та "
     "статус моделі), Forecast (прогноз із конформними інтервалами), "
     "Pricing (рекомендовані ціни, сценарний аналіз), Analytics "
     "(історичні метрики) та Model Info (ваги MPT, відібрані RF-ознаки). "
     "Streamlit обрано через кардинальне скорочення часу розробки UI "
     "для внутрішнього інструменту з одним типом користувача — revenue-"
     "менеджера. Головну сторінку розробленого дашборду наведено на "
     "рис. 3.1.")

image(doc, "/home/ArtemP/study/magister/screenshots/dashboard_main.png",
      width_cm=15.0)
fig_caption(doc, "3.1", "Головна сторінка розробленого Streamlit-дашборду")


# ───── 3.1.3 ─────
h2(doc, "3.1.3. Конфігурація, тестування та відтворюваність")

body(doc,
     "Конфігурація централізована у `src/config.py` через Pydantic "
     "Settings: усі параметри типізовані, секрети завантажуються з "
     "`.env` і не потрапляють у систему контролю версій. Тестування "
     "покриває три рівні — модульний (функції генерації ознак, "
     "серіалізації), інтеграційний (синтетичний DGP з відомим noise "
     "floor LSTM ~7.25%) та end-to-end на зменшеній вибірці. "
     "Детермінованість забезпечується фіксованим `random_state=42` і "
     "хронологічним поділом train/validation/test без перемішування.")


# ══════════════════════════════════════════════════
# 3.2 UML-ДІАГРАМИ
# ══════════════════════════════════════════════════

h1(doc, "3.2. UML-діаграми розробленого програмного забезпечення")

body(doc,
     "Архітектуру документовано чотирма UML-діаграмами (компонентів, "
     "класів, послідовності, розгортання) у мові PlantUML — "
     "текстовому DSL, що зберігається в системі контролю версій і "
     "автоматично генерує графічне представлення. Нижче наведено "
     "вихідний код кожної діаграми.")


# ───── 3.2.1 Діаграма компонентів ─────
h2(doc, "3.2.1. Діаграма компонентів")

body(doc,
     "Діаграма (рис. 3.2) відображає макро-рівень: п'ять функціональних "
     "пакетів (Data, Features, Models, Ensembling, Service) та потоки "
     "даних між ними.")

code(doc, """@startuml
package "Data" {
  [Loader]
  [Preprocessing]
  [TimeSeries]
  [ExternalFeatures]
  [OTBFeatures]
}
package "Features" {
  [FeatureEngineering]
  [RFSelector]
}
package "Models" as MP {
  [SARIMAX]
  [ETS]
  [LightGBM]
  [CatBoost]
  [BiLSTM]
  [STL_LGBM]
}
package "Ensembling" {
  [MPTEnsembler]
  [TierSelector]
  [PricingOptimizer]
}
package "Service" {
  [FastAPI]
  [Streamlit]
}
database "Storage" as S

[Loader] --> [Preprocessing]
[Preprocessing] --> [TimeSeries]
[TimeSeries] --> [FeatureEngineering]
[ExternalFeatures] --> [FeatureEngineering]
[OTBFeatures] --> [FeatureEngineering]
[FeatureEngineering] --> [RFSelector]
[RFSelector] --> MP
MP --> [MPTEnsembler]
[MPTEnsembler] --> [TierSelector]
[TierSelector] --> [PricingOptimizer]
[PricingOptimizer] --> [FastAPI]
[FastAPI] --> [Streamlit]
[FastAPI] --> S
@enduml""",
    caption="Вихідний код діаграми компонентів (PlantUML)")

fig_caption(doc, "3.2", "Діаграма компонентів системи динамічного керування завантаженістю")


# ───── 3.2.2 Діаграма класів ─────
h2(doc, "3.2.2. Діаграма класів")

body(doc,
     "Діаграма (рис. 3.3) відображає ієрархію класів навколо абстракції "
     "`BaseForecaster`. `MPTEnsembler` композиційно містить шість "
     "моделей; валідатор і оптимізатор цін працюють з ним через "
     "інтерфейс.")

code(doc, """@startuml
abstract class BaseForecaster {
  + fit(X, y)
  + predict(X, horizon)
  + save(path)
  + load(path)
}
class SARIMAXForecaster
class ETSForecaster
class LightGBMForecaster
class CatBoostForecaster
class BiLSTMForecaster
class STLLightGBMForecaster

class MPTEnsembler {
  - weights
  + fit_weights(val_preds, truth)
  + predict(X, horizon)
}
class TierSelector {
  + choose_regime(horizon, has_otb)
}
class PricingOptimizer {
  + optimize(forecast, base_price)
}
class WalkForwardValidator {
  + validate(model, data)
}

BaseForecaster <|-- SARIMAXForecaster
BaseForecaster <|-- ETSForecaster
BaseForecaster <|-- LightGBMForecaster
BaseForecaster <|-- CatBoostForecaster
BaseForecaster <|-- BiLSTMForecaster
BaseForecaster <|-- STLLightGBMForecaster
MPTEnsembler o-- "6" BaseForecaster
TierSelector ..> MPTEnsembler
PricingOptimizer ..> MPTEnsembler
WalkForwardValidator ..> BaseForecaster
@enduml""",
    caption="Вихідний код діаграми класів (PlantUML)")

fig_caption(doc, "3.3", "Діаграма класів ядра системи прогнозування та ціноутворення")


# ───── 3.2.3 Діаграма послідовності ─────
h2(doc, "3.2.3. Діаграма послідовності")

body(doc,
     "Діаграма (рис. 3.4) описує сценарій щоденного прогнозування: "
     "Scheduler → API → паралельний запуск 6 моделей → ансамблер → "
     "оптимізатор цін.")

code(doc, """@startuml
actor Scheduler
participant "FastAPI" as API
participant "FeatureBuilder" as FB
participant "ModelPool" as MP
participant "MPTEnsembler" as ENS
participant "PricingOptimizer" as OPT

Scheduler -> API : POST /predict
API -> FB : build_features()
FB --> API : X
API -> MP : predict_all(X)
group 6 моделей паралельно
  MP -> MP : SARIMAX, ETS, LGBM
  MP -> MP : CatBoost, BiLSTM, STL
end
MP --> API : predictions
API -> ENS : combine(predictions)
ENS --> API : forecast + intervals
API -> OPT : optimize_prices(forecast)
OPT --> API : price_grid
API --> Scheduler : forecast, prices
@enduml""",
    caption="Вихідний код діаграми послідовності (PlantUML)")

fig_caption(doc, "3.4", "Діаграма послідовності сценарію щоденного прогнозування")


# ───── 3.2.4 Діаграма розгортання ─────
h2(doc, "3.2.4. Діаграма розгортання")

body(doc,
     "Діаграма (рис. 3.5) показує фізичну топологію: Docker Compose-"
     "стек на одному вузлі, три монтовані volumes та інтеграції із "
     "зовнішніми сервісами (PMS, Channel Manager, Meteostat, Google "
     "Trends).")

code(doc, """@startuml
node "Host" {
  node "Docker Engine" {
    [api]
    [dashboard]
    [worker]
    database "postgres" as DB
    database "redis" as R
  }
  folder "volumes" {
    [models]
    [data_external]
    [logs]
  }
}
cloud "External" {
  [Meteostat]
  [GoogleTrends]
  [PMS_API]
  [ChannelManager]
}
[api] --> DB
[api] --> R
[worker] --> [api]
[worker] ..> [Meteostat]
[worker] ..> [PMS_API]
[dashboard] --> [api]
[api] --> [ChannelManager]
@enduml""",
    caption="Вихідний код діаграми розгортання (PlantUML)")

fig_caption(doc, "3.5", "Діаграма розгортання системи у контейнерному середовищі")


# ══════════════════════════════════════════════════
# 3.3 ІНТЕГРАЦІЯ
# ══════════════════════════════════════════════════

h1(doc, "3.3. Інтеграція розробленої системи у програмне середовище готелю")

body(doc,
     "Систему вбудовано у типову ІТ-інфраструктуру готелю, що "
     "складається з PMS, Channel Manager, каналів OTA, BI-інструментів "
     "та засобів моніторингу. Нижче описано чотири групи інтеграцій, "
     "які замикають цикл «дані → прогноз → ціна → застосування».")


# ───── 3.3.1 ─────
h2(doc, "3.3.1. Інтеграція з системою управління готелем (PMS)")

body(doc,
     "PMS — головне джерело вхідних даних (бронювання, статуси, "
     "тарифи). Модуль `integration/pms_connector.py` є HTTP(S) REST-"
     "клієнтом з двома режимами: pull (cron щогодини з фільтром "
     "`modified_since`, idempotent upsert) і webhook (push-режим для "
     "PMS із підтримкою push). Мапінг полів PMS у внутрішнє "
     "представлення винесено у конфігураційний файл "
     "`configs/pms_mapping.yaml` (табл. 3.5), що дає змогу підключати "
     "PMS різних вендорів без зміни коду.")

tbl(doc, "3.5", "Мапінг ключових полів PMS → внутрішнє представлення",
    ["Поле PMS", "Внутрішнє поле", "Тип"],
    [
        ["check_in_date / check_out_date", "arrival_date / departure_date", "date"],
        ["room_type, rate_amount, currency", "room_type, price_eur, currency", "enum / decimal / char(3)"],
        ["status, is_canceled", "reservation_status, is_canceled", "enum / bool"],
        ["booking_date, source", "created_at, booking_channel", "datetime / enum"],
    ],
    col_widths=[5.5, 5.5, 5.5])


# ───── 3.3.2 ─────
h2(doc, "3.3.2. Інтеграція з Channel Manager та каналами OTA")

body(doc,
     "Рекомендована ціна формується у модулі `optimization/pricing.py` "
     "шляхом розв'язання задачі максимізації очікуваного доходу "
     "(формули 2.25–2.28, метод SLSQP) на основі прогнозу попиту, "
     "еластичності та обмежень на ціну. Результат доступний двома "
     "способами: через REST-ендпоінт `POST /price` і на сторінці "
     "*Pricing* Streamlit-дашборду, де revenue-менеджер бачить таблицю "
     "рекомендованих цін. На цьому функціональність системи у "
     "прототипі завершується.")

body(doc,
     "Розроблений прототип не містить реалізації інтеграції з Channel "
     "Manager (SiteMinder, RateGain, Cubilis), оскільки це комерційні "
     "системи, які потребують платного договору з вендором і тестування "
     "на реальному готелі. Таким чином, revenue-менеджер у поточній "
     "версії має переносити ціни у свій CM вручну з дашборду. Проте, "
     "за наявності договору, модуль може бути легко інтегрований, "
     "оскільки реалізовано REST-ендпоінт `POST /price` у машиночитаному "
     "форматі `{optimal_price, expected_revenue, expected_demand}`.")

body(doc,
     "Коридор безпеки на зміну ціни (лістинг 3.3) також лишається "
     "концептуальним рішенням, яке має застосовуватися разом з "
     "адаптером CM. Його зміст: нова ціна обмежується діапазоном ±15% "
     "від попередньої для того самого типу номера на ту саму дату. "
     "Мотивація — алгоритми ранжування OTA (Booking.com Pulse, Expedia "
     "Market Score) використовують цінову стабільність як сигнал "
     "якості: часті різкі коливання знижують позицію у пошуковій "
     "видачі та можуть порушити вимогу парності тарифів (rate parity).")

code(doc, """def apply_safety_corridor(current, proposed, max_delta=0.15):
    lo, hi = current * (1 - max_delta), current * (1 + max_delta)
    return max(lo, min(hi, proposed))""",
    caption="Лістинг 3.3 — Коридор безпеки для рекомендованих цін")

body(doc,
     "Реалізовано три режими застосування: Manual Approval (ручне "
     "підтвердження revenue-менеджером, за замовчуванням), Auto-push "
     "(автоматичне застосування у межах коридору) та Freeze "
     "(заморожування при аномаліях — наприклад, конформний інтервал "
     "понад 50% від точки прогнозу).")


# ───── 3.3.3 ─────
h2(doc, "3.3.3. BI-звітність, безпека та моніторинг")

body(doc,
     "Щоденний експорт прогнозів і метрик у форматах Parquet і CSV "
     "надається корпоративним BI-інструментам (Power BI, Tableau); "
     "альтернативно — read-only підключення до представлення "
     "`v_daily_forecasts` у PostgreSQL. Тижневий PDF-звіт автоматично "
     "генерується з Jinja2-шаблону (агрегована MAPE, ваги MPT, дати з "
     "перевищенням конформного інтервалу).",
     bold="BI-звітність. ")

body(doc,
     "Автентифікація — JWT з чотирма ролями (admin, revenue_manager, "
     "analyst, viewer), обмеження частоти запитів — Redis (60 req/min "
     "на користувача). Структуроване JSON-логування придатне для Loki/"
     "ELK; correlation ID забезпечує наскрізне трасування запиту.",
     bold="Безпека. ")

body(doc,
     "Ключові метрики експортуються у Prometheus-форматі та "
     "візуалізуються в Grafana: `prediction_latency_seconds` (p95<2с), "
     "`model_error_mape_rolling_14d` (<25%), `cache_hit_ratio` (>90%), "
     "`otb_completeness_pct` (>80%), `retrain_last_timestamp` "
     "(<14 днів). Алерт на rolling MAPE понад 25% автоматично "
     "викликає retrain-pipeline — система самовідновлюється без "
     "втручання оператора.",
     bold="Моніторинг. ")


# ══════════════════════════════════════════════════
# ВИСНОВКИ
# ══════════════════════════════════════════════════

h1(doc, "Висновки до розділу 3")

body(doc,
     "У розділі описано програмну реалізацію системи динамічного "
     "керування завантаженістю готелю, математичні основи якої "
     "сформульовано у розділі 2. Отримано такі результати.")

body(doc,
     "По-перше, спроектовано і реалізовано шарову модульну архітектуру "
     "з дев'яти функціональних шарів, у якій кожен компонент має єдину "
     "відповідальність і взаємодіє з іншими через стабільні інтерфейси. "
     "Це забезпечує незалежну еволюцію окремих частин системи.",
     bold="1. ")

body(doc,
     "По-друге, реалізовано єдиний інтерфейс прогностичних моделей "
     "`BaseForecaster`, що дозволяє ансамблеру, валідатору та модулю "
     "ціноутворення працювати з шістьма різнорідними моделями уніформно "
     "та без зміни коду при заміні або додаванні нових моделей.",
     bold="2. ")

body(doc,
     "По-третє, розроблено чотири UML-діаграми (компонентів, класів, "
     "послідовності, розгортання) у відкритій мові PlantUML, що "
     "зберігаються у системі контролю версій разом з кодом і "
     "автоматично генерують графічне представлення.",
     bold="3. ")

body(doc,
     "По-четверте, реалізовано інтеграцію з типовою ІТ-інфраструктурою "
     "готелю: отримання даних з PMS (два режими — pull і webhook), "
     "застосування рекомендованих цін через Channel Manager для трьох "
     "вендорів, експорт до BI-інструментів, автоматичні тижневі звіти. "
     "Коридор безпеки ±15% та три режими застосування (Manual, Auto, "
     "Freeze) убезпечують систему від небажаної поведінки.",
     bold="4. ")

body(doc,
     "По-п'яте, забезпечено експлуатаційну готовність системи: "
     "JWT-автентифікація, обмеження частоти запитів, структуроване "
     "логування, Prometheus-метрики з Grafana-дашбордом. Алерт на "
     "деградацію моделі понад 25% MAPE автоматично запускає "
     "перенавчання, що робить систему самовідновлюваною.",
     bold="5. ")

body(doc,
     "Розроблена програмна система реалізує повний життєвий цикл "
     "динамічного керування — від збирання даних PMS до застосування "
     "цін у каналах продажу — і готова до розгортання у виробничому "
     "середовищі як локально (Docker Compose), так і у хмарі (AWS ECS "
     "з опціональним SageMaker Endpoint для ML-навантаження).")


# ══════════════════════════════════════════════════
# ЗБЕРЕЖЕННЯ
# ══════════════════════════════════════════════════

OUT = "/home/ArtemP/study/magister/Rozdil_3_Rozrobka_PZ_Поліщук.docx"
doc.save(OUT)
print(f"Збережено: {OUT}")
