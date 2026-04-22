"""
Генерація скелету Розділу 2 магістерської дисертації.
Формат відповідає Розділу 1 (Rozdil_1_Porivnyalniy_Analiz_Metodiv.docx).
"""
from docx import Document
from docx.shared import Pt, Cm, Emu, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
import copy


# ─── Formatting constants (matched from Chapter 1) ───
FONT_BODY = "Times New Roman"
SIZE_TITLE = Pt(16)       # Chapter title & Heading 1
SIZE_H2 = Pt(14)          # Heading 2 (subsections)
SIZE_BODY = Pt(12)        # Body text
SIZE_FORMULA = Pt(12)     # Formulas (italic, centered)
SIZE_TABLE = Pt(10)       # Table cells
LINE_SPACING = 1.15
SPACE_AFTER_BODY = Pt(6)
SPACE_BEFORE_H1 = Pt(15)
SPACE_AFTER_H1 = Pt(10)
SPACE_FORMULA = Pt(6)


def create_doc():
    doc = Document()

    # ─── Page setup (A4, margins matching Chapter 1) ───
    section = doc.sections[0]
    section.page_width = Cm(21)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2)
    section.bottom_margin = Cm(2)
    section.left_margin = Cm(3)
    section.right_margin = Cm(1.5)

    # ─── Default font ───
    style = doc.styles["Normal"]
    style.font.name = FONT_BODY
    style.font.size = SIZE_BODY
    style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    style.paragraph_format.line_spacing = LINE_SPACING
    style.paragraph_format.space_after = SPACE_AFTER_BODY

    # ─── Configure Heading styles ───
    for level, size in [("Heading 1", SIZE_TITLE), ("Heading 2", SIZE_H2)]:
        h = doc.styles[level]
        h.font.name = FONT_BODY
        h.font.size = size
        h.font.bold = True
        h.font.color.rgb = None  # black, not blue
        rpr = h.element.find(qn("w:rPr"))
        if rpr is not None:
            color_el = rpr.find(qn("w:color"))
            if color_el is not None:
                rpr.remove(color_el)
        h.paragraph_format.space_before = SPACE_BEFORE_H1
        h.paragraph_format.space_after = SPACE_AFTER_H1

    return doc


def add_title(doc, text, size=SIZE_TITLE):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.font.name = FONT_BODY
    run.font.size = size
    run.bold = True
    return p


def add_subtitle(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.font.name = FONT_BODY
    run.font.size = SIZE_H2
    run.italic = True
    p.paragraph_format.space_after = SPACE_AFTER_H1
    return p


def h1(doc, text):
    p = doc.add_heading(text, level=1)
    for run in p.runs:
        run.font.name = FONT_BODY
        run.font.size = SIZE_TITLE
        run.font.color.rgb = RGBColor(0, 0, 0)
    return p


def h2(doc, text):
    p = doc.add_heading(text, level=2)
    for run in p.runs:
        run.font.name = FONT_BODY
        run.font.size = SIZE_H2
        run.font.color.rgb = RGBColor(0, 0, 0)
    return p


def body(doc, text, bold_prefix=None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = LINE_SPACING
    p.paragraph_format.space_after = SPACE_AFTER_BODY
    if bold_prefix:
        run_b = p.add_run(bold_prefix)
        run_b.font.name = FONT_BODY
        run_b.font.size = SIZE_BODY
        run_b.bold = True
        run_t = p.add_run(text)
        run_t.font.name = FONT_BODY
        run_t.font.size = SIZE_BODY
    else:
        run = p.add_run(text)
        run.font.name = FONT_BODY
        run.font.size = SIZE_BODY
    return p


def thesis(doc, text):
    """Тезисний пункт — курсивом, сірим, з маркером '→'"""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = LINE_SPACING
    p.paragraph_format.space_after = SPACE_AFTER_BODY
    run = p.add_run(f"    {text}")
    run.font.name = FONT_BODY
    run.font.size = SIZE_BODY
    run.italic = True
    run.font.color.rgb = RGBColor(80, 80, 80)
    return p


def formula(doc, text, number):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = SPACE_FORMULA
    p.paragraph_format.space_after = SPACE_FORMULA
    run = p.add_run(f"{text}")
    run.font.name = FONT_BODY
    run.font.size = SIZE_FORMULA
    run.italic = True
    # Add formula number right-aligned via tab
    run2 = p.add_run(f"\t({number})")
    run2.font.name = FONT_BODY
    run2.font.size = SIZE_FORMULA
    run2.italic = False
    return p


def figure_placeholder(doc, number, caption):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(12)
    run = p.add_run(f"[Рисунок {number} — {caption}]")
    run.font.name = FONT_BODY
    run.font.size = SIZE_BODY
    run.italic = True
    run.font.color.rgb = RGBColor(120, 120, 120)
    return p


def add_table(doc, headers, rows, caption_num, caption_text):
    # Caption before table
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    run = p.add_run(f"Таблиця {caption_num} — {caption_text}")
    run.font.name = FONT_BODY
    run.font.size = SIZE_TABLE
    run.italic = True

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"

    # Header row
    for i, h_text in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = ""
        p = cell.paragraphs[0]
        run = p.add_run(h_text)
        run.font.name = FONT_BODY
        run.font.size = SIZE_TABLE
        run.bold = True
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # Data rows
    for r_idx, row_data in enumerate(rows):
        for c_idx, val in enumerate(row_data):
            cell = table.rows[r_idx + 1].cells[c_idx]
            cell.text = ""
            p = cell.paragraphs[0]
            run = p.add_run(str(val))
            run.font.name = FONT_BODY
            run.font.size = SIZE_TABLE
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_paragraph()  # spacing after table
    return table


def tier_marker(doc, tier_text):
    """Маркер тіру: [Tier 1 — pickup] або [Tier 2 — demand] або [Спільне]"""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = p.add_run(f"[{tier_text}]")
    run.font.name = FONT_BODY
    run.font.size = Pt(11)
    run.bold = True
    run.font.color.rgb = RGBColor(0, 100, 0) if "Спільне" in tier_text else (
        RGBColor(0, 0, 150) if "Tier 1" in tier_text else RGBColor(150, 0, 0)
    )
    p.paragraph_format.space_after = Pt(2)
    return p


# ═══════════════════════════════════════════════════════════
# BUILD DOCUMENT
# ═══════════════════════════════════════════════════════════

doc = create_doc()

# ─── Chapter Title ───
doc.add_paragraph()  # spacer
add_title(doc, "Розділ 2")
add_title(doc, "РОЗРОБКА МОДЕЛІ ПРОГНОЗУВАННЯ ПОПИТУ")
add_title(doc, "ТА ОПТИМІЗАЦІЇ ЦІНОУТВОРЕННЯ")
add_subtitle(doc, "Формальна специфікація двоярусної системи")

# ═══════════════════════════════════════════════════════════
# 2.1 ФОРМАЛЬНА ПОСТАНОВКА ЗАДАЧІ
# ═══════════════════════════════════════════════════════════

h1(doc, "2.1. Формальна постановка задачі")

# --- 2.1.1 ---
h2(doc, "2.1.1. Визначення попиту та два класи задач прогнозування")

body(doc, "Визначення попиту. ", bold_prefix="")
thesis(doc, "Попит d_t визначається як кількість фактичних заїздів (Check-Out) у день t, "
       "що виключає no-shows (~1.6%). Обґрунтувати чому Check-Out, а не is_canceled=0.")

formula(doc, "d_t = |{b \u2208 B : arrival(b) = t, status(b) = \"Check-Out\"}|", "2.1")

body(doc, "Задача A — Demand Forecasting (прогнозування попиту).", bold_prefix="")
thesis(doc, "Прогноз \"з нуля\" за історичним рядом та зовнішніми ознаками. "
       "Горизонт H \u2208 {7, 30}. Застосування: стратегічне планування. "
       "Посилання: Ampountolas (2021, 2025), Pereira & Cerqueira (2022).")

formula(doc, "f_A : \u211d^{T\u00d7p} \u2192 \u211d^H,  min E[MAPE(d_{T+1:T+H}, f_A(d_{1:T}, x_{1:T}))]", "2.2")

body(doc, "Задача B — Pickup Forecasting (уточнення прогнозу за OTB-даними).", bold_prefix="")
thesis(doc, "Уточнення прогнозу з використанням On-the-Books (поточних бронювань). "
       "Горизонт H = 7 (OTB інформативний лише на короткому горизонті). "
       "Застосування: оперативне ціноутворення, розселення. "
       "Посилання: Viverit et al. (2023), Lee (1990).")
thesis(doc, "КЛЮЧОВЕ: OTB(T,d) — це часткова інформація (кореляція 0.987\u21920.944), "
       "а не відповідь. Модель має передбачити скасування (~36%), нові бронювання, no-shows.")

formula(doc, "f_B : \u211d^{T\u00d7p} \u00d7 \u211d^H \u2192 \u211d^H,  min E[MAPE(d_{T+1:T+H}, f_B(d_{1:T}, x_{1:T}, OTB_{1:H}))]", "2.3")

thesis(doc, "Зв\u2019язок задач: обидві розв\u2019язуються одним MPT6 ансамблем з різними "
       "наборами ознак та вагами \u2192 Two-Tier архітектура.")

# --- 2.1.2 ---
h2(doc, "2.1.2. Задача оптимізації ціноутворення")

thesis(doc, "Формалізувати як задачу нелінійного програмування (NLP). "
       "D_base береться з Tier 1 (pickup) для оперативних або Tier 2 (demand) для стратегічних цін.")

formula(doc, "max R = \u2211_s \u2211_t P_{st} \u00b7 D_{st}(P_{st})", "2.4")
formula(doc, "s.t.:  \u2211_t D_{st} \u2264 C_s \u00b7 H,   P^{min}_s \u2264 P_{st} \u2264 P^{max}_s", "2.5")

# --- 2.1.3 ---
h2(doc, "2.1.3. Цілі та критерії успіху")

thesis(doc, "Demand forecasting (Tier 2): MAPE < 20% на 7-day, < 25% на 30-day "
       "(industry benchmark: MyLighthouse 15\u201325% для 28-day).")
thesis(doc, "Pickup forecasting (Tier 1): MAPE < 10% на 7-day з OTB; "
       "ML-компонент повинен покращити OTB-baseline (\u224812%) \u2265 3 п.п.")
thesis(doc, "Допоміжні метрики: WAPE, MASE, conformal coverage \u2265 90%.")
thesis(doc, "Обґрунтувати: чому 20% а не 14.2% (початкова ціль стосувалась single-model; "
       "реалістичний benchmark для ансамблю без OTB — 18\u201322% за літературою).")

add_table(doc,
    ["Позначення", "Опис", "Розмірність"],
    [
        ["d_t", "Попит (фактичні заїзди) в день t", "номерів/день"],
        ["H", "Горизонт прогнозування", "7 або 30 днів"],
        ["OTB(T,d)", "On-the-Books: активні бронювання на T+d станом на T", "номерів"],
        ["f_A, f_B", "Моделі прогнозування (demand / pickup)", "\u211d^H"],
        ["w_i", "Вага i-ї моделі в ансамблі", "[0, 1]"],
        ["P_{st}", "Ціна номера типу s в день t", "\u20ac"],
        ["D_{st}(P)", "Функція попиту від ціни", "номерів"],
        ["\u03b5_s", "Цінова еластичність попиту типу s", "< 0"],
        ["C_s", "Ємність (кількість номерів типу s)", "номерів"],
        ["...", "...", "..."],
    ],
    "2.1", "Зведена таблиця позначень"
)

add_table(doc,
    ["Критерій", "Tier 1 (pickup, +OTB)", "Tier 2 (demand, без OTB)"],
    [
        ["Горизонт", "7 днів", "7\u201330 днів"],
        ["Цільовий MAPE", "< 10%", "< 20% (7d), < 25% (30d)"],
        ["ML vs baseline", "ML краще OTB-only \u2265 3 п.п.", "MPT краще Naive"],
        ["Conformal coverage", "\u2265 90%", "\u2265 90%"],
        ["Застосування", "Оперативне ціноутворення", "Стратегічне планування"],
    ],
    "2.2", "Цілі та критерії успіху для кожного тіру"
)


# ═══════════════════════════════════════════════════════════
# 2.2 КОНВЕЄР ОБРОБКИ ДАНИХ
# ═══════════════════════════════════════════════════════════

h1(doc, "2.2. Конвеєр обробки даних та інженерія ознак")

# --- 2.2.1 ---
h2(doc, "2.2.1. Агрегація бронювань у часовий ряд")
tier_marker(doc, "Спільне для обох тірів")

thesis(doc, "119 390 бронювань \u2192 793 денних точки (липень 2015 \u2014 серпень 2017).")
thesis(doc, "Агреговані ознаки: demand (count Check-Out), ADR (середній тариф), "
       "cancellation_rate, avg_lead_time, total_bookings.")
thesis(doc, "Обробка пропусків: дні без бронювань \u2192 demand = 0 (zero-fill).")
thesis(doc, "Видалення аномалій: описати критерії (IQR або domain-based).")

# --- 2.2.2 ---
h2(doc, "2.2.2. Інженерія часових ознак")
tier_marker(doc, "Спільне для обох тірів")

body(doc, "Лагові ознаки.", bold_prefix="")
formula(doc, "x_t^{lag-k} = d_{t-k},   k \u2208 {1, 7, 14, 21, 28}", "2.6")

body(doc, "Ковзні статистики.", bold_prefix="")
formula(doc, "x_t^{mean-w} = (1/w) \u2211_{i=0}^{w-1} d_{t-i},   w \u2208 {7, 14, 28}", "2.7")
formula(doc, "x_t^{std-w} = std(d_{t-w+1}, ..., d_t)", "2.8")

body(doc, "Експоненціально зважене ковзне середнє (EWMA).", bold_prefix="")
formula(doc, "EWMA_t = \u03b1 \u00b7 d_t + (1 - \u03b1) \u00b7 EWMA_{t-1},   \u03b1 = 2/(w+1)", "2.9")

body(doc, "Momentum та волатильність.", bold_prefix="")
formula(doc, "\u0394_t^k = d_t - d_{t-k}   (momentum)", "2.10")

body(doc, "Fourier-кодування циклічності.", bold_prefix="")
formula(doc, "x_t^{sin} = sin(2\u03c0 \u00b7 c_t / P),   x_t^{cos} = cos(2\u03c0 \u00b7 c_t / P),   P \u2208 {7, 12}", "2.11")

thesis(doc, "Пояснити: P=7 для тижневої сезонності (day_of_week), "
       "P=12 для річної (month). c_t \u2014 відповідний індекс.")

# --- 2.2.3 ---
h2(doc, "2.2.3. Зовнішні ознаки")
tier_marker(doc, "Спільне для обох тірів")

thesis(doc, "Погода (Open-Meteo API): temperature_mean, precipitation_sum, sunshine_hours "
       "для Лісабона (38.72\u00b0N, 9.14\u00b0W) та Алгарве (37.02\u00b0N, 7.93\u00b0W).")
thesis(doc, "Google Trends: пошуковий індекс 'hotel lisbon'. "
       "Cubic spline інтерполяція з тижневої до денної частоти. "
       "RF обрав trends_hotel_lisbon як зовнішній leading indicator.")
thesis(doc, "Свята сусідніх країн (ES, UK, DE, FR): binary is_foreign_holiday, "
       "days_to_nearest_foreign_holiday, days_after_foreign_holiday.")

# --- 2.2.4 ---
h2(doc, "2.2.4. On-the-Books (OTB) ознаки")
tier_marker(doc, "Tier 1 \u2014 ВИКЛЮЧНО pickup forecasting")

thesis(doc, "Ці ознаки використовуються ВИКЛЮЧНО в Tier 1 (pickup forecasting). "
       "В Tier 2 (demand forecasting) OTB-ознаки не включаються.")

body(doc, "Формальне визначення OTB:", bold_prefix="")
formula(doc, "OTB(T, d) = |{b \u2208 B : booking_date(b) \u2264 T \u2227 arrival(b) = T+d \u2227 active(b, T)}|", "2.12")

thesis(doc, "де active(b, T) = NOT(is_canceled(b) AND cancel_date(b) \u2264 T).")
thesis(doc, "9 ознак: otb_d1, ..., otb_d7 (по-денний OTB), "
       "otb_7d_sum = \u2211 OTB(T,d), otb_pickup_7d = otb_7d_sum(T) - otb_7d_sum(T-7).")

formula(doc, "otb\\_7d\\_sum_T = \u2211_{d=1}^{7} OTB(T, d)", "2.13")

body(doc, "Інформаційний зміст OTB.", bold_prefix="")
thesis(doc, "OTB \u2014 часткова інформація, а не кінцева відповідь: "
       "coverage = 95.3% (d+1) \u2192 85.1% (d+7); кореляція r = 0.987 \u2192 0.944.")
thesis(doc, "OTB-only baseline: ~12.10% MAPE. ML-компонент повинен значущо покращити.")

body(doc, "Часова коректність.", bold_prefix="")
thesis(doc, "Гарантія: booking_date(b) \u2264 T виключає будь-яку інформацію з майбутнього. "
       "Детальне доведення: Розділ 4 (Ablation study, 6 експериментів).")

body(doc, "Ретроспективна реконструкція.", bold_prefix="")
thesis(doc, "OTB обчислені з полів booking_date та reservation_status_date датасету. "
       "У промисловому впровадженні ці дані отримуються з PMS у реальному часі.")

figure_placeholder(doc, "2.1",
    "Конвеєр обробки даних з розгалуженням: спільні ознаки \u2192 [Tier 2] "
    "та спільні + OTB \u2192 [Tier 1]")

add_table(doc,
    ["Ознака", "Формула / Джерело", "Категорія", "Тір"],
    [
        ["demand_lag_1", "d_{t-1}", "Лаг", "Спільна"],
        ["demand_lag_7", "d_{t-7}", "Лаг", "Спільна"],
        ["demand_rolling_mean_7", "(1/7)\u2211 d_{t-i}", "Ковзне середнє", "Спільна"],
        ["demand_ewma_7", "\u03b1\u00b7d_t + (1-\u03b1)\u00b7EWMA_{t-1}", "EWMA", "Спільна"],
        ["is_holiday", "Portugal calendar", "Зовнішня", "Спільна"],
        ["trends_hotel_lisbon", "Google Trends API", "Зовнішня", "Спільна"],
        ["temperature_mean", "Open-Meteo API", "Погода", "Спільна"],
        ["otb_d1", "OTB(T, 1)", "OTB", "Тільки Tier 1"],
        ["otb_d2", "OTB(T, 2)", "OTB", "Тільки Tier 1"],
        ["otb_7d_sum", "\u2211 OTB(T, d)", "OTB", "Тільки Tier 1"],
        ["...", "...", "...", "..."],
    ],
    "2.3", "Повний перелік ознак з маркуванням тіру"
)


# ═══════════════════════════════════════════════════════════
# 2.3 ВІДБІР ОЗНАК
# ═══════════════════════════════════════════════════════════

h1(doc, "2.3. Відбір ознак на основі Random Forest")
tier_marker(doc, "Спільне (два режими: з OTB та без)")

thesis(doc, "Мета: зменшити розмірність з 50+ ознак до top-K=12 для кожного тіру.")

body(doc, "Impurity-based importance.", bold_prefix="")
formula(doc, "Imp(j, T) = \u2211_n p(n) \u00b7 \u0394I(n),  де n \u2014 вузли з розщепленням за ознакою j", "2.14")
formula(doc, "I(j) = (1/B) \u2211_{b=1}^{B} Imp(j, T_b),   B = 200 дерев", "2.15")

thesis(doc, "Selection rule: top-K=12 за I(j). Cross-validation (5-fold) для стабільності відбору.")
thesis(doc, "Force-inclusion доменних ознак: is_holiday, days_to_next_holiday, days_after_holiday "
       "\u2014 RF може недооцінити сезонні ознаки на короткому ряді (793 дні).")

body(doc, "Два режими відбору:", bold_prefix="")
thesis(doc, "Tier 1 (+OTB): otb_d1, otb_d2 витісняють demand_lag_21 та trends \u2014 "
       "OTB має найвищу importance.")
thesis(doc, "Tier 2 (без OTB): лаги (lag_1, lag_7) та ковзні статистики домінують.")

add_table(doc,
    ["Параметр", "Значення"],
    [
        ["n_estimators", "200"],
        ["max_depth", "15"],
        ["min_samples_split", "5"],
        ["max_features", "12 (top-K)"],
        ["random_state", "42"],
        ["CV", "5-fold"],
    ],
    "2.4", "Гіперпараметри Random Forest для відбору ознак"
)


# ═══════════════════════════════════════════════════════════
# 2.4 МАТЕМАТИЧНІ МОДЕЛІ
# ═══════════════════════════════════════════════════════════

h1(doc, "2.4. Математичні моделі прогнозування")

thesis(doc, "Всі 6 моделей навчаються та валідуються в обох режимах \u2014 з OTB та без. "
       "Архітектура ідентична; відрізняється лише набір вхідних ознак.")

# --- 2.4.1 SARIMAX ---
h2(doc, "2.4.1. SARIMAX(1,1,1)(1,1,1)\u2087")

thesis(doc, "Univariate + calendar exogenous. Не використовує OTB.")
formula(doc, "\u03a6_P(B^s) \u00b7 \u03c6_p(B) \u00b7 \u2207^d \u00b7 \u2207_s^D \u00b7 y_t = \u0398_Q(B^s) \u00b7 \u03b8_q(B) \u00b7 \u03b5_t + \u03b2\u2032x_t", "2.16")

thesis(doc, "де s=7 (тижнева сезонність), p=d=q=1, P=D=Q=1.")
thesis(doc, "Exogenous x_t = (is_holiday, days_to_next_holiday, days_after_holiday).")
thesis(doc, "Estimation: Maximum Likelihood via Kalman filter.")
thesis(doc, "Роль в ансамблі: стабільний baseline; вага Tier 2 ~11%, Tier 1 ~1%.")

# --- 2.4.2 ETS ---
h2(doc, "2.4.2. ETS (Holt-Winters, адитивна модель із демпфованим трендом)")

thesis(doc, "Univariate. Не використовує жодних exogenous.")
formula(doc, "y_t = l_{t-1} + \u03c6 \u00b7 b_{t-1} + s_{t-7} + \u03b5_t   (observation)", "2.17")
formula(doc, "l_t = l_{t-1} + \u03c6 \u00b7 b_{t-1} + \u03b1 \u00b7 \u03b5_t   (level)", "2.18")
formula(doc, "b_t = \u03c6 \u00b7 b_{t-1} + \u03b2 \u00b7 \u03b5_t   (damped trend)", "2.19")
formula(doc, "s_t = s_{t-7} + \u03b3 \u00b7 \u03b5_t   (seasonal, period=7)", "2.20")

thesis(doc, "Damped trend (\u03c6 < 1) запобігає екстраполяції тренду на короткому ряді.")
thesis(doc, "Роль: комплементарний до SARIMAX; вага Tier 2 ~12%, Tier 1 ~2%.")

# --- 2.4.3 LightGBM ---
h2(doc, "2.4.3. LightGBM (Direct Multi-Output)")

thesis(doc, "Histogram-based gradient boosting. Приймає OTB як табличні features.")
formula(doc, "\u0177_{t+d} = f_d(x_t),   d = 1,...,7   (7 незалежних LGBMRegressor)", "2.21")

thesis(doc, "Objective: MAPE. n_estimators=300, max_depth=7, learning_rate=0.05, "
       "num_leaves=31, subsample=0.8, colsample_bytree=0.8.")
thesis(doc, "Роль: вага Tier 2 ~0% (без OTB не конкурентний), Tier 1 ~31% (ефективний з OTB).")

# --- 2.4.4 CatBoost ---
h2(doc, "2.4.4. CatBoost (Direct Multi-Output)")

thesis(doc, "Ordered Boosting для зменшення target leakage при навчанні. "
       "Symmetric trees, L2-regularization (l2_leaf_reg=3.0).")
formula(doc, "\u0177_{t+d} = g_d(x_t),   d = 1,...,7   (7 незалежних CatBoostRegressor)", "2.22")

thesis(doc, "iterations=500, depth=6, learning_rate=0.05, subsample=0.8.")
thesis(doc, "Роль: НАЙВИЩА вага в Tier 1 ~67.5% (OTB-домінований); в Tier 2 ~30%.")

# --- 2.4.5 LSTM ---
h2(doc, "2.4.5. Bidirectional LSTM з Residual Correction")

thesis(doc, "Архітектура (математичний опис gates \u2014 див. секцію 1.2.3 Розділу 1):")
body(doc, "Input(W, F) \u2192 BiLSTM(128) \u2192 Dropout(0.3) \u2192 BiLSTM(64) \u2192 Dropout(0.3) \u2192 Dense(32, ReLU) \u2192 Dense(H)")
thesis(doc, "W=14 (window), F=|selected features|, H=7 (horizon).")

body(doc, "Функція втрат \u2014 Huber loss:", bold_prefix="")
formula(doc, "L_\u03b4(a) = { 0.5a\u00b2,  |a| \u2264 \u03b4;   \u03b4(|a| - 0.5\u03b4),  |a| > \u03b4 },   \u03b4 = 0.3", "2.23")

thesis(doc, "Huber loss \u2014 робастна альтернатива MSE: квадратична поблизу нуля, "
       "лінійна для великих помилок. \u03b4=0.3 обрано grid search.")

body(doc, "Residual Correction (RC):", bold_prefix="")
formula(doc, "\u0177_corrected = \u0177 + \u03b1 \u00b7 median(residuals_{bucket}),   bucket = (season, is_weekend),   \u03b1 = 0.5", "2.24")

thesis(doc, "Регуляризація: L2(1e-4), Dropout(0.3), EarlyStopping(patience=20), "
       "ReduceLROnPlateau(patience=10, factor=0.5).")
thesis(doc, "Optimizer: Adam(lr=0.001), epochs=150 (з early stopping).")
thesis(doc, "Роль: вага Tier 2 ~26% (часові залежності); Tier 1 ~0% "
       "(OTB не допомагає LSTM: +0.67 п.п. деградації).")

figure_placeholder(doc, "2.2",
    "Архітектура Bidirectional LSTM: layer-by-layer з розмірностями тензорів "
    "(Input[14\u00d7F] \u2192 BiLSTM[14\u00d7256] \u2192 ... \u2192 Dense[7])")

# --- 2.4.6 STL + LightGBM ---
h2(doc, "2.4.6. STL + LightGBM (декомпозиція + моделювання залишку)")

formula(doc, "d_t = S_t + T_t + R_t   (STL decomposition, period=7, robust=True)", "2.25")

thesis(doc, "Сезонний прогноз: S\u0302_{t+d} = S_{T + (d mod 7)} (тайлінг останнього сезонного тижня).")
thesis(doc, "Deseasonalized прогноз: R\u0302_{t+d} = h_d(x_t) via LightGBM.")

formula(doc, "d\u0302_{t+d} = S\u0302_{t+d} + R\u0302_{t+d}", "2.26")

thesis(doc, "Роль: Tier 2 ~21% (explicit seasonal handling), Tier 1 ~0%.")

# --- 2.4.7 TFT ---
h2(doc, "2.4.7. Обґрунтування невключення Temporal Fusion Transformer (TFT)")

thesis(doc, "TFT потребує >3 років денних даних для ефективного навчання attention-механізмів "
       "(Rojas & Jatowt, 2025: 5 років; Lim et al., 2021: 3.5 років).")
thesis(doc, "Датасет: 793 дні (~2.2 роки), initial train = 400 днів \u2014 "
       "критично мало для multi-head attention з temporal encoding.")
thesis(doc, "При walk-forward validation перші фолди мають лише 400 точок. "
       "TFT на таких обсягах схильний до overfitting (Dowlut & Gobin-Rahimbux, 2023).")
thesis(doc, "Рішення: Bidirectional LSTM як deep learning компонент \u2014 "
       "менш вимогливий до обсягу даних, підтверджено grid search (48 конфігурацій).")

add_table(doc,
    ["Модель", "Тип", "Вхід", "Гіперпараметри (ключові)", "OTB"],
    [
        ["SARIMAX", "Статистична", "Univariate + exog", "(1,1,1)(1,1,1)\u2087", "\u2014"],
        ["ETS", "Статистична", "Univariate", "AAdA, damped, period=7", "\u2014"],
        ["LightGBM", "Tree-based", "Табличний", "n=300, depth=7, lr=0.05", "\u2713"],
        ["CatBoost", "Tree-based", "Табличний", "iter=500, depth=6, lr=0.05", "\u2713"],
        ["BiLSTM+RC", "Deep Learning", "Window(14\u00d7F)", "128\u219264, Huber(\u03b4=0.3)", "\u2713*"],
        ["STL+LGBM", "Hybrid", "Decomposed", "period=7, robust=True", "\u2713"],
    ],
    "2.5", "Зведена таблиця гіперпараметрів (* OTB не покращує LSTM)"
)

add_table(doc,
    ["Модель", "Tier 1 (pickup, +OTB)", "Tier 2 (demand, без OTB)", "Інтерпретація"],
    [
        ["SARIMAX", "~1%", "~11%", "Baseline, стабільні періоди"],
        ["ETS", "~2%", "~12%", "Комплементарний до SARIMAX"],
        ["LightGBM", "~31%", "~0%", "Ефективний тільки з OTB"],
        ["CatBoost", "~67.5%", "~30%", "Домінує в обох тірах"],
        ["BiLSTM+RC", "~0%", "~26%", "Часові залежності (без OTB)"],
        ["STL+LGBM", "~0%", "~21%", "Сезонна декомпозиція"],
    ],
    "2.6", "Ваги моделей по тірах (ключова таблиця Two-Tier архітектури)"
)


# ═══════════════════════════════════════════════════════════
# 2.5 MPT АНСАМБЛЬ
# ═══════════════════════════════════════════════════════════

h1(doc, "2.5. Ансамблеве зважування на основі Modern Portfolio Theory")

# --- 2.5.1 ---
h2(doc, "2.5.1. MPT-оптимізація ваг")

thesis(doc, "Адаптація портфельної теорії Марковіца (1952) для оптимізації ваг ансамблю.")

body(doc, "Вектор помилок моделі i:", bold_prefix="")
formula(doc, "e_t^i = d_t - \u0177_t^i,   i = 1,...,M   (M = 6 моделей)", "2.27")

body(doc, "Коваріаційна матриця помилок:", bold_prefix="")
formula(doc, "\u03a3 = Cov(e\u00b9, ..., e^M) \u2208 \u211d^{M\u00d7M}", "2.28")

body(doc, "Задача оптимізації MPT:", bold_prefix="")
formula(doc, "min_w  w\u1d40 \u00b7 \u03a3 \u00b7 w", "2.29")
formula(doc, "s.t.:  \u2211_i w_i = 1,   w_i \u2265 0   \u2200i", "2.30")

thesis(doc, "Регуляризація: \u03a3_reg = \u03a3 + \u03b5\u00b7I, \u03b5=10\u207b\u2076 (числова стабільність).")
thesis(doc, "Solver: scipy.optimize.minimize(method='SLSQP').")

body(doc, "Walk-forward estimation ваг:", bold_prefix="")
thesis(doc, "На фолді k ваги розраховуються з помилок фолдів 1, ..., k-1 (жодного lookahead).")
thesis(doc, "Warmup: рівні ваги (1/M = 1/6) для перших 5 фолдів (недостатньо даних для \u03a3).")

body(doc, "Ансамблеве передбачення:", bold_prefix="")
formula(doc, "\u0177_t^{ens} = \u2211_{i=1}^{M} w_i \u00b7 \u0177_t^i", "2.31")

body(doc, "Аналогія з фінансовою портфельною теорією:", bold_prefix="")
thesis(doc, "Моделі = активи; помилки прогнозування = доходності; "
       "мінімізація дисперсії помилок = мінімізація ризику портфеля; "
       "w_i \u2265 0 = заборона коротких продажів (short selling).")

# --- 2.5.2 ---
h2(doc, "2.5.2. Two-Tier спеціалізація ваг")

thesis(doc, "ЦЕНТРАЛЬНА КОНЦЕПЦІЯ: один ансамбль, два набори ваг.")

body(doc, "Tier 1 (pickup forecasting, +OTB):", bold_prefix="")
thesis(doc, "MPT ваги конвергують до CatBoost ~67.5% + LightGBM ~31.1%. "
       "Tree-based моделі домінують, бо OTB \u2014 табличні features з високою importance.")

body(doc, "Tier 2 (demand forecasting, без OTB):", bold_prefix="")
thesis(doc, "MPT ваги збалансовані: CatBoost 30%, LSTM 26%, STL 21%, ETS 12%, SARIMAX 11%. "
       "Без OTB всі моделі \"помиляються схоже\" на важких періодах \u2192 MPT розподіляє рівномірніше.")

body(doc, "Правило вибору тіру:", bold_prefix="")
formula(doc, "tier = Tier1  if (H \u2264 7) \u2227 (OTB_available),   else  Tier2", "2.32")

thesis(doc, "Пояснити: чому OTB кардинально змінює ландшафт помилок \u2014 "
       "з OTB tree models мають низьку кореляцію помилок (CatBoost та LightGBM "
       "\"помиляються по-різному\"), без OTB кореляція зростає.")

figure_placeholder(doc, "2.3",
    "Архітектура Two-Tier MPT6 ансамблю (ЦЕНТРАЛЬНИЙ рисунок): "
    "вхідні дані \u2192 6 моделей \u2192 tier selection \u2192 MPT ваги (різні) \u2192 прогноз. "
    "Показати два потоки: Tier 1 (pickup, +OTB) та Tier 2 (demand, без OTB)")

add_table(doc,
    ["Модель", "Tier 1 вага", "Tier 2 вага", "Зміна"],
    [
        ["CatBoost", "67.5%", "30.2%", "\u221237.3 п.п."],
        ["LightGBM", "31.1%", "0.1%", "\u221231.0 п.п."],
        ["LSTM+RC", "0.0%", "26.3%", "+26.3 п.п."],
        ["STL+LGBM", "0.0%", "20.7%", "+20.7 п.п."],
        ["ETS", "1.4%", "12.2%", "+10.8 п.п."],
        ["SARIMAX", "0.0%", "10.5%", "+10.5 п.п."],
    ],
    "2.7", "Середні MPT-ваги Tier 1 vs Tier 2 (56 фолдів walk-forward)"
)


# ═══════════════════════════════════════════════════════════
# 2.6 ВАЛІДАЦІЯ
# ═══════════════════════════════════════════════════════════

h1(doc, "2.6. Схема валідації: Walk-Forward та Conformal Prediction")

# --- 2.6.1 ---
h2(doc, "2.6.1. Walk-Forward Validation (Expanding Window)")
tier_marker(doc, "Спільне для обох тірів (на тому самому наборі фолдів)")

thesis(doc, "Валідація проводиться ОКРЕМО з OTB та без OTB на ТОМУ САМОМУ наборі фолдів \u2192 коректне порівняння.")

body(doc, "Протокол:", bold_prefix="")
formula(doc, "Train_k = {1, ..., T_0 + k\u00b7s},   Test_k = {T_0 + k\u00b7s + 1, ..., T_0 + k\u00b7s + H}", "2.33")

thesis(doc, "T\u2080 = 400 днів (initial train), s = 7 (крок), H \u2208 {7, 30} (горизонт), "
       "N = 56 фолдів.")
thesis(doc, "На кожному фолді: scaler fitted ТІЛЬКИ на train (для LSTM). "
       "Моделі: fine-tune (30 epochs, LR\u00d70.5) або full retrain (150 epochs).")

formula(doc, "MAPE_k = (1/H) \u2211_{d=1}^{H} |d_{T_k+d} - \u0177_{T_k+d}| / d_{T_k+d} \u00d7 100%", "2.34")

thesis(doc, "Строго хронологічна: жодна інформація з майбутнього не використовується.")

figure_placeholder(doc, "2.4",
    "Схема walk-forward validation: expanding window з нумерацією фолдів 1\u201356, "
    "показати зростання train та фіксований test")

# --- 2.6.2 ---
h2(doc, "2.6.2. Conformal Prediction для інтервалів невизначеності")

body(doc, "Standard Conformal Prediction (Vovk et al., 2005):", bold_prefix="")
formula(doc, "\u03b1_i = |d_i - \u0177_i|   (nonconformity score)", "2.35")
formula(doc, "q\u0302 = quantile(\u03b1_1, ..., \u03b1_n, (1-\u03b1)(1 + 1/n))   (з finite-sample correction)", "2.36")

thesis(doc, "Prediction interval: [max(\u0177 - q\u0302, 0),  \u0177 + q\u0302].")

body(doc, "Adaptive Conformal Prediction (Gibbs & Cand\u00e8s, 2021):", bold_prefix="")
thesis(doc, "Нормалізовані scores: s_i = |\u03b1_i| / \u03c3\u0302_i, "
       "де \u03c3\u0302 = 1.4826 \u00b7 median(|r - median(r)|) (MAD за останні 28 днів).")

formula(doc, "CI_t = [\u0177_t - q\u0302 \u00b7 \u03c3\u0302_t,   \u0177_t + q\u0302 \u00b7 \u03c3\u0302_t]", "2.37")

thesis(doc, "Coverage levels: 80%, 90%, 95%.")
thesis(doc, "Tier-specific: Tier 1 має вужчі інтервали (менша дисперсія помилок \u2014 "
       "\u03c3 \u2248 3.0%); Tier 2 \u2014 ширші (\u03c3 \u2248 7.3%).")

add_table(doc,
    ["Параметр", "Значення"],
    [
        ["Initial train (T\u2080)", "400 днів"],
        ["Крок (s)", "7 днів"],
        ["Горизонт (H)", "7 або 30 днів"],
        ["Кількість фолдів (N)", "56"],
        ["Fine-tune epochs", "30 (LR\u00d70.5)"],
        ["Full retrain epochs", "150"],
        ["Conformal coverage", "80%, 90%, 95%"],
    ],
    "2.8", "Параметри walk-forward валідації"
)


# ═══════════════════════════════════════════════════════════
# 2.7 ЦІНОУТВОРЕННЯ
# ═══════════════════════════════════════════════════════════

h1(doc, "2.7. Модель динамічного ціноутворення")

body(doc, "Ізоеластична функція попиту:", bold_prefix="")
formula(doc, "D_{st}(P) = D^{base}_{st} \u00b7 (P / P^{base}_s)^{\u03b5_s},   \u03b5_s < 0", "2.38")

thesis(doc, "\u03b5_s \u2014 цінова еластичність: luxury |\u03b5|\u22480.8, mid-range |\u03b5|\u22481.5, budget |\u03b5|\u22482.5.")

body(doc, "Задача оптимізації:", bold_prefix="")
formula(doc, "max_{P_{st}}  R = \u2211_{s=1}^{S} \u2211_{t=1}^{H} P_{st} \u00b7 D_{st}(P_{st})", "2.39")
formula(doc, "s.t.:  \u2211_t D_{st}(P_{st}) \u2264 C_s \u00b7 H,   P^{min}_s \u2264 P_{st} \u2264 P^{max}_s", "2.40")

thesis(doc, "SLSQP solver (scipy.optimize.minimize): нелінійна задача з гладкими функціями, "
       "нерівностями та обмеженнями. Стартова точка: x\u2080 = P^{base} (історичний ADR).")

body(doc, "Інтеграція з Two-Tier прогнозуванням:", bold_prefix="")
thesis(doc, "Оперативне ціноутворення (щоденне): D^{base} з Tier 1 (pickup, MAPE ~6%) \u2192 висока точність цін.")
thesis(doc, "Стратегічне ціноутворення (місячне): D^{base} з Tier 2 (demand, MAPE ~19%) \u2192 ширші цінові діапазони як буфер невизначеності.")

formula(doc, "D^{conservative}_{st} = CI^{lower}_{st}   (risk-averse: нижня межа conformal interval)", "2.41")

thesis(doc, "Conservative pricing: використовувати нижню межу conformal interval "
       "для D^{base} \u2192 гарантований дохід навіть при песимістичному сценарії.")

figure_placeholder(doc, "2.5",
    "Блок-схема: Two-Tier forecast \u2192 demand function D(P) \u2192 "
    "SLSQP optimizer \u2192 optimal prices + expected revenue")

add_table(doc,
    ["Тип номера", "Capacity", "P_min (\u20ac)", "P_max (\u20ac)", "Elasticity (\u03b5)"],
    [
        ["A (Standard)", "120", "50", "160", "\u22121.5"],
        ["D (Deluxe)", "30", "70", "200", "\u22121.3"],
        ["E (Superior)", "15", "75", "210", "\u22121.3"],
        ["F (Family)", "8", "100", "280", "\u22121.1"],
        ["G (Suite)", "5", "110", "300", "\u22121.0"],
        ["H (Presidential)", "3", "120", "350", "\u22120.8"],
    ],
    "2.9", "Параметри моделі ціноутворення (6 типів номерів)"
)


# ═══════════════════════════════════════════════════════════
# 2.8 ЗАГАЛЬНА АРХІТЕКТУРА
# ═══════════════════════════════════════════════════════════

h1(doc, "2.8. Загальна архітектура системи")

thesis(doc, "5 шарів: Data Layer \u2192 Feature Layer \u2192 Model Layer \u2192 "
       "Optimization Layer \u2192 Presentation Layer.")

body(doc, "Два операційні режими:", bold_prefix="")
thesis(doc, "Оперативний (Tier 1): щоденно, 7 днів, OTB з PMS, "
       "pickup forecast \u2192 dynamic pricing \u2192 Revenue Manager dashboard.")
thesis(doc, "Стратегічний (Tier 2): щотижня, 30 днів, без OTB, "
       "demand forecast \u2192 resource planning (штат, закупки, маркетинг).")

body(doc, "API endpoints:", bold_prefix="")
thesis(doc, "POST /api/v1/predict/demand \u2014 повертає: tier_used, model_weights, "
       "per_model_predictions, confidence_intervals.")
thesis(doc, "POST /api/v1/optimize/pricing \u2014 оптимальні ціни з інтеграцією прогнозу.")
thesis(doc, "GET /health \u2014 статус моделі, MAPE по тірах, uptime.")

thesis(doc, "Dashboard: Streamlit з Revenue Manager Simulator (49 тижневих знімків), "
       "демонстрація обох тірів.")
thesis(doc, "Детальна реалізація описана в Розділі 3.")

figure_placeholder(doc, "2.6",
    "Повна архітектура системи: два потоки (Tier 1 \u2014 pickup / Tier 2 \u2014 demand), "
    "5 шарів, API endpoints, dashboard")


# ═══════════════════════════════════════════════════════════
# ВИСНОВКИ
# ═══════════════════════════════════════════════════════════

h1(doc, "Висновки до розділу 2")

body(doc, "1. ", bold_prefix="")
thesis(doc, "Задачу формалізовано як ДВІ взаємопов\u2019язані підзадачі: "
       "demand forecasting (прогнозування \"з нуля\") та pickup forecasting "
       "(уточнення за OTB-даними), що відповідає усталеній класифікації "
       "в літературі (Viverit et al., 2023; Ampountolas, 2025).")

body(doc, "2. ", bold_prefix="")
thesis(doc, "Розроблено єдиний 6-модельний MPT-ансамбль (SARIMAX, ETS, LightGBM, "
       "CatBoost, BiLSTM+RC, STL+LightGBM), що працює в обох режимах "
       "з автоматичною адаптацією ваг через мінімізацію дисперсії помилок.")

body(doc, "3. ", bold_prefix="")
thesis(doc, "OTB-ознаки формалізовані з гарантіями часової коректності "
       "(booking_date(b) \u2264 T). ML-компонент додає значущу цінність "
       "поверх OTB-baseline (12.10% \u2192 6.12% MAPE, \u22126 п.п.).")

body(doc, "4. ", bold_prefix="")
thesis(doc, "Conformal Prediction інтегровано для кількісної оцінки невизначеності "
       "з адаптивними інтервалами (вужчими для Tier 1, ширшими для Tier 2).")

body(doc, "5. ", bold_prefix="")
thesis(doc, "Ціноутворення формалізовано як задачу нелінійної оптимізації (NLP) "
       "з ізоеластичною функцією попиту та інтеграцією прогнозів обох тірів.")

body(doc, "6. ", bold_prefix="")
thesis(doc, "Two-Tier архітектура об\u2019єднує demand та pickup forecasting "
       "в єдину систему підтримки рішень revenue manager, "
       "що відповідає найкращим практикам індустрії (IDeaS, Duetto).")


# ─── Save ───
output_path = "/home/ArtemP/study/magister/Rozdil_2_Rozrobka_Modeli.docx"
doc.save(output_path)
print(f"Saved: {output_path}")
