"""
Генерація скелету Розділу 2 (v2).
Виправлення: 14pt, OMML формули, українська, без маркерів тірів, чітка структура.
"""
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

# ═══ Constants ═══
FONT = "Times New Roman"
SZ_H1 = Pt(16)
SZ_H2 = Pt(14)
SZ_BODY = Pt(14)
SZ_TABLE = Pt(12)
LINE_SP = 1.5


# ═══════════════════════════════════════
# OMML Equation Helpers
# ═══════════════════════════════════════

def _mr(text):
    """OMML math run."""
    r = OxmlElement('m:r')
    t = OxmlElement('m:t')
    t.set(qn('xml:space'), 'preserve')
    t.text = text
    r.append(t)
    return r

def _sub(base, sub):
    """OMML subscript: base_{sub}."""
    el = OxmlElement('m:sSub')
    e = OxmlElement('m:e'); e.append(_mr(base))
    s = OxmlElement('m:sub'); s.append(_mr(sub))
    el.append(e); el.append(s)
    return el

def _sup(base, sup):
    """OMML superscript: base^{sup}."""
    el = OxmlElement('m:sSup')
    e = OxmlElement('m:e'); e.append(_mr(base))
    s = OxmlElement('m:sup'); s.append(_mr(sup))
    el.append(e); el.append(s)
    return el

def _subsup(base, sub_t, sup_t):
    """OMML sub+superscript."""
    el = OxmlElement('m:sSubSup')
    e = OxmlElement('m:e'); e.append(_mr(base))
    sub = OxmlElement('m:sub'); sub.append(_mr(sub_t))
    sup = OxmlElement('m:sup'); sup.append(_mr(sup_t))
    el.append(e); el.append(sub); el.append(sup)
    return el

def _frac(num_text, den_text):
    """OMML fraction."""
    f = OxmlElement('m:f')
    n = OxmlElement('m:num'); n.append(_mr(num_text))
    d = OxmlElement('m:den'); d.append(_mr(den_text))
    f.append(n); f.append(d)
    return f

def _delim(left, right, *content):
    """OMML delimiter (parentheses, braces, bars)."""
    d = OxmlElement('m:d')
    dPr = OxmlElement('m:dPr')
    begChr = OxmlElement('m:begChr'); begChr.set(qn('m:val'), left)
    endChr = OxmlElement('m:endChr'); endChr.set(qn('m:val'), right)
    dPr.append(begChr); dPr.append(endChr)
    d.append(dPr)
    e = OxmlElement('m:e')
    for c in content:
        e.append(c)
    d.append(e)
    return d

def _find_brace(text, start):
    depth = 0
    for i in range(start, len(text)):
        if text[i] == '{': depth += 1
        elif text[i] == '}':
            depth -= 1
            if depth == 0: return i
    return len(text) - 1

def parse_math(text):
    """Parse simplified LaTeX to OMML elements.
    Handles: _{sub}, ^{sup}, \\frac{a}{b}, plain text."""
    elems = []
    i = 0; buf = ""
    while i < len(text):
        # \frac
        if text[i:i+6] == '\\frac{':
            if buf: elems.append(_mr(buf)); buf = ""
            j = _find_brace(text, i+5)
            num = text[i+6:j]
            if j+1 < len(text) and text[j+1] == '{':
                k = _find_brace(text, j+1)
                den = text[j+2:k]
                elems.append(_frac(num, den))
                i = k + 1
            else:
                buf += text[i:j+1]; i = j + 1
        # subscript
        elif text[i] == '_' and i+1 < len(text) and text[i+1] == '{':
            base = ""
            if buf:
                base = buf[-1]; buf = buf[:-1]
                if buf: elems.append(_mr(buf)); buf = ""
            j = _find_brace(text, i+1)
            st = text[i+2:j]
            # check for subsequent superscript
            if j+1 < len(text) and text[j+1] == '^' and j+2 < len(text) and text[j+2] == '{':
                k = _find_brace(text, j+2)
                spt = text[j+3:k]
                elems.append(_subsup(base, st, spt) if base else _mr(st))
                i = k + 1
            else:
                elems.append(_sub(base, st) if base else _mr(st))
                i = j + 1
        # superscript
        elif text[i] == '^' and i+1 < len(text) and text[i+1] == '{':
            base = ""
            if buf:
                base = buf[-1]; buf = buf[:-1]
                if buf: elems.append(_mr(buf)); buf = ""
            j = _find_brace(text, i+1)
            spt = text[i+2:j]
            elems.append(_sup(base, spt) if base else _mr(spt))
            i = j + 1
        else:
            buf += text[i]; i += 1
    if buf: elems.append(_mr(buf))
    return elems

def _no_borders(table):
    tbl = table._tbl
    tblPr = tbl.tblPr
    if tblPr is None:
        tblPr = OxmlElement('w:tblPr')
        tbl.insert(0, tblPr)
    borders = OxmlElement('w:tblBorders')
    for name in ['top','left','bottom','right','insideH','insideV']:
        b = OxmlElement(f'w:{name}')
        b.set(qn('w:val'), 'none')
        b.set(qn('w:sz'), '0')
        b.set(qn('w:space'), '0')
        b.set(qn('w:color'), 'auto')
        borders.append(b)
    # Remove old borders if exist
    old = tblPr.find(qn('w:tblBorders'))
    if old is not None: tblPr.remove(old)
    tblPr.append(borders)


# ═══════════════════════════════════════
# Document Building Helpers
# ═══════════════════════════════════════

def setup_doc():
    doc = Document()
    s = doc.sections[0]
    s.page_width = Cm(21); s.page_height = Cm(29.7)
    s.top_margin = Cm(2); s.bottom_margin = Cm(2)
    s.left_margin = Cm(3); s.right_margin = Cm(1.5)

    st = doc.styles["Normal"]
    st.font.name = FONT; st.font.size = SZ_BODY
    st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    st.paragraph_format.line_spacing = LINE_SP
    st.paragraph_format.space_after = Pt(6)

    for lvl, sz in [("Heading 1", SZ_H1), ("Heading 2", SZ_H2)]:
        h = doc.styles[lvl]
        h.font.name = FONT; h.font.size = sz; h.font.bold = True
        h.font.color.rgb = RGBColor(0,0,0)
        rpr = h.element.find(qn("w:rPr"))
        if rpr is not None:
            c = rpr.find(qn("w:color"))
            if c is not None: rpr.remove(c)
        h.paragraph_format.space_before = Pt(18)
        h.paragraph_format.space_after = Pt(12)
    return doc

def h1(doc, text):
    p = doc.add_heading(text, level=1)
    for r in p.runs:
        r.font.name = FONT; r.font.size = SZ_H1
        r.font.color.rgb = RGBColor(0,0,0)

def h2(doc, text):
    p = doc.add_heading(text, level=2)
    for r in p.runs:
        r.font.name = FONT; r.font.size = SZ_H2
        r.font.color.rgb = RGBColor(0,0,0)

def body(doc, text, bold_start=""):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = LINE_SP
    p.paragraph_format.space_after = Pt(6)
    if bold_start:
        rb = p.add_run(bold_start)
        rb.font.name = FONT; rb.font.size = SZ_BODY; rb.bold = True
    r = p.add_run(text)
    r.font.name = FONT; r.font.size = SZ_BODY
    return p

def hint(doc, text):
    """[Розкрити: ...] — підказка для розширення, сірий курсив."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = LINE_SP
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(f"[Розкрити: {text}]")
    r.font.name = FONT; r.font.size = Pt(12)
    r.italic = True; r.font.color.rgb = RGBColor(128,128,128)

def eq(doc, formula_str, num):
    """Рівняння у безрамковій таблиці: | пусто | формула | (2.x) |"""
    table = doc.add_table(rows=1, cols=3)
    _no_borders(table)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    # Widths
    for row in table.rows:
        row.cells[0].width = Cm(1.5)
        row.cells[1].width = Cm(12)
        row.cells[2].width = Cm(2.5)

    # Equation cell (center)
    cell = table.rows[0].cells[1]
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    oMathPara = OxmlElement('m:oMathPara')
    oMath = OxmlElement('m:oMath')
    for el in parse_math(formula_str):
        oMath.append(el)
    oMathPara.append(oMath)
    p._element.append(oMathPara)

    # Number cell (right)
    cell = table.rows[0].cells[2]
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r = p.add_run(f"({num})")
    r.font.name = FONT; r.font.size = SZ_BODY

def fig(doc, num, caption):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(12)
    r = p.add_run(f"[Рисунок {num} \u2014 {caption}]")
    r.font.name = FONT; r.font.size = SZ_BODY
    r.italic = True; r.font.color.rgb = RGBColor(100,100,100)

def add_table(doc, cap_num, cap_text, headers, rows):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    r = p.add_run(f"Таблиця {cap_num} \u2014 {cap_text}")
    r.font.name = FONT; r.font.size = SZ_TABLE; r.italic = True

    t = doc.add_table(rows=1+len(rows), cols=len(headers))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.style = "Table Grid"
    for i, ht in enumerate(headers):
        c = t.rows[0].cells[i]; c.text = ""
        p = c.paragraphs[0]; rr = p.add_run(ht)
        rr.font.name = FONT; rr.font.size = SZ_TABLE; rr.bold = True
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for ri, rd in enumerate(rows):
        for ci, val in enumerate(rd):
            c = t.rows[ri+1].cells[ci]; c.text = ""
            p = c.paragraphs[0]; rr = p.add_run(str(val))
            rr.font.name = FONT; rr.font.size = SZ_TABLE
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph()

def title_block(doc):
    for text in ["Розділ 2", "РОЗРОБКА МОДЕЛІ ПРОГНОЗУВАННЯ ПОПИТУ",
                  "ТА ОПТИМІЗАЦІЇ ЦІНОУТВОРЕННЯ"]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(text)
        r.font.name = FONT; r.font.size = SZ_H1; r.bold = True


# ═══════════════════════════════════════════════════
# DOCUMENT CONTENT
# ═══════════════════════════════════════════════════

doc = setup_doc()
doc.add_paragraph()
title_block(doc)

# ═══ 2.1 ═══
h1(doc, "2.1. Формальна постановка задачі")

h2(doc, "2.1.1. Визначення попиту та класифікація задач прогнозування")

body(doc, "У контексті керування завантаженістю готельного комплексу "
     "попит визначається як кількість фактичних заїздів гостей у певний день. "
     "Формально:")

eq(doc, "d_{t} = |{b \u2208 B : arrival(b) = t, status(b) = \u00abCheck-Out\u00bb}|", "2.1")

hint(doc, "Чому саме Check-Out, а не is_canceled=0: виключення no-shows (~1.6%), "
     "які не створюють реального навантаження на готель. Навести приклад.")

body(doc, "В літературі з готельного Revenue Management виділяють два класи задач прогнозування, "
     "кожен з яких має власне практичне застосування та вхідні дані.")

body(doc, "Прогнозування попиту (demand forecasting). ", bold_start="Задача А. ")
hint(doc, "Прогноз \u00abз нуля\u00bb за історичним рядом та зовнішніми ознаками. "
     "Горизонт H \u2208 {7, 30} днів. Застосування: стратегічне планування "
     "(штат, закупки, маркетинг). Посилання: Ampountolas (2021, 2025), Pereira & Cerqueira (2022). "
     "Описати, коли OTB недоступний або горизонт занадто великий.")

eq(doc, "f_{A} : \u211d^{T\u00d7p} \u2192 \u211d^{H},   min E[MAPE(d_{T+1:T+H}, f_{A})]", "2.2")

body(doc, "Прогнозування за поточними бронюваннями (pickup forecasting). ",
     bold_start="Задача Б. ")
hint(doc, "Уточнення прогнозу з використанням On-the-Books (OTB) \u2014 "
     "поточних підтверджених бронювань. Горизонт H = 7 днів. "
     "Застосування: оперативне ціноутворення, розселення. "
     "Посилання: Viverit et al. (2023), Lee (1990). "
     "КЛЮЧОВЕ: OTB \u2014 часткова інформація (кореляція 0.987\u21920.944), "
     "а не готова відповідь. Модель має передбачити: скасування (~36%), "
     "нові бронювання, no-shows.")

eq(doc, "f_{B} : \u211d^{T\u00d7p} \u00d7 \u211d^{H} \u2192 \u211d^{H},   min E[MAPE(d_{T+1:T+H}, f_{B})]", "2.3")

body(doc, "Обидві задачі розв\u2019язуються єдиним шестимодельним ансамблем, "
     "але з різними наборами ознак та вагами, що формує двоярусну архітектуру системи.")

h2(doc, "2.1.2. Задача оптимізації ціноутворення")

body(doc, "Другою складовою системи є оптимізація тарифів готелю "
     "на основі отриманого прогнозу попиту. Задача формулюється як "
     "задача нелінійного програмування:")

eq(doc, "max R = \u2211_{s=1}^{S} \u2211_{t=1}^{H} P_{st} \u00b7 D_{st}(P_{st})", "2.4")
eq(doc, "\u2211_{t} D_{st} \u2264 C_{s} \u00b7 H,    P_{s}^{min} \u2264 P_{st} \u2264 P_{s}^{max}", "2.5")

hint(doc, "Пояснити змінні: P_st \u2014 ціна номера типу s у день t, "
     "D_st \u2014 попит як функція ціни, C_s \u2014 ємність. "
     "Базовий попит D_base береться з Задачі А (стратегічне) або Задачі Б (оперативне). "
     "Детальний розгляд моделі ціноутворення \u2014 у секції 2.7.")

h2(doc, "2.1.3. Цільові показники та критерії успіху")

body(doc, "Для кожної з двох задач прогнозування визначено окремі цільові показники "
     "з урахуванням галузевих орієнтирів (MyLighthouse, 2024: 15\u201325% MAPE для 28-денного горизонту).")

add_table(doc, "2.1", "Цільові показники для кожного режиму прогнозування",
    ["Показник", "Задача А (попит)", "Задача Б (за бронюваннями)"],
    [
        ["Горизонт", "7\u201330 днів", "1\u20137 днів"],
        ["Цільовий MAPE", "< 20% (7 дн.), < 25% (30 дн.)", "< 10%"],
        ["Вхідні дані", "Історичний ряд + зовнішні", "+ поточні бронювання (OTB)"],
        ["Додаткова вимога", "Краще за Naive baseline", "ML покращує OTB-baseline \u2265 3 п.п."],
        ["Інтервали покриття", "\u2265 90%", "\u2265 90%"],
        ["Застосування", "Стратегічне планування", "Оперативне ціноутворення"],
    ]
)

hint(doc, "Обґрунтувати чому ціль 20%, а не 14.2% з початкової постановки: "
     "14.2% стосувалась single-model; реалістичний benchmark для ансамблю без OTB \u2014 18\u201322%.")

add_table(doc, "2.2", "Зведена таблиця позначень",
    ["Позначення", "Опис", "Розмірність"],
    [
        ["d_{t}", "Попит (фактичні заїзди) у день t", "номерів/день"],
        ["H", "Горизонт прогнозування", "7 або 30 днів"],
        ["OTB(T, d)", "Підтверджені бронювання на день T+d станом на T", "номерів"],
        ["f_{A}, f_{B}", "Моделі прогнозування (попиту / за бронюваннями)", "\u211d^H"],
        ["w_{i}", "Вага i-ї моделі в ансамблі", "[0, 1]"],
        ["P_{st}", "Ціна номера типу s у день t", "\u20ac"],
        ["\u03b5_{s}", "Цінова еластичність попиту типу s", "< 0"],
        ["C_{s}", "Ємність (кількість номерів типу s)", "номерів"],
        ["\u03a3", "Коваріаційна матриця помилок ансамблю", "\u211d^{M\u00d7M}"],
    ]
)


# ═══ 2.2 ═══
h1(doc, "2.2. Конвеєр обробки даних та інженерія ознак")

body(doc, "Система обробки даних перетворює 119 390 бронювань у збагачений денний часовий ряд "
     "(793 точки), придатний для навчання моделей прогнозування.")

h2(doc, "2.2.1. Агрегація бронювань у денний часовий ряд")

hint(doc, "Mapping: 119K бронювань \u2192 793 денних точки (липень 2015 \u2014 серпень 2017). "
     "Агреговані показники: demand (кількість Check-Out), середній тариф (ADR), "
     "частка скасувань, середній час випередження бронювання. "
     "Обробка пропусків: дні без заїздів \u2192 demand = 0.")

h2(doc, "2.2.2. Інженерія часових ознак")

body(doc, "Для кожного дня t обчислюються ознаки, що відображають "
     "автокореляційну структуру та динаміку попиту.")

body(doc, "Лагові ознаки:", bold_start="")
eq(doc, "x_{t}^{lag\u2010k} = d_{t\u2010k},    k \u2208 {1, 7, 14, 21, 28}", "2.6")

body(doc, "Ковзні статистики:", bold_start="")
eq(doc, "x_{t}^{mean\u2010w} = \\frac{1}{w} \u2211_{i=0}^{w\u20101} d_{t\u2010i},    w \u2208 {7, 14, 28}", "2.7")

body(doc, "Експоненціально зважене ковзне середнє (EWMA):", bold_start="")
eq(doc, "EWMA_{t} = \u03b1 \u00b7 d_{t} + (1 \u2010 \u03b1) \u00b7 EWMA_{t\u20101},    \u03b1 = 2/(w+1)", "2.8")

body(doc, "Імпульс (momentum) та ковзна волатильність:", bold_start="")
eq(doc, "\u0394_{t}^{k} = d_{t} \u2010 d_{t\u2010k}", "2.9")
eq(doc, "\u03c3_{t}^{w} = std(d_{t\u2010w+1}, ..., d_{t})", "2.10")

body(doc, "Циклічне Фур\u2019є-кодування:", bold_start="")
eq(doc, "x_{t}^{sin} = sin(2\u03c0 \u00b7 c_{t} / P),    x_{t}^{cos} = cos(2\u03c0 \u00b7 c_{t} / P)", "2.11")

hint(doc, "P=7 для тижневої сезонності (c_t = day_of_week), P=12 для річної (c_t = month). "
     "Перевага перед one-hot: неперервність, менша розмірність.")

h2(doc, "2.2.3. Зовнішні ознаки")

hint(doc, "Три джерела зовнішніх даних: "
     "(1) Погода (Open-Meteo API): середня температура, сума опадів, сонячні години "
     "для Лісабона та Алгарве. "
     "(2) Google Trends: індекс пошуку \u00abhotel lisbon\u00bb, "
     "інтерполяція сплайном з тижневої до денної частоти. "
     "(3) Свята сусідніх країн (ES, UK, DE, FR): бінарна ознака свята, "
     "відстань до найближчого свята у днях. "
     "Відбір ознак (розділ 2.3) виявив trends_hotel_lisbon як значущий випереджальний індикатор.")

h2(doc, "2.2.4. Ознаки поточних бронювань (On-the-Books)")

body(doc, "Для задачі Б (прогнозування за поточними бронюваннями) додатково "
     "обчислюються ознаки на основі підтверджених бронювань, наявних у системі "
     "управління готелем (PMS) станом на день прийняття рішення T:")

eq(doc, "OTB(T, d) = |{b \u2208 B : booking(b) \u2264 T \u2227 arrival(b) = T+d \u2227 active(b, T)}|", "2.12")

hint(doc, "active(b,T) означає, що бронювання не було скасовано до моменту T. "
     "9 ознак: otb_d1,...,otb_d7 (кількість бронювань по кожному дню горизонту), "
     "otb_7d_sum (сумарне завантаження), otb_pickup_7d (зміна відносно тижня тому).")

eq(doc, "otb\\_7d\\_sum_{T} = \u2211_{d=1}^{7} OTB(T, d)", "2.13")

body(doc, "OTB \u2014 це часткова інформація, а не кінцева відповідь: "
     "кореляція з фактичним попитом спадає з горизонтом "
     "(r = 0.987 для d+1, r = 0.944 для d+7), "
     "а покриття знижується з 95.3% до 85.1%.")

hint(doc, "ВАЖЛИВО зазначити: "
     "(1) ці ознаки НЕ використовуються в задачі А (прогнозування попиту); "
     "(2) OTB обчислені ретроспективно з полів booking_date та reservation_status_date "
     "датасету; у промисловій експлуатації дані надходять з PMS у реальному часі; "
     "(3) часова коректність гарантована: використовуються лише бронювання з booking_date \u2264 T "
     "(формальне доведення \u2014 розділ 4, абляційне дослідження).")

fig(doc, "2.1", "Конвеєр обробки даних: від бронювань до збагаченого часового ряду")

add_table(doc, "2.3", "Перелік ознак із зазначенням типу та джерела",
    ["Ознака", "Формула / Джерело", "Тип", "Задача"],
    [
        ["demand_lag_1", "d_{t\u22121}", "Лагова", "А, Б"],
        ["demand_lag_7", "d_{t\u22127}", "Лагова", "А, Б"],
        ["demand_rolling_mean_7", "(1/7)\u2211d_{t\u2212i}", "Ковзна", "А, Б"],
        ["demand_ewma_7", "\u03b1\u00b7d_t + (1\u2212\u03b1)\u00b7EWMA", "EWMA", "А, Б"],
        ["is_holiday", "Календар Португалії", "Зовнішня", "А, Б"],
        ["trends_hotel_lisbon", "Google Trends API", "Зовнішня", "А, Б"],
        ["temperature_mean", "Open-Meteo API", "Погода", "А, Б"],
        ["otb_d1", "OTB(T, 1)", "OTB", "Тільки Б"],
        ["otb_7d_sum", "\u2211 OTB(T, d)", "OTB", "Тільки Б"],
        ["...", "...", "...", "..."],
    ]
)


# ═══ 2.3 ═══
h1(doc, "2.3. Відбір ознак на основі Random Forest")

body(doc, "Для зменшення розмірності та уникнення перенавчання "
     "застосовується відбір 12 найінформативніших ознак "
     "за критерієм важливості Random Forest (Mean Decrease in Impurity).")

eq(doc, "Imp(j, T) = \u2211_{n} p(n) \u00b7 \u0394I(n)", "2.14")
eq(doc, "I(j) = \\frac{1}{B} \u2211_{b=1}^{B} Imp(j, T_{b}),    B = 200", "2.15")

hint(doc, "Пояснити: p(n) \u2014 частка зразків у вузлі n, \u0394I(n) \u2014 зниження домішки (Gini або MSE). "
     "Відбір top-K=12 ознак. 5-fold cross-validation для перевірки стабільності. "
     "Force-inclusion: is_holiday, days_to_next_holiday \u2014 "
     "RF може недооцінити рідкісні події на короткому ряді (793 дні).")

body(doc, "Склад відібраних ознак суттєво відрізняється залежно від задачі: "
     "для задачі Б (з OTB) ознаки otb_d1, otb_d2 мають найвищу важливість "
     "і витісняють лагові ознаки; для задачі А (без OTB) домінують "
     "лаги та ковзні статистики.")

add_table(doc, "2.4", "Гіперпараметри Random Forest для відбору ознак",
    ["Параметр", "Значення"],
    [
        ["n_estimators", "200"],
        ["max_depth", "15"],
        ["min_samples_split", "5"],
        ["Кількість ознак (K)", "12"],
        ["Крос-валідація", "5-fold"],
    ]
)


# ═══ 2.4 ═══
h1(doc, "2.4. Математичні моделі прогнозування")

body(doc, "Ансамбль складається з шести моделей різних класів: "
     "статистичних, градієнтного бустингу, глибокого навчання та гібридних. "
     "Усі моделі навчаються та оцінюються в обох режимах "
     "(з OTB-ознаками та без них); архітектура ідентична, "
     "відрізняється лише набір вхідних ознак.")

h2(doc, "2.4.1. SARIMAX")

body(doc, "Сезонна авторегресійна інтегрована модель ковзного середнього "
     "з порядком (1,1,1)(1,1,1) та сезонним періодом s = 7:")

eq(doc, "\u03a6_{P}(B^{s}) \u00b7 \u03c6_{p}(B) \u00b7 \u2207^{d} \u00b7 \u2207_{s}^{D} \u00b7 y_{t} = \u0398_{Q}(B^{s}) \u00b7 \u03b8_{q}(B) \u00b7 \u03b5_{t} + \u03b2\u2032x_{t}", "2.16")

hint(doc, "Розписати оператори: B \u2014 оператор зсуву, \u2207 = 1\u2212B \u2014 різницевий оператор, "
     "\u03a6, \u03c6, \u0398, \u03b8 \u2014 поліноми AR та MA компонент. "
     "Екзогенні змінні: is_holiday, days_to_next_holiday, days_after_holiday. "
     "Оцінка параметрів: метод максимальної правдоподібності через фільтр Калмана. "
     "Роль в ансамблі: стабільний baseline для спокійних періодів.")

h2(doc, "2.4.2. ETS (експоненціальне згладжування з демпфованим трендом)")

body(doc, "Модель простору станів з адитивними компонентами рівня, "
     "демпфованого тренду та сезонності (період m = 7):")

eq(doc, "y_{t} = l_{t\u20101} + \u03c6 \u00b7 b_{t\u20101} + s_{t\u20107} + \u03b5_{t}", "2.17")
eq(doc, "l_{t} = l_{t\u20101} + \u03c6 \u00b7 b_{t\u20101} + \u03b1 \u00b7 \u03b5_{t}", "2.18")
eq(doc, "b_{t} = \u03c6 \u00b7 b_{t\u20101} + \u03b2 \u00b7 \u03b5_{t}", "2.19")
eq(doc, "s_{t} = s_{t\u20107} + \u03b3 \u00b7 \u03b5_{t}", "2.20")

hint(doc, "l_t \u2014 рівень, b_t \u2014 тренд, s_t \u2014 сезонна компонента, \u03c6 < 1 \u2014 коефіцієнт демпфування. "
     "Демпфування запобігає екстраполяції тренду. Univariate, не використовує OTB.")

h2(doc, "2.4.3. LightGBM (пряме багатовихідне прогнозування)")

body(doc, "Градієнтний бустинг на гістограмних рішеннях із 7 незалежними регресорами "
     "(по одному на кожен день горизонту):")

eq(doc, "\u0177_{t+d} = f_{d}(x_{t}),    d = 1, ..., 7", "2.21")

hint(doc, "Функція втрат: MAPE. Гіперпараметри: n_estimators=300, max_depth=7, "
     "learning_rate=0.05, num_leaves=31, subsample=0.8, colsample_bytree=0.8. "
     "Приймає OTB як табличні ознаки. "
     "Роль: ефективний з OTB-ознаками (вага ~31% у задачі Б), "
     "без OTB практично не використовується ансамблем (~0% у задачі А).")

h2(doc, "2.4.4. CatBoost (пряме багатовихідне прогнозування)")

eq(doc, "\u0177_{t+d} = g_{d}(x_{t}),    d = 1, ..., 7", "2.22")

hint(doc, "Ordered Boosting: зменшує витік цільової змінної при навчанні. "
     "Симетричні дерева, L2-регуляризація (l2_leaf_reg=3.0). "
     "iterations=500, depth=6, learning_rate=0.05. "
     "Роль: найвища вага в обох задачах (~67.5% у задачі Б, ~30% у задачі А). "
     "Порівняти з LightGBM: різна стратегія бустингу \u2192 різний профіль помилок.")

h2(doc, "2.4.5. Двонаправлена LSTM з корекцією залишків")

body(doc, "Архітектура рекурентної мережі "
     "(формальний опис LSTM-клітини \u2014 див. підрозділ 1.2.3):")

body(doc, "Input(W, F) \u2192 BiLSTM(128) \u2192 Dropout(0.3) \u2192 "
     "BiLSTM(64) \u2192 Dropout(0.3) \u2192 Dense(32, ReLU) \u2192 Dense(H)")

hint(doc, "W=14 (вікно), F=кількість відібраних ознак, H=7 (горизонт). "
     "Bidirectional: обробляє послідовність у прямому та зворотному напрямках.")

body(doc, "Функція втрат Хубера:", bold_start="")
eq(doc, "L_{\u03b4}(a) = \\frac{1}{2}a^{2},  |a| \u2264 \u03b4;    \u03b4(|a| \u2010 \\frac{1}{2}\u03b4),  |a| > \u03b4", "2.23")

hint(doc, "\u03b4 = 0.3 (обрано grid search з 48 конфігурацій). "
     "Хубер-функція \u2014 робастна альтернатива MSE: квадратична поблизу нуля, "
     "лінійна для великих помилок. Це зменшує вплив аномальних днів.")

body(doc, "Корекція залишків (Residual Correction):", bold_start="")
eq(doc, "\u0177_{corrected} = \u0177 + \u03b1 \u00b7 median(residuals_{bucket})", "2.24")

hint(doc, "bucket = (сезон, вихідний/будній), \u03b1 = 0.5. "
     "Медіана залишків обчислюється з попередніх фолдів (без підглядання). "
     "Регуляризація: L2(1e-4), Dropout(0.3), EarlyStopping(patience=20), "
     "Adam(lr=0.001), до 150 епох. "
     "Роль в ансамблі: значуща вага лише у задачі А (~26%), "
     "у задачі Б OTB не покращує LSTM (+0.67 п.п. деградації \u2192 вага ~0%).")

fig(doc, "2.2", "Архітектура двонаправленої LSTM: пошарова структура з розмірностями тензорів")

h2(doc, "2.4.6. STL + LightGBM (декомпозиція + моделювання залишку)")

eq(doc, "d_{t} = S_{t} + T_{t} + R_{t}", "2.25")

hint(doc, "STL-декомпозиція: period=7, robust=True (стійкість до аномалій). "
     "Сезонний прогноз: тайлінг останнього сезонного тижня. "
     "Залишок: LightGBM на R_t. Фінальний прогноз:")

eq(doc, "\u0177_{t+d} = \u015c_{t+d} + \u0158_{t+d}", "2.26")

hint(doc, "Роль: явне виділення сезонності розвантажує ML-компоненту; "
     "значуща вага у задачі А (~21%), незначна у задачі Б (~0%).")

h2(doc, "2.4.7. Обґрунтування невключення Temporal Fusion Transformer")

hint(doc, "TFT потребує >3 років денних даних для ефективного навчання "
     "attention-механізмів (Rojas & Jatowt, 2025: 5 років; Lim et al., 2021: 3.5 років). "
     "Наш датасет: 793 дні (~2.2 роки), початкове навчання = 400 днів. "
     "При ковзній валідації перші фолди мають лише 400 точок \u2014 критично мало для Transformer. "
     "Рішення: BiLSTM як компонент глибокого навчання (менш вимогливий, підтверджено grid search).")

add_table(doc, "2.5", "Зведена таблиця моделей та гіперпараметрів",
    ["Модель", "Тип", "Ключові параметри", "OTB"],
    [
        ["SARIMAX", "Статистична", "(1,1,1)(1,1,1)\u2087", "\u2014"],
        ["ETS", "Статистична", "AAdA, демпфований, m=7", "\u2014"],
        ["LightGBM", "Бустинг", "n=300, depth=7, lr=0.05", "\u2713"],
        ["CatBoost", "Бустинг", "iter=500, depth=6, lr=0.05", "\u2713"],
        ["BiLSTM+RC", "Глибоке навчання", "128\u219264, Huber(\u03b4=0.3)", "\u2713*"],
        ["STL+LGBM", "Гібридна", "period=7, robust=True", "\u2713"],
    ]
)

add_table(doc, "2.6",
    "Розподіл ваг моделей за задачами (ключова таблиця двоярусної архітектури)",
    ["Модель", "Задача А (попит)", "Задача Б (+OTB)", "Інтерпретація"],
    [
        ["CatBoost", "~30%", "~67.5%", "Домінує в обох задачах"],
        ["LightGBM", "~0%", "~31%", "Ефективний лише з OTB"],
        ["BiLSTM+RC", "~26%", "~0%", "Часові залежності"],
        ["STL+LGBM", "~21%", "~0%", "Сезонна декомпозиція"],
        ["ETS", "~12%", "~2%", "Доповнює SARIMAX"],
        ["SARIMAX", "~11%", "~1%", "Стабільний baseline"],
    ]
)


# ═══ 2.5 ═══
h1(doc, "2.5. Ансамблеве зважування на основі сучасної портфельної теорії")

h2(doc, "2.5.1. Оптимізація ваг за принципом мінімальної дисперсії")

body(doc, "Для визначення оптимальних ваг ансамблю застосовується адаптація "
     "портфельної теорії Марковіца (1952), де моделі розглядаються як активи, "
     "а їхні помилки прогнозування \u2014 як доходності.")

body(doc, "Вектор помилок моделі i:", bold_start="")
eq(doc, "e_{t}^{i} = d_{t} \u2010 \u0177_{t}^{i},    i = 1, ..., M    (M = 6)", "2.27")

body(doc, "Коваріаційна матриця помилок:", bold_start="")
eq(doc, "\u03a3 = Cov(e^{1}, ..., e^{M}) \u2208 \u211d^{M\u00d7M}", "2.28")

body(doc, "Задача оптимізації:", bold_start="")
eq(doc, "min_{w} w^{T} \u00b7 \u03a3 \u00b7 w", "2.29")
eq(doc, "\u2211_{i} w_{i} = 1,    w_{i} \u2265 0    \u2200i", "2.30")

hint(doc, "Мінімізація дисперсії помилки ансамблю (аналог мінімізації ризику портфеля). "
     "Обмеження: сума ваг = 1, неможливість від\u2019ємних ваг (аналог заборони коротких продажів). "
     "Регуляризація: \u03a3_reg = \u03a3 + \u03b5\u00b7I, \u03b5 = 10\u207b\u2076 (числова стабільність). "
     "Розв\u2019язувач: scipy SLSQP.")

body(doc, "Ваги оновлюються на кожному кроці ковзної валідації:", bold_start="")

hint(doc, "На фолді k ваги розраховуються з помилок фолдів 1..k\u22121 (жодного підглядання). "
     "Перші 5 фолдів: рівні ваги (1/M = 1/6) через недостатність даних для оцінки \u03a3.")

body(doc, "Ансамблеве передбачення:", bold_start="")
eq(doc, "\u0177_{t}^{ens} = \u2211_{i=1}^{M} w_{i} \u00b7 \u0177_{t}^{i}", "2.31")

hint(doc, "Розкрити аналогію з фінансами: "
     "моделі = активи, помилки = доходності, "
     "мінімізація дисперсії помилок = мінімізація ризику портфеля. "
     "Посилання: Ampountolas (2025a, Tourism Management) \u2014 "
     "перше застосування MPT для готельного прогнозування.")

h2(doc, "2.5.2. Двоярусна спеціалізація ваг")

body(doc, "Ключова архітектурна особливість системи: "
     "один ансамбль автоматично адаптує ваги залежно від наявності OTB-даних "
     "та горизонту прогнозування.")

eq(doc, "ярус = \u042f\u0440\u0443\u0441 1,  \u044f\u043a\u0449\u043e (H \u2264 7) \u2227 (OTB \u043d\u0430\u044f\u0432\u043d\u0438\u0439);    \u042f\u0440\u0443\u0441 2 \u2014 \u0456\u043d\u0430\u043a\u0448\u0435", "2.32")

hint(doc, "Задача Б (+OTB): ваги конвергують до CatBoost ~67.5% + LightGBM ~31.1%. "
     "Причина: OTB \u2014 табличні ознаки з високою importance, "
     "tree-based моделі ефективно їх використовують. "
     "Задача А (без OTB): ваги збалансовані (CatBoost 30%, LSTM 26%, STL 21%, ETS 12%, SARIMAX 11%). "
     "Причина: без сильного сигналу OTB усі моделі \u00abпомиляються схоже\u00bb "
     "на складних періодах \u2192 MPT розподіляє ваги рівномірніше. "
     "Це демонструє адаптивність підходу: один алгоритм, два профілі.")

fig(doc, "2.3",
    "Двоярусна архітектура MPT-ансамблю: вхідні дані \u2192 6 моделей \u2192 "
    "вибір ярусу \u2192 MPT-оптимізація ваг \u2192 зважений прогноз")

add_table(doc, "2.7",
    "Середні MPT-ваги за задачами (56 фолдів ковзної валідації)",
    ["Модель", "Задача А (попит)", "Задача Б (+OTB)", "\u0394 ваги"],
    [
        ["CatBoost", "30.2%", "67.5%", "+37.3 п.п."],
        ["LightGBM", "0.1%", "31.1%", "+31.0 п.п."],
        ["BiLSTM+RC", "26.3%", "0.0%", "\u221226.3 п.п."],
        ["STL+LGBM", "20.7%", "0.0%", "\u221220.7 п.п."],
        ["ETS", "12.2%", "1.4%", "\u221210.8 п.п."],
        ["SARIMAX", "10.5%", "0.0%", "\u221210.5 п.п."],
    ]
)


# ═══ 2.6 ═══
h1(doc, "2.6. Схема валідації та оцінка невизначеності")

h2(doc, "2.6.1. Ковзна валідація з розширюваним вікном")

body(doc, "Для коректної оцінки якості прогнозування застосовується "
     "хронологічна ковзна валідація (walk-forward validation), "
     "що виключає використання майбутніх даних:")

eq(doc, "Train_{k} = {1, ..., T_{0} + k \u00b7 s},    Test_{k} = {T_{0} + k \u00b7 s + 1, ..., T_{0} + k \u00b7 s + H}", "2.33")

hint(doc, "T\u2080 = 400 днів (початкове навчання), s = 7 (крок), H \u2208 {7, 30}, N = 56 фолдів. "
     "На кожному фолді: масштабування (scaler) обчислюється ТІЛЬКИ на тренувальних даних. "
     "Режими: fine-tune (30 епох, LR\u00d70.5) або повне перенавчання (150 епох). "
     "Валідація проводиться ОКРЕМО для задачі А та задачі Б на тому самому наборі фолдів.")

eq(doc, "MAPE_{k} = \\frac{1}{H} \u2211_{d=1}^{H} \\frac{|d_{T_{k}+d} \u2010 \u0177_{T_{k}+d}|}{d_{T_{k}+d}} \u00d7 100%", "2.34")

fig(doc, "2.4",
    "Схема ковзної валідації з розширюваним вікном: "
    "зростання навчальної вибірки від 400 до 762 днів")

h2(doc, "2.6.2. Конформне прогнозування для інтервалів невизначеності")

body(doc, "Для кількісної оцінки невизначеності прогнозів "
     "застосовується метод конформного прогнозування (Conformal Prediction), "
     "що забезпечує статистично обґрунтовані інтервали покриття.")

body(doc, "Стандартний метод (Vovk et al., 2005):", bold_start="")
eq(doc, "\u03b1_{i} = |d_{i} \u2010 \u0177_{i}|", "2.35")
eq(doc, "\u0071\u0302 = quantile(\u03b1_{1}, ..., \u03b1_{n}, (1\u2010\u03b1)(1 + 1/n))", "2.36")

hint(doc, "Інтервал прогнозу: [max(\u0177 \u2212 \u0071\u0302, 0),  \u0177 + \u0071\u0302]. "
     "Поправка на кінцеву вибірку (1+1/n) забезпечує точне покриття.")

body(doc, "Адаптивний метод (Gibbs & Cand\u00e8s, 2021):", bold_start="")
eq(doc, "CI_{t} = [\u0177_{t} \u2010 \u0071\u0302 \u00b7 \u03c3\u0302_{t},    \u0177_{t} + \u0071\u0302 \u00b7 \u03c3\u0302_{t}]", "2.37")

hint(doc, "Нормалізовані scores: s_i = |\u03b1_i| / \u03c3\u0302_i. "
     "\u03c3\u0302 = 1.4826 \u00b7 median(|r \u2212 median(r)|) \u2014 MAD за останні 28 днів. "
     "Перевага: вужчі інтервали у стабільні періоди, ширші у волатильні. "
     "Рівні покриття: 80%, 90%, 95%. "
     "Інтервали для задачі Б вужчі (менша дисперсія помилок, \u03c3 \u2248 3%), "
     "для задачі А \u2014 ширші (\u03c3 \u2248 7%).")

add_table(doc, "2.8", "Параметри ковзної валідації",
    ["Параметр", "Значення"],
    [
        ["Початкове навчання (T\u2080)", "400 днів"],
        ["Крок (s)", "7 днів"],
        ["Горизонт (H)", "7 або 30 днів"],
        ["Кількість фолдів (N)", "56"],
        ["Епохи fine-tune", "30 (LR\u00d70.5)"],
        ["Епохи повного навчання", "150"],
        ["Рівні покриття CP", "80%, 90%, 95%"],
    ]
)


# ═══ 2.7 ═══
h1(doc, "2.7. Модель динамічного ціноутворення")

body(doc, "Модуль ціноутворення приймає прогноз попиту (з будь-якого ярусу) "
     "та визначає оптимальні тарифи для кожного типу номера.")

body(doc, "Ізоеластична функція попиту:", bold_start="")
eq(doc, "D_{st}(P) = D_{st}^{base} \u00b7 (P / P_{s}^{base})^{\u03b5_{s}},    \u03b5_{s} < 0", "2.38")

hint(doc, "\u03b5_s \u2014 цінова еластичність: |\u03b5| < 1 для premium (Suite, Presidential), "
     "|\u03b5| > 1 для масового сегменту (Standard). Значення калібровані за літературою "
     "(Zhu et al., 2022; Bandalouski et al., 2021).")

body(doc, "Задача максимізації доходу:", bold_start="")
eq(doc, "max_{P} R = \u2211_{s=1}^{S} \u2211_{t=1}^{H} P_{st} \u00b7 D_{st}(P_{st})", "2.39")
eq(doc, "\u2211_{t} D_{st}(P_{st}) \u2264 C_{s} \u00b7 H,    P_{s}^{min} \u2264 P_{st} \u2264 P_{s}^{max}", "2.40")

hint(doc, "Метод розв\u2019язання: SLSQP (Sequential Least Squares Programming) "
     "з бібліотеки scipy. Обґрунтувати вибір: нелінійна задача з гладкими функціями, "
     "обмеження-нерівності, помірна розмірність (S\u00d7H змінних). "
     "Стартова точка: x\u2080 = P^{base} (історичний ADR).")

body(doc, "Інтеграція з двоярусним прогнозуванням:", bold_start="")

hint(doc, "Оперативне ціноутворення (щоденне): D^{base} із задачі Б (MAPE ~6%) "
     "\u2192 висока точність рекомендованих тарифів. "
     "Стратегічне ціноутворення (місячне): D^{base} із задачі А (MAPE ~19%) "
     "\u2192 ширші тарифні діапазони як буфер невизначеності.")

body(doc, "Консервативна стратегія:", bold_start="")
eq(doc, "D_{st}^{cons} = CI_{st}^{lower}", "2.41")

hint(doc, "Нижня межа конформного інтервалу як базовий попит "
     "\u2192 гарантований дохід навіть за песимістичного сценарію.")

fig(doc, "2.5",
    "Інтеграція прогнозування та ціноутворення: "
    "прогноз попиту \u2192 функція D(P) \u2192 SLSQP \u2192 оптимальні тарифи")

add_table(doc, "2.9", "Параметри моделі ціноутворення (6 типів номерів)",
    ["Тип номера", "Ємність", "P\u2098\u1d62\u2099 (\u20ac)", "P\u2098\u2090\u2093 (\u20ac)", "Еластичність (\u03b5)"],
    [
        ["A (Standard)", "120", "50", "160", "\u22121.5"],
        ["D (Deluxe)", "30", "70", "200", "\u22121.3"],
        ["E (Superior)", "15", "75", "210", "\u22121.3"],
        ["F (Family)", "8", "100", "280", "\u22121.1"],
        ["G (Suite)", "5", "110", "300", "\u22121.0"],
        ["H (Presidential)", "3", "120", "350", "\u22120.8"],
    ]
)


# ═══ 2.8 ═══
h1(doc, "2.8. Загальна архітектура системи")

body(doc, "Розроблена система складається з п\u2019яти логічних шарів: "
     "шар даних, шар ознак, шар моделей, шар оптимізації та шар представлення.")

hint(doc, "Два операційні режими: "
     "(1) Оперативний: щоденно, горизонт 7 днів, OTB з PMS, "
     "задача Б \u2192 динамічне ціноутворення \u2192 панель revenue manager. "
     "(2) Стратегічний: щотижня, горизонт 30 днів, без OTB, "
     "задача А \u2192 планування ресурсів (персонал, закупки, маркетинг).")

hint(doc, "API-інтерфейс: "
     "POST /api/v1/predict/demand \u2014 прогноз із зазначенням ярусу, ваг, інтервалів. "
     "POST /api/v1/optimize/pricing \u2014 оптимальні тарифи. "
     "GET /health \u2014 стан моделі, метрики по ярусах. "
     "Панель управління (Streamlit): симулятор revenue manager, "
     "прогноз попиту, ціноутворення, аналітика, інформація про моделі. "
     "Детальна реалізація \u2014 Розділ 3.")

fig(doc, "2.6",
    "Повна архітектура системи: 5 шарів, два потоки "
    "(задача А \u2014 стратегічний / задача Б \u2014 оперативний)")


# ═══ Висновки ═══
h1(doc, "Висновки до розділу 2")

body(doc, "1. Задачу керування завантаженістю формалізовано як дві взаємопов\u2019язані "
     "підзадачі: прогнозування попиту (задача А) та прогнозування за поточними "
     "бронюваннями (задача Б), що відповідає усталеній класифікації в літературі "
     "(Viverit et al., 2023; Ampountolas, 2025).")

body(doc, "2. Розроблено єдиний шестимодельний ансамбль (SARIMAX, ETS, LightGBM, "
     "CatBoost, BiLSTM з корекцією залишків, STL+LightGBM), що працює в обох режимах "
     "з автоматичною адаптацією ваг за принципом мінімальної дисперсії портфеля.")

body(doc, "3. OTB-ознаки формалізовані з гарантіями часової коректності. "
     "ML-компонент додає значущу цінність поверх OTB-baseline "
     "(12.10% \u2192 6.12% MAPE, \u22126 п.п.).")

body(doc, "4. Конформне прогнозування інтегровано для кількісної оцінки невизначеності "
     "з адаптивними інтервалами (вужчими для задачі Б, ширшими для задачі А).")

body(doc, "5. Ціноутворення формалізовано як задачу нелінійної оптимізації "
     "з ізоеластичною функцією попиту та інтеграцією прогнозів обох задач.")

body(doc, "6. Двоярусна архітектура об\u2019єднує прогнозування попиту "
     "та прогнозування за бронюваннями в єдину систему підтримки рішень, "
     "що відповідає найкращим практикам галузі.")


# ─── Save ───
path = "/home/ArtemP/study/magister/Rozdil_2_Rozrobka_Modeli.docx"
doc.save(path)
print(f"Saved: {path}")
