"""Build the Neural FCA report and printable slides from saved results."""

import argparse
from html import escape
import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

INK = "#142833"
TEAL = "#006D6A"
MUTED = "#49626F"
LIGHT = "#E8F4F2"
LINE = "#CBD9DD"
PAPER = "#FFFFFF"
COURSE = "https://github.com/MariiaZueva/neuralFCA"
PAPER_URL = "https://doi.org/10.1007/978-3-319-60438-1_64"
DATA = "https://doi.org/10.5281/zenodo.3960218"


def register_fonts(explicit):
    candidates = [explicit] if explicit else [
        Path("/usr/share/fonts/truetype/dejavu"), Path("/opt/homebrew/share/fonts"),
        Path("/usr/local/share/fonts"), Path.home() / "Library/Fonts",
        Path("C:/Windows/Fonts"),
    ]
    for directory in candidates:
        if all((directory / f"DejaVuSans{suffix}.ttf").is_file() for suffix in ("", "-Bold")):
            pdfmetrics.registerFont(TTFont("DV", str(directory / "DejaVuSans.ttf")))
            pdfmetrics.registerFont(TTFont("DV-Bold", str(directory / "DejaVuSans-Bold.ttf")))
            pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-Bold",
                                          italic="DV", boldItalic="DV-Bold")
            return
    raise FileNotFoundError("Pass --fonts with the directory containing DejaVuSans.ttf and DejaVuSans-Bold.ttf")


def styled(size=10, leading=15, color=INK, bold=False, before=0, after=7):
    return ParagraphStyle("expl", fontName="DV-Bold" if bold else "DV", fontSize=size,
                          leading=leading, textColor=colors.HexColor(color), alignment=TA_LEFT,
                          spaceBefore=before, spaceAfter=after)


def pct(value, digits=1):
    return f"{100 * value:.{digits}f}%".replace(".", ",")


def decimal(value, digits=3):
    return f"{value:.{digits}f}".replace(".", ",")


def weight(value):
    return f"{value:+.3f}".replace("-", "−").replace(".", ",")


def para(text):
    return Paragraph(text, styled())


def section(title):
    return Paragraph(title, styled(12, 17, TEAL, bold=True, before=11, after=5))


def heading(tag, title, lead):
    return [Paragraph(tag, styled(9, 12, TEAL, bold=True, after=9)),
            Paragraph(title, styled(24, 29, INK, bold=True, after=10)),
            Paragraph(lead, styled(10.5, 15, MUTED, after=10))]


def grid(headers, rows, widths):
    header = [Paragraph(escape(str(value)), styled(8, 11, PAPER, bold=True, after=0))
              for value in headers]
    body = [[Paragraph(escape(str(value)), styled(8.4, 11, after=0)) for value in row] for row in rows]
    table = Table([header, *body], colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(TEAL)),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F7F7")]),
        ("LINEBELOW", (0, 0), (-1, -1), 0.45, colors.HexColor(LINE)),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return table


def figure(path, max_width, max_height):
    img = Image(str(path))
    factor = min(max_width / img.imageWidth, max_height / img.imageHeight)
    img.drawWidth, img.drawHeight = img.imageWidth * factor, img.imageHeight * factor
    img.hAlign = "CENTER"
    return img


def footnote(text):
    return Paragraph(text, styled(8.4, 12, MUTED, after=6))


class Results:
    def __init__(self, path):
        self.path = path
        self.reference = self.obj("reference")
        self.examples = self.obj("examples")
        self.test = self.table("metrics_test")
        self.tune = self.table("ablation_validation")
        self.aggregate = self.test.groupby("model").agg(
            mean=("macro_f1", "mean"), sd=("macro_f1", "std"),
            accuracy=("accuracy", "mean"), auc=("macro_auc_ovr", "mean")
        ).sort_values("mean", ascending=False)
        self.validation = self.tune.groupby("name").agg(
            f1=("macro_f1", "mean"), loss=("log_loss", "mean"), coverage=("train_coverage", "mean")
        )

    def table(self, name, **kwargs):
        return pd.read_csv(self.path / f"{name}.csv", **kwargs)

    def obj(self, name):
        return json.loads((self.path / f"{name}.json").read_text(encoding="utf-8"))


def report_pdf(path, r):
    ref = r.reference
    tuned = r.aggregate.loc["Neural FCA (tuned)"]
    logistic = r.aggregate.loc["Logistic"]
    lattice_size = f"{ref['lattice_count']:,}".replace(",", " ")
    flow = heading("ORDERED SETS FOR DATA ANALYSIS   /   NEURAL FCA",
                   "Нейросеть из дизъюнктивных понятий",
                   "Классификация Palmer Penguins и разбор пути от признака к виду")
    flow += [
        para(f"<b>Результат.</b> Средняя macro-F1 составила {decimal(tuned['mean'])} у настроенной Neural FCA "
             f"и {decimal(logistic['mean'])} у логистической регрессии на исходных признаках. "
             "В Neural FCA скрытые узлы имеют интенции из измеримых признаков и проверяемые объёмы."),
        section("Данные"),
        para("Palmer Penguins содержит 344 наблюдения. Предсказываем вид Adelie, Chinstrap или Gentoo по длине "
             "и глубине клюва, длине ласта, массе тела и полу. Исключаем остров и год, чтобы сравнить модели "
             "по морфологии и полу. Пропущенные измерения заполняются медианой train, а отдельный индикатор "
             "обозначает наличие пропуска. Пол представлен категориями female, male и неизвестен."),
        figure(r.path / "eda.png", 494, 174),
        footnote("Рис. 1. Измерения клюва и ласта. Справочные распределения построены по полному CSV."),
        section("Настройка и тестирование"),
        para(f"Для seed 35, 57, 91 строим стратифицированные разбиения: {ref['n_train']} объектов train "
             f"и {ref['n_test']} test. Внутри train выделяем {ref['n_validation']} объектов для валидации. "
             "Пороги, решётка, отбор понятий и инициализация рассчитываются на inner train. Из 13 вариантов "
             "выбираем лучший по macro-F1, при равенстве по меньшей log loss и размеру сети. Переобучаем "
             "победителя на полном train. Основная метрика даёт одинаковый вес каждому виду."),
        grid(["Бинаризация", "Границы по тренировочным данным"], [
            ("Квантили", "1/3 и 2/3 распределения каждого измерения."),
            ("Равные интервалы", "Три равные части тренировочного диапазона."),
            ("Энтропийная", "Дерево до трёх листьев для каждого измерения."),
        ], [154, 336]),
        PageBreak(),
    ]

    flow += heading("МЕТОД", "От формального контекста к сети",
                    "Скрытые узлы соответствуют понятиям, а рёбра между ними задаются отношением покрытия")
    flow += [
        para("Признак m задаёт множество объектов E(m). Для интенции B дизъюнктивный объём A равен "
             "объединению E(m) по m ∈ B. Замыкание A возвращает все m, для которых E(m) ⊆ A. "
             "Монотонность означает, что при включении объёмов интенции также вложены."),
        para(f"Перечисляем точные объединения битовых объёмов. Для seed 35 полный контекст дал "
             f"{lattice_size} понятий. Диаграмма с интенциями длины не более 2 содержит "
             f"{ref['diagram_count']} понятий. Среди кандидатов с поддержкой 6–90% жадно отбираем до N "
             "понятий, чередуя классы. Базовый критерий — F1 понятия для класса. Приоритизируем новые "
             "положительные объекты, чтобы уменьшить повторное покрытие."),
        figure(r.path / "network_fragment.png", 494, 190),
        footnote("Рис. 2. Фрагмент сети seed 35. Цвет и толщина ребра показывают знак и модуль обученного веса."),
        section("Инициализация и топология"),
        para("Если A<sub>s</sub> ⊂ A<sub>g</sub>, начальный вес ребра из узкого понятия в широкое равен "
             "P(A<sub>s</sub> | A<sub>g</sub>) = |A<sub>s</sub>|/|A<sub>g</sub>|. На выходе стартовый вес "
             "понятия для класса c равен тренировочной P(c | A). Adam обновляет веса фиксированных рёбер "
             "за 380 эпох. Используем кросс-энтропию, L2 = 0,002 и начальный шаг 0,025."),
        para(f"Выбранная модель для seed 35 использует {ref['concept_count']} понятий по слоям "
             f"{' и '.join(str(x) for x in json.loads(ref['levels']))} и {ref['parameters']} параметра. "
             "Базовая топология выводит в классы максимальные понятия. В дополнительном варианте есть "
             "прямой выход из всех выбранных понятий."),
        PageBreak(),
    ]

    flow += heading("ЭКСПЕРИМЕНТ", "Качество классификации и размер сети",
                    "Все внешние метрики сравниваются на одинаковых тестовых выборках")
    flow += [
        grid(["Модель", "Macro-F1", "SD", "Accuracy", "AUC OvR"],
             [(name, decimal(row["mean"]), decimal(row.sd), decimal(row.accuracy), decimal(row.auc))
              for name, row in r.aggregate.iterrows()], [205, 79, 57, 76, 73]),
        footnote("Табл. 1. Среднее и SD по трём тестовым разбиениям. Gaussian NB получает четыре числовых "
                 "измерения. Общая логистическая регрессия использует числовые признаки и one-hot пола."),
        para(f"Тестовая macro-F1 выбранной Neural FCA близка к логистической регрессии на том же "
             f"бинарном контексте. В среднем исходная логистическая регрессия выше на "
             f"{decimal(logistic['mean'] - tuned['mean'])}. Часть различия связана с потерей точности "
             "представления при биннинге. Тестовые выборки разных seed могли пересекаться."),
        section("Что изменилось на внутренней валидации"),
        figure(r.path / "budget.png", 494, 170),
        footnote("Рис. 3. Слева — macro-F1 на validation. Справа — покрытие inner train. Заливка показывает ±1 SD."),
        para(f"При N = 4 macro-F1 была {decimal(r.validation.loc['n04', 'f1'])}, при N = 30 "
             f"достигла {decimal(r.validation.loc['n30', 'f1'])}. Квантили в базовой сети дали "
             f"{decimal(r.validation.loc['reference', 'f1'])}, равные интервалы — "
             f"{decimal(r.validation.loc['equal_width', 'f1'])}. Вариант с выходом из всех понятий дал "
             f"{decimal(r.validation.loc['all_readout', 'f1'])}. Для каждого seed выбиралась своя конфигурация."),
        PageBreak(),
    ]

    flow += heading("ИНТЕРПРЕТАЦИЯ", "Что можно объяснить на конкретном объекте",
                    "Два правильно классифицированных примера из тестовой выборки seed 35")
    for ex in r.examples:
        route = " → ".join([ex["path"][0]["source"], *(step["destination"] for step in ex["path"]),
                             ex["predicted"]])
        flow += [
            section(f"Объект {ex['object_id']} · {ex['predicted']}"),
            para(f"<b>{escape(route)}</b>. Интенция {ex['node']} — {escape(ex['intent'])}. "
                 f"Активация узла {decimal(ex['end_activation'])} даёт вклад {weight(ex['node_contribution'])} "
                 f"в разность логитов с видом {ex['runner_up']}. Модель присваивает вероятность "
                 f"{pct(ex['model_probability'])}. При переключении первого бинарного входа "
                 f"она падает до {pct(ex['probability_when_toggled'])}."),
        ]
    flow += [
        footnote("Переключение одного бита — локальная проверка модели. Оно может создать комбинацию "
                 "атрибутов, которой нет у реального объекта."),
        section("Качество по видам"),
        grid(["Вид", "Precision", "Recall", "F1", "Объектов"], [
            (row["class"], decimal(row.precision), decimal(row.recall), decimal(row.f1), int(row.test_n))
            for _, row in r.table("test_per_class").query(
                "seed == 35 and model == 'Neural FCA (tuned)'").iterrows()
        ], [155, 90, 85, 75, 85]),
        section("Границы вывода"),
        para("На этих данных Neural FCA позволяет проследить, как условия из формального контекста влияют "
             "на решение, и сравнить этот разбор с цепочкой дерева и вкладом координат в логистике. "
             "Учебный эксперимент охватывает один датасет. Для оценки переноса нужен независимый набор."),
        section("Источники"),
        para(f'<link href="{COURSE}" color="{TEAL}">Условия neuralFCA и учебный пример.</link>'),
        para(f'<link href="{PAPER_URL}" color="{TEAL}">Kuznetsov, Makhazhanov, Ushakov (2017). '
             'On Neural Network Architecture Based on Concept Lattices.</link>'),
        para(f'<link href="{DATA}" color="{TEAL}">Horst, Hill, Gorman (2020). Palmer Penguins.</link>'),
    ]

    def footer(cv, doc):
        width, _ = A4
        cv.setStrokeColor(colors.HexColor(LINE))
        cv.line(50, 37, width - 50, 37)
        cv.setFillColor(colors.HexColor(MUTED))
        cv.setFont("DV", 8)
        cv.drawString(50, 24, "NEURAL FCA  /  ОТЧЁТ")
        cv.drawRightString(width - 50, 24, str(doc.page))

    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=49, rightMargin=49,
                            topMargin=46, bottomMargin=50,
                            title="Neural FCA на Palmer Penguins")
    doc.build(flow, onFirstPage=footer, onLaterPages=footer)


def slides_pdf(path, r):
    ref = r.reference
    width, height = 960, 540
    cv = canvas.Canvas(str(path), pagesize=(width, height), title="Neural FCA · Короткая защита")

    def block(x, top, max_width, text, size, color=INK, bold=False):
        item = Paragraph(text, styled(size, size * 1.23, color, bold, after=0))
        _, h = item.wrap(max_width, height)
        item.drawOn(cv, x, height - top - h)

    def picture(file, x, top, max_width, max_height):
        image = figure(r.path / file, max_width, max_height)
        image.drawOn(cv, x, height - top - image.drawHeight)

    def header(tag, title):
        block(57, 43, 845, tag.upper(), 13, TEAL, bold=True)
        block(55, 74, 850, title, 34, bold=True)

    def close(number):
        cv.setStrokeColor(colors.HexColor(LINE))
        cv.line(57, 43, 903, 43)
        block(57, 508, 600, "NEURAL FCA  /  ORDERED SETS FOR DATA ANALYSIS", 10, MUTED)
        block(879, 507, 30, f"{number:02}", 11, MUTED, bold=True)
        cv.showPage()

    cv.setFillColor(colors.HexColor(INK))
    cv.rect(0, 0, width, height, fill=1, stroke=0)
    cv.setFillColor(colors.HexColor("#80D7CA"))
    cv.rect(58, 412, 56, 5, fill=1, stroke=0)
    block(57, 65, 845, "ORDERED SETS FOR DATA ANALYSIS", 13, "#80D7CA", bold=True)
    block(54, 153, 835, "Решётка понятий<br/>как нейросеть", 56, PAPER, bold=True)
    block(58, 336, 715, "Neural FCA на Palmer Penguins", 26, "#BDE4E0")
    block(58, 451, 760, "Классификация трёх видов и разбор двух решений", 15, PAPER)
    cv.showPage()

    header("Данные", "Три вида различаются по морфологии")
    picture("eda.png", 61, 139, 841, 275)
    block(57, 440, 850, "344 объекта. Используем измерения клюва, длину ласта, массу и пол.", 18, MUTED)
    close(2)

    header("От контекста к модели", "Скрытый узел — дизъюнктивное понятие")
    block(58, 149, 784, "Признаки → решётка → понятия → сеть", 20, TEAL, bold=True)
    picture("network_fragment.png", 58, 188, 840, 246)
    block(58, 446, 846, f"Seed 35: {ref['attributes']} входов → {ref['concept_count']} понятий → 3 класса.",
          18, MUTED)
    close(3)

    header("Что даёт отбор понятий", "Четырёх понятий оказалось мало")
    picture("budget.png", 58, 148, 844, 265)
    block(58, 432, 845, f"Macro-F1 на validation растёт с {decimal(r.validation.loc['n04', 'f1'])} "
          f"при N = 4 до {decimal(r.validation.loc['n30', 'f1'])} при N = 30.", 18, MUTED)
    close(4)

    value = decimal(r.aggregate.loc["Neural FCA (tuned)", "mean"])
    header("Результаты", f"Macro-F1 Neural FCA составила {value}")
    picture("test_scores.png", 60, 139, 840, 311)
    block(58, 457, 850, "Точки — среднее по трём тестовым выборкам. Полосы — одно стандартное отклонение.",
          14, MUTED)
    close(5)

    header("Разбор предсказания", "Как длина клюва повлияла на логит")
    ex = r.examples[0]
    route = [ex["path"][0]["source"], *(step["destination"] for step in ex["path"]), ex["predicted"]]
    block(58, 153, 850, f"Объект {ex['object_id']} · {' → '.join(escape(s) for s in route)}", 23, TEAL, True)
    block(58, 225, 840, f"Узел {ex['node']} дал вклад {weight(ex['node_contribution'])} в разность "
          f"логитов с видом {ex['runner_up']}. Выход сети для указанного вида: {pct(ex['model_probability'])}.", 22)
    block(58, 345, 843, "Интенции и объёмы описывают узлы, а обученные веса позволяют "
          "точно разложить предсказание на численные вклады.", 19, MUTED)
    block(57, 449, 850, f'<link href="{PAPER_URL}" color="{TEAL}">Kuznetsov et al. (2017)</link>'
          f'  ·  <link href="{DATA}" color="{TEAL}">Palmer Penguins</link>', 12)
    close(6)
    cv.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--fonts", type=Path)
    args = parser.parse_args()
    register_fonts(args.fonts)
    args.reports.mkdir(exist_ok=True, parents=True)
    results = Results(args.outputs)
    report_pdf(args.reports / "neuralFCA_report.pdf", results)
    slides_pdf(args.reports / "neuralFCA_slides.pdf", results)


if __name__ == "__main__":
    main()
