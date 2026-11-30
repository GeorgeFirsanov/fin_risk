"""Строит графики по обезличенным сводкам первичного анализа."""

import json
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

HERE = Path(__file__).resolve().parent
BAD = "#146574"
GOOD = "#9b4b35"


def percent_label(value: float) -> str:
    return f"{value:.1f}".replace(".", ",") + "%"


def count_label(value: int) -> str:
    return f"{value:,}".replace(",", " ")


def configure_axis(axis: Axes, direction: str) -> None:
    """Добавляет сетку по указанной оси и убирает лишние границы графика."""
    axis.set_axisbelow(True)
    axis.grid(axis=direction, color="#e4eaed", linewidth=0.8)
    axis.spines[["top", "right"]].set_visible(False)


def save_figure(figure: Figure, output: Path) -> None:
    """Сохраняет график в PNG по указанному пути и закрывает фигуру."""
    figure.savefig(output, dpi=150)
    plt.close(figure)


def plot_cohorts(cohorts: dict, output: Path) -> None:
    """Сохраняет сравнение числа компаний по годам и типам дат."""
    years = cohorts["years"]
    figure, axis = plt.subplots(figsize=(8.2, 4.4), layout="constrained")
    for key, offset, color, label in (
        ("bad", -0.19, BAD, "Банковский список"),
        ("good", 0.19, GOOD, "Группа сравнения"),
    ):
        bars = axis.bar(
            [year + offset for year in years], cohorts[key], width=0.36, color=color, label=label
        )
        axis.bar_label(bars, padding=3, fontsize=9)
    axis.set(
        title="Годы фиксации риска и условные годы сравнения",
        ylabel="Число компаний",
        xticks=years,
        ylim=(0, 880),
    )
    axis.legend(frameon=False, loc="upper left")
    configure_axis(axis, "y")
    save_figure(figure, output)


def plot_coverage(coverage: dict[str, list[float]], output: Path) -> None:
    """Сохраняет доли компаний с записями или сведениями в текущих срезах."""
    figure, axis = plt.subplots(figsize=(9.8, 5.8), layout="constrained")
    positions = range(len(coverage))
    for index, offset, color, label in (
        (0, -0.18, BAD, "Банковский список"),
        (1, 0.18, GOOD, "Группа сравнения"),
    ):
        values = [pair[index] for pair in coverage.values()]
        bars = axis.barh(
            [position + offset for position in positions],
            values,
            height=0.33,
            color=color,
            label=label,
        )
        axis.bar_label(bars, [percent_label(value) for value in values], padding=4, fontsize=9)
    axis.set(
        title="Записи и сведения в текущих срезах",
        xlabel="Доля компаний внутри группы, %",
        yticks=positions,
        yticklabels=list(coverage),
        xlim=(0, 111),
    )
    axis.invert_yaxis()
    axis.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.07), ncols=2)
    configure_axis(axis, "x")
    save_figure(figure, output)


def plot_history(rfsd: dict, total: int, output: Path) -> None:
    """Сохраняет покрытие двумя отчётами по датам среза и окнам RFSD."""
    periods = rfsd["companies_with_two_reports"]
    figure, axis = plt.subplots(figsize=(8.2, 4.5), layout="constrained")
    for index, offset, color, label in (
        (0, -0.19, GOOD, "RFSD 2022–2025"),
        (1, 0.19, BAD, "RFSD 2016–2025"),
    ):
        counts = [pair[index] for pair in periods.values()]
        shares = [100 * count / total for count in counts]
        bars = axis.bar(
            [position + offset for position in range(len(periods))],
            shares,
            width=0.34,
            color=color,
            label=label,
        )
        labels = [
            f"{count_label(count)} · {percent_label(share)}"
            for count, share in zip(counts, shares, strict=True)
        ]
        axis.bar_label(bars, labels, padding=4)
    axis.set(
        title=f"Доступны минимум два годовых отчёта · {count_label(total)} компаний",
        ylabel="Доля компаний, %",
        xticks=range(len(periods)),
        xticklabels=list(periods),
        ylim=(0, 100),
    )
    axis.legend(frameon=False, ncols=2, loc="upper right")
    configure_axis(axis, "y")
    save_figure(figure, output)


def plot_quality(rfsd: dict, quality: dict, output: Path) -> None:
    """Сохраняет состав строк RFSD и сверку отчётности с банковской выгрузкой."""
    rows = rfsd["rows_by_type"]
    matches = quality["comparison_fields_in_rfsd_bank_pct"]
    figure, (left, right) = plt.subplots(1, 2, figsize=(13, 4.3), layout="constrained")
    for axis, values, labels, title, xlabel, color, limit in (
        (
            left,
            rows,
            [count_label(value) for value in rows.values()],
            "Тип строки RFSD",
            "Число пар «компания × год»",
            BAD,
            14500,
        ),
        (
            right,
            matches,
            [percent_label(value) for value in matches.values()],
            "Совпадение RFSD с выгрузкой банка",
            "Доля совпавших значений, %",
            GOOD,
            111,
        ),
    ):
        bars = axis.barh(list(values), list(values.values()), color=color, height=0.55)
        axis.bar_label(bars, labels, padding=4)
        axis.set(title=title, xlabel=xlabel, xlim=(0, limit))
        axis.invert_yaxis()
        configure_axis(axis, "x")
    save_figure(figure, output)


def main() -> None:
    """Читает сводки из соседнего JSON и сохраняет четыре графика в figures."""
    plt.switch_backend("Agg")
    data = json.loads((HERE / "aggregates.json").read_text(encoding="utf-8"))
    output = HERE / "figures"
    output.mkdir(exist_ok=True)
    cohorts = data["cohorts"]
    plot_cohorts(cohorts, output / "cohorts.png")
    plot_coverage(data["snapshot_coverage_pct"], output / "coverage.png")
    plot_history(data["rfsd"], sum(cohorts["bad"]), output / "history.png")
    plot_quality(data["rfsd"], data["quality"], output / "quality.png")


if __name__ == "__main__":
    main()
