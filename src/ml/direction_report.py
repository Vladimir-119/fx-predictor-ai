"""Воспроизводимый отчёт из сохранённых результатов; без повторного обучения."""

import argparse
import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from src.config import Settings


def create(report_path: Path) -> tuple[Path, Path, Path]:
    report = json.loads(report_path.read_text())
    results = report["results"]
    protocol = report["protocol"]
    rows = []
    for pair in results:
        for family, metrics in pair["cv"].items():
            rows.append({"pair": pair["pair"], "family": family, **metrics})
    table = pd.DataFrame(rows)
    csv = report_path.with_name("comparison.csv")
    table.to_csv(csv, index=False)
    figure, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    labels = [result["pair"] for result in results]
    positions = np.arange(len(results))
    for column, metric, title in (
        (0, "balanced_accuracy", "CV balanced accuracy (higher is better)"),
        (1, "brier", "CV Brier score (lower is better)"),
    ):
        for field, offset, color, label in (
            ("baseline", -0.08, "#777777", "Best control"),
            ("best_learned", 0.08, "#2166ac", "Best learned by balanced accuracy"),
        ):
            values = [pair["cv"][pair[field]][metric] for pair in results]
            axes[column].scatter(values, positions + offset, color=color, label=label, s=35)
        axes[column].set_yticks(positions, labels)
        axes[column].set_title(title, fontsize=10)
        axes[column].grid(axis="x", alpha=0.2)
    axes[0].axvline(0.5, color="black", linewidth=0.7, linestyle=":")
    for i, pair in enumerate(results):
        gain = pair["balanced_gain"] * 100
        low, high = (value * 100 for value in pair["balanced_gain_familywise_95"])
        axes[2].hlines(i, low, high, color="#2166ac")
        axes[2].scatter([gain], [i], color="#2166ac", s=30)
    axes[2].axvline(0, color="black", linewidth=0.8)
    axes[2].set_yticks(positions, labels)
    axes[2].set_title(
        "Balanced gain vs control, pp\nSimultaneous 95% block-bootstrap intervals", fontsize=10
    )
    axes[2].grid(axis="x", alpha=0.2)
    handles, legend = axes[0].get_legend_handles_labels()
    figure.legend(handles, legend, loc="upper center", ncol=2, frameon=False)
    figure.tight_layout(rect=(0, 0, 1, 0.9))
    png = report_path.with_name("comparison.png")
    figure.savefig(png, dpi=160)
    plt.close(figure)
    lines = [
        "# Прогноз направления: результаты первого протокола",
        "",
        f"MLflow run: `{report['run_id']}`. Все численные результаты взяты из result.json.",
        "",
        "Четыре независимые модели, только история официальных курсов ECB. "
        f"{protocol['evaluation_size']} последовательных прогнозов CV на пару; "
        "обучение на последних "
        f"{protocol['training_size']} наблюдениях, переобучение каждые {protocol['refit_every']} "
        f"публикаций, калибровка на последних {protocol['calibration_size']} наблюдениях.",
        "",
        f"Выбор семейства заканчивается {protocol['development_end']}. Отрезок до "
        f"{protocol['diagnostic_end']} — диагностика, не новая слепая проверка. Более поздний "
        "аудит не использовался при выборе модели; его размер указан ниже.",
        "",
        "Нулевые фактические изменения исключаются из бинарных метрик направления; "
        "их число сохранено отдельно. Вероятности относятся к направлению ненулевого изменения.",
        "",
        "| Пара | Лучший обученный подход | CV balanced accuracy | "
        "Контроль | CV контроля | Выигрыш, п.п. |",
        "|---|---|---:|---|---:|---:|",
    ]
    for pair in results:
        learned, control = pair["best_learned"], pair["baseline"]
        lines.append(
            f"| {pair['pair']} | {learned} | {pair['cv'][learned]['balanced_accuracy']:.2%} "
            f"| {control} | {pair['cv'][control]['balanced_accuracy']:.2%} "
            f"| {pair['balanced_gain'] * 100:+.2f} |"
        )
    supported = [pair["pair"] for pair in results if pair["validated_signal"]]
    conclusion = (
        "Преимущество по CV прошло критерии принятия для: " + ", ".join(supported) + ". "
        "Остальные пары используют контрольные модели."
        if supported
        else "Ни один обученный подход не прошёл критерии принятия. В рабочие alias назначены "
        "контрольные модели, уверенные стрелки для них отключены."
    )
    lines.extend(
        [
            "",
            conclusion,
            "Критерии принятия: выигрыш balanced accuracy от 1 п.п., положительная нижняя "
            "граница блочного bootstrap с поправкой на три обученных семейства "
            "и меньший Brier score.",
            "",
            "`prior` оценивает частоту роста в обучающем окне, `recent_prior` — "
            f"в последних {protocol['calibration_size']} известных изменениях; "
            "`momentum` — частоту роста "
            "при положительном/неположительном последнем изменении (двухсостоянийный контроль).",
            "",
            "Распределение величины движения — смесь эмпирических положительных "
            "и отрицательных доходностей calibration-блока. Точечный прогноз — "
            "медиана смеси. Это упрощённая статистическая модель, без новостей и "
            "макроэкономических признаков.",
            "",
            "Номинальный диапазон 10–90% не означает доказанного покрытия 80% "
            "на новых данных. В коротком аудите фактическое покрытие:",
            "",
        ]
    )
    for pair in results:
        audit = pair.get("audit", {})
        lines.append(
            f"- {pair['pair']}: {audit.get('interval_80_coverage', 0):.1%}, "
            f"n={audit.get('observations', 0):.0f}."
        )
    lines.extend(
        [
            "",
            "Результаты дают воспроизводимую исходную точку и автоматический сбор будущих "
            "прогнозов для проверки. Следующий исследовательский этап должен "
            "проверять новые признаки или постановку на новых временных отрезках, "
            "сохраняя этот протокол и его результаты.",
            "",
        ]
    )
    markdown = report_path.with_name("report.md")
    markdown.write_text("\n".join(lines), encoding="utf-8")
    mlflow.set_tracking_uri(Settings().mlflow_tracking_uri)
    with mlflow.start_run(run_id=report["run_id"]):
        for artifact in (png, csv, markdown, Path(__file__)):
            mlflow.log_artifact(str(artifact), "report")
    return png, csv, markdown


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    for path in create(args.report):
        print(path)


if __name__ == "__main__":
    main()
