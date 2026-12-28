import os
import re
import html
from pathlib import Path

import pandas as pd
import gradio as gr
import plotly.express as px

from ml_engine import (
    DEFAULT_CATEGORIES,
    load_dataset,
    run_ml_analysis,
    make_metrics_summary,
    save_human_label,
)

# -------------------------------------------------------------------
# DIGITAL HARASSMENT KZ — DASHBOARD + MACHINE LEARNING
# -------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = os.environ.get("DATASET_PATH", str(BASE_DIR / "Digital_Harassment_KZ_dataset.csv"))
FEEDBACK_PATH = os.environ.get("FEEDBACK_PATH", str(BASE_DIR / "feedback.csv"))
MODEL_DIR = os.environ.get("MODEL_DIR", str(BASE_DIR / "models"))

BG = "#050914"
PANEL = "#0B1224"
CYAN = "#22D3EE"
PURPLE = "#A78BFA"
TEXT = "#E5F3FF"

DATA = load_dataset(CSV_PATH)
ML_ANALYSIS = run_ml_analysis(DATA, FEEDBACK_PATH, MODEL_DIR) if not DATA.empty else {
    "available": False,
    "message": f"Датасет не найден: {CSV_PATH}",
}
VIEW_DATA = ML_ANALYSIS.get("data", DATA.copy()) if ML_ANALYSIS.get("available") else DATA.copy()


def safe_text(value):
    if pd.isna(value):
        return ""
    return html.escape(str(value))


def column_values(frame, column):
    if frame.empty or column not in frame:
        return []
    return sorted(frame[column].fillna("Не указано").astype(str).unique().tolist())


CATEGORIES = ["Все категории"] + column_values(DATA, "ml_category_original")
SOURCES = ["Все источники"] + column_values(DATA, "ml_source")
LABEL_CHOICES = DEFAULT_CATEGORIES

def record_choices():
    if DATA.empty:
        return []
    items = []
    for _, row in DATA.iterrows():
        title = str(row.get("ml_title", "Без заголовка")).replace("\n", " ")
        title = title[:95] + ("…" if len(title) > 95 else "")
        items.append(f"{row['row_id']} :: {title}")
    return items


RECORD_CHOICES = record_choices()


# ------------------------- VISUAL STYLE ----------------------------
CSS = """
.gradio-container {
    background:
      radial-gradient(ellipse at top left, rgba(17,27,61,.95) 0%, transparent 42%),
      radial-gradient(ellipse at bottom right, rgba(76,29,149,.16) 0%, transparent 35%),
      #050914 !important;
    color: #E5F3FF !important;
    max-width: 1550px !important;
    margin: auto !important;
}
h1, h2, h3 { color: #22D3EE !important; }
.neon-panel {
    background: linear-gradient(145deg, #0B1224, #0c1730);
    border: 1px solid #164E63;
    border-radius: 14px;
    padding: 16px 20px;
    box-shadow: 0 0 18px rgba(34, 211, 238, .08);
}
.muted { color: #94A3B8; }
button.primary {
    background: linear-gradient(90deg, #0891B2, #7C3AED) !important;
    border: 0 !important;
}
footer { visibility: hidden; }
"""


def empty_plot(title):
    fig = px.bar(title=title)
    fig.update_layout(
        paper_bgcolor=BG, plot_bgcolor=BG, font_color=TEXT,
        margin=dict(l=20, r=20, t=55, b=35)
    )
    return fig


def filter_data(search, category, source):
    if DATA.empty:
        return DATA.copy()
    result = DATA.copy()

    if search and str(search).strip():
        query = re.escape(str(search).strip())
        haystack = result["ml_title"].fillna("") + " " + result["ml_summary"].fillna("")
        result = result[haystack.str.contains(query, case=False, na=False)]

    if category and category != "Все категории":
        result = result[result["ml_category_original"] == category]

    if source and source != "Все источники":
        result = result[result["ml_source"] == source]

    return result


def dashboard_update(search, category, source):
    if DATA.empty:
        return (
            "### ⚠️ Датасет не найден",
            empty_plot("Нет данных"),
            pd.DataFrame(),
        )

    result = filter_data(search, category, source)
    stats = f"""
<div class="neon-panel">

### ◈ DIGITAL HARASSMENT KZ

**{len(DATA):,}** — публикаций в датасете &nbsp;&nbsp; · &nbsp;&nbsp;
**{len(result):,}** — после фильтрации &nbsp;&nbsp; · &nbsp;&nbsp;
**{DATA['ml_category_original'].nunique():,}** — исходных категорий &nbsp;&nbsp; · &nbsp;&nbsp;
**{DATA['ml_source'].nunique():,}** — источников

</div>
"""

    if result.empty:
        fig = empty_plot("Нет публикаций по выбранным фильтрам")
    else:
        counts = (
            result["ml_category_original"].value_counts()
            .rename_axis("Категория").reset_index(name="Публикаций")
        )
        fig = px.bar(
            counts, x="Категория", y="Публикаций", color="Категория",
            color_discrete_sequence=[CYAN, PURPLE, "#0EA5E9", "#C026D3", "#6366F1"],
            title="РАСПРЕДЕЛЕНИЕ ПУБЛИКАЦИЙ ПО КАТЕГОРИЯМ",
        )
        fig.update_layout(
            paper_bgcolor=BG, plot_bgcolor=BG, font_color=TEXT,
            showlegend=False, margin=dict(l=20, r=20, t=65, b=110),
            xaxis_title="", yaxis_title="Количество публикаций",
        )
        fig.update_xaxes(tickangle=-25, gridcolor="#1E293B")
        fig.update_yaxes(gridcolor="#1E293B")

    table = pd.DataFrame({
        "Дата": result["ml_date"],
        "Заголовок": result["ml_title"],
        "Категория": result["ml_category_original"],
        "Источник": result["ml_source"],
        "Ссылка": result["ml_url"],
    })
    return stats, fig, table


def topic_outputs(analysis):
    topic_result = analysis.get("topics", {})
    if not topic_result.get("available"):
        return empty_plot("Недостаточно данных для кластеризации"), pd.DataFrame()
    summary = topic_result["summary"]
    fig = px.bar(
        summary, x="Кластер", y="Публикаций",
        color="Публикаций",
        color_continuous_scale=["#164E63", CYAN, PURPLE],
        title="ПОИСК ПОХОЖИХ ТЕМ: K-MEANS",
    )
    fig.update_layout(
        paper_bgcolor=BG, plot_bgcolor=BG, font_color=TEXT,
        coloraxis_showscale=False, margin=dict(l=20, r=20, t=60, b=150),
        xaxis_title="", yaxis_title="Количество публикаций",
    )
    fig.update_xaxes(tickangle=-25, gridcolor="#1E293B")
    fig.update_yaxes(gridcolor="#1E293B")
    return fig, summary


def anomaly_table(analysis):
    result = analysis.get("anomalies", {})
    if not result.get("available"):
        return pd.DataFrame({"Статус": [result.get("message", "Недоступно")]})
    anomalies = result["anomalies"]
    if anomalies.empty:
        return pd.DataFrame(columns=["Заголовок", "Категория", "Источник", "Оценка необычности"])
    return pd.DataFrame({
        "Заголовок": anomalies["ml_title"],
        "Исходная категория": anomalies["ml_category_original"],
        "Источник": anomalies["ml_source"],
        "Оценка необычности": anomalies["ml_anomaly_score"].round(3),
        "Ссылка": anomalies["ml_url"],
    }).head(30)


def review_queue_table(analysis):
    queue = analysis.get("review_queue", pd.DataFrame())
    if queue.empty:
        return pd.DataFrame({"Статус": ["Нет публикаций, требующих приоритетной проверки."]})
    return pd.DataFrame({
        "ID": queue["row_id"],
        "Заголовок": queue["ml_title"],
        "Исходная метка": queue["ml_category_original"],
        "Прогноз ML": queue["review_prediction"],
        "Уверенность": queue["review_confidence"].round(3),
        "Кластер": queue.get("ml_cluster_name", "—"),
        "Необычный текст": queue["ml_anomaly"].fillna(False).map({True: "Да", False: "Нет"}),
    })


def refresh_ml():
    global DATA, ML_ANALYSIS, VIEW_DATA, CATEGORIES, SOURCES, RECORD_CHOICES

    # Reload the CSV so newly collected RSS records can be analysed without restarting the app.
    DATA = load_dataset(CSV_PATH)
    CATEGORIES = ["Все категории"] + column_values(DATA, "ml_category_original")
    SOURCES = ["Все источники"] + column_values(DATA, "ml_source")
    RECORD_CHOICES = record_choices()

    if DATA.empty:
        msg = f"Датасет не найден или пуст: {CSV_PATH}"
        empty = pd.DataFrame()
        return (
            msg, empty_plot(msg), empty, empty, empty, None,
            "### Датасет не найден", empty_plot(msg), empty,
            gr.update(choices=["Все категории"], value="Все категории"),
            gr.update(choices=["Все источники"], value="Все источники"),
            gr.update(choices=[], value=None),
            "Нет публикаций для проверки.",
        )

    ML_ANALYSIS = run_ml_analysis(DATA, FEEDBACK_PATH, MODEL_DIR)
    VIEW_DATA = ML_ANALYSIS.get("data", DATA.copy())
    metrics = make_metrics_summary(ML_ANALYSIS)
    topic_fig, topics = topic_outputs(ML_ANALYSIS)
    anomalies = anomaly_table(ML_ANALYSIS)
    queue = review_queue_table(ML_ANALYSIS)
    feedback_file = FEEDBACK_PATH if os.path.exists(FEEDBACK_PATH) else None
    overview = dashboard_update("", "Все категории", "Все источники")
    first_choice = RECORD_CHOICES[0] if RECORD_CHOICES else None

    return (
        metrics, topic_fig, topics, anomalies, queue, feedback_file,
        overview[0], overview[1], overview[2],
        gr.update(choices=CATEGORIES, value="Все категории"),
        gr.update(choices=SOURCES, value="Все источники"),
        gr.update(choices=RECORD_CHOICES, value=first_choice),
        selected_record_details(first_choice),
    )


def selected_record_details(choice):
    if not choice or DATA.empty:
        return "Выберите публикацию для просмотра."
    row_id = str(choice).split(" :: ", 1)[0]
    found = DATA[DATA["row_id"].astype(str) == row_id]
    if found.empty:
        return "Публикация не найдена."
    row = found.iloc[0]
    return f"""
### {safe_text(row['ml_title'])}

**Дата:** {safe_text(row['ml_date'])}  
**Источник:** {safe_text(row['ml_source'])}  
**Исходная категория:** {safe_text(row['ml_category_original'])}

**Краткое описание**

{safe_text(row['ml_summary']) or 'Краткое описание отсутствует.'}

**Ссылка:** {safe_text(row['ml_url'])}
"""


def save_review(choice, label, note):
    if not choice:
        return "⚠️ Выберите публикацию."
    if not label:
        return "⚠️ Выберите подтверждённую категорию."
    row_id = str(choice).split(" :: ", 1)[0]
    try:
        save_human_label(row_id, label, FEEDBACK_PATH, note or "")
        return f"✅ Ручная метка для записи {row_id} сохранена. ML-анализ будет перестроен."
    except Exception as exc:
        return f"❌ Не удалось сохранить метку: {exc}"


# --------------------------- INTERFACE -----------------------------
# Prepare initial values before the app is served.
if not DATA.empty:
    INITIAL_OVERVIEW = dashboard_update("", "Все категории", "Все источники")
    INITIAL_METRICS = make_metrics_summary(ML_ANALYSIS)
    INITIAL_TOPIC_FIG, INITIAL_TOPIC_TABLE = topic_outputs(ML_ANALYSIS)
    INITIAL_ANOMALIES = anomaly_table(ML_ANALYSIS)
    INITIAL_REVIEW_QUEUE = review_queue_table(ML_ANALYSIS)
    INITIAL_FEEDBACK_FILE = FEEDBACK_PATH if os.path.exists(FEEDBACK_PATH) else None
else:
    INITIAL_OVERVIEW = (
        "### ⚠️ Датасет не найден",
        empty_plot("Нет данных"),
        pd.DataFrame(),
    )
    INITIAL_METRICS = "Датасет не найден."
    INITIAL_TOPIC_FIG = empty_plot("Нет данных")
    INITIAL_TOPIC_TABLE = pd.DataFrame()
    INITIAL_ANOMALIES = pd.DataFrame()
    INITIAL_REVIEW_QUEUE = pd.DataFrame()
    INITIAL_FEEDBACK_FILE = None



THEME = gr.themes.Base(
    primary_hue="cyan",
    secondary_hue="purple",
    neutral_hue="slate",
)

with gr.Blocks(title="Digital Harassment KZ — ML Analytics") as demo:

    gr.Markdown("""
# ◈ DIGITAL HARASSMENT KZ
### Адаптивная аналитическая система цифровых угроз
**Казахстан · Новостной мониторинг · Machine Learning · Data Analytics**
""")

    with gr.Tabs():
        with gr.Tab("⌂ Главная аналитика"):
            search = gr.Textbox(
                label="Поиск по публикациям",
                placeholder="Введите ключевое слово или фразу...",
            )
            with gr.Row():
                category_filter = gr.Dropdown(
                    choices=CATEGORIES, value="Все категории", label="Категория"
                )
                source_filter = gr.Dropdown(
                    choices=SOURCES, value="Все источники", label="Источник"
                )
            overview_stats = gr.Markdown(value=INITIAL_OVERVIEW[0])
            overview_chart = gr.Plot(value=INITIAL_OVERVIEW[1], label="Распределение по категориям")
            overview_table = gr.Dataframe(
                value=INITIAL_OVERVIEW[2],
                label="Новостные публикации",
                interactive=False,
                wrap=True,
            )
            for control in [search, category_filter, source_filter]:
                control.change(
                    fn=dashboard_update,
                    inputs=[search, category_filter, source_filter],
                    outputs=[overview_stats, overview_chart, overview_table],
                )

        with gr.Tab("🧠 ML-анализ"):
            gr.Markdown("""
## Машинное обучение и поиск закономерностей

Модуль использует TF-IDF и Logistic Regression для предварительной классификации,
K-Means для группировки похожих публикаций и Isolation Forest для обнаружения
нетипичных текстовых наблюдений.
""")
            refresh_button = gr.Button("⟳ Пересчитать ML-анализ", variant="primary")
            ml_summary = gr.Markdown(value=INITIAL_METRICS)
            with gr.Row():
                cluster_chart = gr.Plot(value=INITIAL_TOPIC_FIG, label="Обнаруженные тематические кластеры")
            cluster_table = gr.Dataframe(
                value=INITIAL_TOPIC_TABLE,
                label="Состав кластеров и ключевые слова",
                interactive=False,
                wrap=True,
            )
            gr.Markdown("""
### Публикации с необычными текстовыми признаками

Это не означает, что публикация содержит подтверждённую угрозу. Модуль только
отмечает тексты, которые отличаются от общей структуры данного датасета.
""")
            anomalies_view = gr.Dataframe(
                value=INITIAL_ANOMALIES,
                label="Результаты Isolation Forest",
                interactive=False,
                wrap=True,
            )
            review_queue_view = gr.Dataframe(
                value=INITIAL_REVIEW_QUEUE,
                label="Очередь публикаций для ручной проверки",
                interactive=False,
                wrap=True,
            )
            feedback_download = gr.File(value=INITIAL_FEEDBACK_FILE, label="Файл ручной разметки feedback.csv")

        with gr.Tab("✍ Обучение на проверенных примерах"):
            gr.Markdown("""
## Контролируемое улучшение модели

Выберите публикацию, проверьте её содержание и укажите правильную категорию.
Подтверждённая метка будет сохранена в `feedback.csv` и получит больший вес
при следующем обучении классификатора.

Модель не использует собственные прогнозы как подтверждённую истину:
это помогает не накапливать ошибки автоматически.
""")
            review_item = gr.Dropdown(
                choices=RECORD_CHOICES,
                label="Публикация для проверки",
                value=RECORD_CHOICES[0] if RECORD_CHOICES else None,
                filterable=True,
            )
            record_details = gr.Markdown(
                value=selected_record_details(RECORD_CHOICES[0]) if RECORD_CHOICES else "Датасет не найден."
            )
            review_item.change(
                fn=selected_record_details,
                inputs=[review_item],
                outputs=[record_details],
            )
            verified_label = gr.Dropdown(
                choices=LABEL_CHOICES,
                label="Подтверждённая категория",
                value=LABEL_CHOICES[0],
            )
            reviewer_note = gr.Textbox(
                label="Комментарий проверяющего (необязательно)",
                placeholder="Почему выбрана эта категория?",
                lines=2,
            )
            save_button = gr.Button("Сохранить метку и переобучить модель", variant="primary")
            feedback_status = gr.Markdown()
            save_button.click(
                fn=save_review,
                inputs=[review_item, verified_label, reviewer_note],
                outputs=[feedback_status],
            ).then(
                fn=refresh_ml,
                inputs=[],
                outputs=[
                    ml_summary, cluster_chart, cluster_table,
                    anomalies_view, review_queue_view, feedback_download,
                    overview_stats, overview_chart, overview_table,
                    category_filter, source_filter, review_item, record_details,
                ],
            )

    refresh_button.click(
        fn=refresh_ml,
        inputs=[],
        outputs=[
            ml_summary, cluster_chart, cluster_table,
            anomalies_view, review_queue_view, feedback_download,
            overview_stats, overview_chart, overview_table,
            category_filter, source_filter, review_item, record_details,
        ],
    )

    gr.Markdown("""
---
**Важно:** исходные категории датасета являются предварительными метками.
Cross-validation Macro F1 и Accuracy показывают согласие модели с этими метками,
а не экспертно подтверждённую точность. Кластеры и аномалии предназначены
для исследовательского анализа и требуют интерпретации человеком.
""")




if __name__ == "__main__":
    share = os.environ.get("GRADIO_SHARE", "false").lower() == "true"
    demo.launch(share=share, theme=THEME, css=CSS)
