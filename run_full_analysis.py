"""Run the six stages of the business analytics demo."""

from collections.abc import Callable
import os
from pathlib import Path
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parent


def run_steps(steps: list[tuple[str, Callable[[], None]]]) -> None:
    started = monotonic()
    for number, (name, action) in enumerate(steps, start=1):
        print(f"[{number}/{len(steps)}] {name}", flush=True)
        try:
            action()
        except Exception as exc:
            raise RuntimeError(f"{name}失败: {exc}") from exc
    print(f"全流程完成（{monotonic() - started:.1f} 秒）。")
    print("启动前端: streamlit run app.py")


def run_full_pipeline() -> None:
    os.chdir(ROOT)
    from src.analysis.customer_segmentation import main as segment_customers
    from src.analysis.descriptive_analyzer import main as analyze_sales
    from src.analysis.sentiment_analyzer import main as analyze_sentiment
    from src.analysis.time_series_forecaster import main as forecast_sales
    from src.utils.data_generator import main as generate_data
    from src.utils.data_preprocessor import main as preprocess_data

    run_steps([
        ("生成数据集", generate_data),
        ("数据预处理", preprocess_data),
        ("描述性分析", analyze_sales),
        ("销量预测", forecast_sales),
        ("客户分群", segment_customers),
        ("情感分析", analyze_sentiment),
    ])


if __name__ == "__main__":
    try:
        run_full_pipeline()
    except (ImportError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc
