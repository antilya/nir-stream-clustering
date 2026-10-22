from math import cos, radians, sin

from . import Article, EngineConfig, run_stream


def demo_articles() -> list[Article]:
    samples_by_day = {
        "2026-01-01": [
            (0, "A"), (0, "A"), (114, "C"), (58, "B"), (135, "C"), (146, "C"), (146, "C"),
        ],
        "2026-01-02": [(68, "B"), (0, "A"), (68, "B"), (68, "B"), (68, "B")],
    }
    articles = []
    for day, samples in samples_by_day.items():
        for degrees, label in samples:
            angle = radians(degrees)
            articles.append(Article(day, (cos(angle), sin(angle)), label))
    return articles


def main() -> None:
    articles = demo_articles()
    budget = 1
    config = EngineConfig()
    print(f"Synthetic stream: {len(articles)} articles, B={budget}/{config.budget_window} arrivals")
    print("t: arrivals. Delay: articles in the class.")

    for delay in (0, 1):
        result = run_stream(articles, budget=budget, delay=delay, config=config)
        print(f"\nm={delay}")
        for transfer in result["transfers"]:
            admitted = transfer["include_time"]
            admission = f"t={admitted}" if admitted is not None else "none"
            print(
                f"  Article {transfer['row_id'] + 1} ({transfer['class_id']}): "
                f"cluster {transfer['source']} -> {transfer['target']} at t={transfer['start']}, "
                f"memory admission {admission}"
            )
        for row in result["classes"]:
            if row["detected"]:
                status = f"detected at t={row['discovery_time']}, delay"
            else:
                status = "undetected, capped delay"
            print(f"  Class {row['class_id']}: {status} {row['delay']}")
