from collections import Counter


def summarize_h1(
    labels: dict[int, str],
    order: list[int],
    baseline_transfers: list[dict],
    class_gains: list[dict],
) -> dict:
    error_rows = {
        transfer["row_id"]
        for transfer in baseline_transfers
        if transfer["eligible"] and transfer["error"]
    }
    class_sizes = Counter()
    early_errors = set()
    for row_id in order:
        label = labels[row_id]
        class_sizes[label] += 1
        if class_sizes[label] <= 3 and row_id in error_rows:
            early_errors.add(label)

    selected = [row for row in class_gains if row["class_id"] in early_errors]
    classes = len(selected)
    articles = sum(class_sizes[row["class_id"]] for row in selected)
    improved = sum(row["gain"] > 0 for row in selected)
    worsened = sum(row["gain"] < 0 for row in selected)
    return {
        "classes": classes,
        "class_share": classes / len(class_sizes) if classes else 0.0,
        "article_share": articles / len(order) if classes else 0.0,
        "mean_gain": sum(row["gain"] for row in selected) / classes if classes else None,
        "improved": improved,
        "worsened": worsened,
        "unchanged": classes - improved - worsened,
        "class_gains": selected,
    }
