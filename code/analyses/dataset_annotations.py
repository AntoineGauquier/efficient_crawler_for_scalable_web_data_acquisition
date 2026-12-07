import json
import sys

from replica_graph import load_replica_graph

USAGE = "Usage: python3 dataset_annotations.py <replica.db> <table> <starting_url> <output.json> [processes=4]"


def percentage(count, total):
    return round(100 * count / total, 3) if total else None


def dataset_annotation_statistics(reachable, targets, annotations):
    linked_targets = set().union(*(targets[p] for p in reachable)) if reachable else set()
    annotated = [p for p in reachable if annotations[p]["dataset"]]
    announced = set().union(*(annotations[p]["announced_targets"] for p in reachable)) if reachable else set()
    return {
        "reachable_html_pages": len(reachable),
        "linked_targets": len(linked_targets),
        "pages_with_json_ld_%": percentage(sum(annotations[p]["json_ld"] for p in reachable), len(reachable)),
        "pages_with_dataset_annotation": len(annotated),
        "annotated_pages_linking_targets_%": percentage(sum(1 for p in annotated if targets[p]), len(annotated)),
        "targets_announced_by_annotations": len(announced),
        "targets_announced_but_not_linked": len(announced - linked_targets),
    }


if __name__ == "__main__":
    if len(sys.argv) not in (5, 6):
        sys.exit(USAGE)
    db_path, table, starting_url, output_path = sys.argv[1:5]
    processes = int(sys.argv[5]) if len(sys.argv) == 6 else 4
    reachable, _, targets, annotations = load_replica_graph(db_path, table, starting_url, processes)
    result = {"site": table, **dataset_annotation_statistics(reachable, targets, annotations)}
    with open(output_path, "w") as f:
        json.dump(result, f, indent=1)
