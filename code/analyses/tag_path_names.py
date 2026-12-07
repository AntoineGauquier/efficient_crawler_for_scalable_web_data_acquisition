import json
import re
import sys
from collections import Counter

from replica_graph import load_replica_graph

STYLE_TOOL_NAME = re.compile(r"^(?:css|sc|jsx|emotion|svelte|chakra|mui)-[A-Za-z0-9_-]{4,}$|^jss\d+$|^makeStyles-|^[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9-]+__[A-Za-z0-9_-]{5}$")
SIMPLE_NAME = re.compile(r"^[A-Za-z_-]+\d{1,4}$")
VOLATILITY_MAX_PAGES = 5
USAGE = "Usage: python3 tag_path_names.py <replica.db> <table> <starting_url> <output.json> [processes=4]"


def names(tag_path):
    out = []
    for element in tag_path.split("/"):
        if "#" in element:
            element, identifier = element.split("#", 1)
            out.append(identifier)
        if "." in element:
            out += element.split(".", 1)[1].split()
    return out


def is_style_tool_name(name):
    return bool(STYLE_TOOL_NAME.match(name))


def is_cms_identifier(name):
    digits, letters = sum(c.isdigit() for c in name), sum(c.isalpha() for c in name)
    return not is_style_tool_name(name) and len(name) >= 5 and digits >= 2 and letters >= 2 and not SIMPLE_NAME.match(name)


def percentage(count, total):
    return round(100 * count / total, 3) if total else None


def tag_path_name_statistics(reachable, page_links):
    tokens = {}
    pages_with_name = Counter()
    for page in reachable:
        page_names = set()
        for _, tag_path in page_links[page]:
            if tag_path not in tokens:
                tokens[tag_path] = names(tag_path)
            page_names.update(tokens[tag_path])
        pages_with_name.update(page_names)
    volatile = {n for n, count in pages_with_name.items() if count <= VOLATILITY_MAX_PAGES}
    flags = {tp: (any(is_style_tool_name(n) for n in ns), any(is_cms_identifier(n) for n in ns),
                  any(n in volatile for n in ns), not ns) for tp, ns in tokens.items()}
    occurrences = [tp for page in reachable for _, tp in page_links[page]]
    links_with_name = Counter()
    for tp in occurrences:
        for name in set(tokens[tp]):
            links_with_name[name] += 1
    cms_names = [n for n in pages_with_name if is_cms_identifier(n)]
    cms_weight = sum(links_with_name[n] for n in cms_names)
    volatile_cms_weight = sum(links_with_name[n] for n in cms_names if n in volatile)
    return {
        "links": len(occurrences),
        "distinct_tag_paths": len(tokens),
        "distinct_names": len(pages_with_name),
        "links_with_volatile_name_%": percentage(sum(flags[tp][2] for tp in occurrences), len(occurrences)),
        "links_with_style_tool_name_%": percentage(sum(flags[tp][0] for tp in occurrences), len(occurrences)),
        "links_with_cms_identifier_%": percentage(sum(flags[tp][1] for tp in occurrences), len(occurrences)),
        "links_without_class_or_id_%": percentage(sum(flags[tp][3] for tp in occurrences), len(occurrences)),
        "volatile_share_of_cms_identifier_occurrences_%": percentage(volatile_cms_weight, cms_weight),
    }


if __name__ == "__main__":
    if len(sys.argv) not in (5, 6):
        sys.exit(USAGE)
    db_path, table, starting_url, output_path = sys.argv[1:5]
    processes = int(sys.argv[5]) if len(sys.argv) == 6 else 4
    reachable, page_links, _, _ = load_replica_graph(db_path, table, starting_url, processes)
    result = {"site": table, "reachable_html_pages": len(reachable), **tag_path_name_statistics(reachable, page_links)}
    with open(output_path, "w") as f:
        json.dump(result, f, indent=1)
