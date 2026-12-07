import re
from collections import Counter
from urllib.parse import unquote, urlparse

from lxml import html

NON_HTML_BODY = "Either no HTML resource, or no CT in headers."
REDIRECTIONS = [301, 302, 303, 307, 308]
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
MAX_LEN_FROM_ROOT = 350
PROLOGUE = re.compile(r"<\?xml\s.*?\?>")


def extract_urls_from_html(html_content):
    tree = html.fromstring(re.sub(PROLOGUE, "", html_content))
    base_element = tree.find(".//base")
    base_url = base_element.get("href") if base_element is not None else None
    urls = []
    for xpath in ("//a/@href", "//area/@href", "//frame/@src", "//iframe/@src"):
        urls.extend(tree.xpath(xpath))
    return urls, base_url


def is_url_on_same_or_sub_domain(starting_url, url_to_check):
    if urlparse(url_to_check).hostname is None:
        return False
    root = urlparse(starting_url).hostname.split(".")
    root.reverse()
    if root[-1] == "www":
        root = root[:-1]
    candidate = urlparse(url_to_check).hostname.split(".")
    candidate.reverse()
    if candidate[-1] == "www":
        candidate = candidate[:-1]
    return len(root) <= len(candidate) and root == candidate[:len(root)]


def too_many_repeated_fragments(url, k):
    last_url = url
    while unquote(last_url) != last_url:
        last_url = unquote(last_url)
    parsed = urlparse(last_url)
    atoms = parsed.path.split("/")
    for element in parsed.query.split("&"):
        atoms.extend(element.split("=") if "=" in element else element)
    return any(count >= k for count in Counter(atoms).values())


def is_accepted(starting_url, new_url):
    return (is_url_on_same_or_sub_domain(starting_url, new_url)
            and len(new_url) <= len(starting_url) + MAX_LEN_FROM_ROOT
            and not too_many_repeated_fragments(new_url, 3))
