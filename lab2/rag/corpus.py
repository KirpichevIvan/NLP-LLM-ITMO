"""Download and verify the PostgreSQL 17 corpus for lab 2."""

import argparse
import json
import re
import time
from datetime import datetime
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin
from urllib.request import HTTPRedirectHandler, Request, build_opener
from zoneinfo import ZoneInfo

from bs4 import BeautifulSoup
from markdownify import MarkdownConverter


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BASE_URL = "https://www.postgresql.org/docs/17/"
PAGES = (
    ("11.1", "indexes-intro", "introduction"),
    ("11.2", "indexes-types", "index-types"),
    ("11.3", "indexes-multicolumn", "multicolumn-indexes"),
    ("11.4", "indexes-ordering", "indexes-and-order-by"),
    ("11.5", "indexes-bitmap-scans", "combining-multiple-indexes"),
    ("11.6", "indexes-unique", "unique-indexes"),
    ("11.7", "indexes-expressional", "indexes-on-expressions"),
    ("11.8", "indexes-partial", "partial-indexes"),
    ("11.9", "indexes-index-only-scans", "index-only-scans-and-covering-indexes"),
    ("11.10", "indexes-opclass", "operator-classes-and-families"),
    ("11.11", "indexes-collations", "indexes-and-collations"),
    ("11.12", "indexes-examine", "examining-index-usage"),
    ("14.1", "using-explain", "using-explain"),
)
FENCED_BLOCK = re.compile(r"^(?P<indent> *)(?P<fence>`{3,})\n(?P<code>.*?)\n(?P=indent)(?P=fence)$", re.M | re.S)


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def download(url):
    opener = build_opener(NoRedirects())
    request = Request(url, headers={"User-Agent": "ITMO-NLP-Lab2/1.0"})
    for attempt in range(1, 4):
        try:
            with opener.open(request, timeout=30) as response:
                return response.read()
        except (URLError, OSError, HTTPException) as error:
            if isinstance(error, HTTPError) and error.code not in {408, 429, 500, 502, 503, 504}:
                raise RuntimeError(f"{url}: {error}") from error
            if attempt == 3:
                raise RuntimeError(f"{url}: download failed after {attempt} attempts: {error}") from error
            print(f"{url}: attempt {attempt} failed ({error}). Retrying.", flush=True)
            time.sleep(2 ** (attempt - 1))


def pre_text(tag):
    return tag.get_text().removeprefix("\n").removesuffix("\n")


class CorpusConverter(MarkdownConverter):
    def convert_a(self, el, text, parent_tags):
        if el.has_attr("id") and not el.has_attr("href"):
            return f'\n\n<a id="{el["id"]}"></a>\n\n'
        return super().convert_a(el, text, parent_tags)

    def convert_pre(self, el, text, parent_tags):
        # Use the original text so formatting inside SQL and plans stays intact.
        code = pre_text(el)
        fence = "`" * max(3, max((len(run) for run in re.findall(r"`+", code)), default=0) + 1)
        return f"\n\n{fence}\n{code}\n{fence}\n\n"


def convert(html, url, section):
    soup = BeautifulSoup(html.decode("utf-8"), "html.parser")
    article = soup.select_one("#docContent > .sect1")
    expected = f"PostgreSQL: Documentation: 17: {section}. "
    if soup.title is None or not " ".join(soup.title.get_text().split()).startswith(expected):
        raise ValueError(f"{url}: unexpected PostgreSQL version or section")
    if article is None:
        raise ValueError(f"{url}: documentation content missing")

    for tag in article.select(".toc, .id_link"):
        tag.decompose()
    for example_title in article.select(".example > p.title"):
        example_title.name = "h3"
        example_title.strong.unwrap()

    headings = []
    for heading in article.select("h2, h3, h4, h5, h6"):
        # DocBook puts section and example IDs on their enclosing containers.
        owner = heading.find_parent(class_=re.compile(r"^(sect[1-5]|example|tip|note|warning)$"))
        anchor = heading.get("id") or (owner.get("id") if owner else None)
        headings.append({"title": " ".join(heading.get_text().split()), "anchor": anchor})
        if anchor:
            marker = soup.new_tag("a", id=anchor)
            heading.insert_before(marker)

    for link in article.select("a[href]"):
        link["href"] = urljoin(url, link["href"])

    markdown = CorpusConverter(heading_style="ATX", autolinks=False).convert_soup(article).strip() + "\n"
    if not headings or not markdown.strip():
        raise ValueError(f"{url}: empty document or missing headings")
    blocks = [pre_text(tag) for tag in article.find_all("pre")]
    rendered_blocks = [
        "\n".join(line.removeprefix(match["indent"]) for line in match["code"].split("\n"))
        for match in FENCED_BLOCK.finditer(markdown)
    ]
    if rendered_blocks != blocks:
        raise ValueError(f"{url}: preformatted blocks changed during conversion")
    for heading in headings:
        anchor = heading["anchor"]
        if anchor and f'<a id="{anchor}"></a>' not in markdown:
            raise ValueError(f"{url}: missing Markdown anchor {anchor}")

    return markdown, headings, len(blocks)


def build_corpus(existing=None):
    files = {}
    sources = []
    block_count = 0

    for index, (section, slug, name) in enumerate(PAGES):
        url = f"{BASE_URL}{slug}.html"
        html_path = Path("raw_html") / f"{slug}.html"
        group = "indexes" if section.startswith("11.") else "query-plans"
        markdown_path = Path("corpus/docs") / group / f"{name}.md"
        if existing is None:
            html = download(url)
            downloaded_at = datetime.now(ZoneInfo("Europe/Moscow")).date().isoformat()
        else:
            html = (DATA / html_path).read_bytes()
            downloaded_at = existing[index]["download_date"]
            if datetime.strptime(downloaded_at, "%Y-%m-%d").date().isoformat() != downloaded_at:
                raise ValueError(f"{url}: invalid download date")

        markdown, headings, blocks = convert(html, url, section)
        files[html_path] = html
        files[markdown_path] = markdown.encode("utf-8")
        sources.append({
            "document_id": f"postgresql-17-{slug}",
            "title": headings[0]["title"],
            "section": section,
            "source_type": "documentation",
            "url": url,
            "download_date": downloaded_at,
            "html_path": html_path.as_posix(),
            "markdown_path": markdown_path.as_posix(),
            "headings": headings,
        })
        block_count += blocks

    files[Path("sources.json")] = (json.dumps(sources, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    return files, block_count


def verify(files):
    for directory, extension in (("raw_html", "html"), ("corpus", "md")):
        actual = {path.relative_to(DATA) for path in (DATA / directory).rglob(f"*.{extension}") if path.is_file()}
        expected = {path for path in files if path.parts[0] == directory}
        if actual != expected:
            raise ValueError(f"{directory}: missing {sorted(expected - actual)}, extra {sorted(actual - expected)}")
    for path, content in files.items():
        if (DATA / path).read_bytes() != content:
            raise ValueError(f"{path}: file differs from the corpus generated from saved HTML")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify the saved corpus offline")
    args = parser.parse_args()
    try:
        if args.check:
            existing = json.loads((DATA / "sources.json").read_text(encoding="utf-8"))
            if not isinstance(existing, list) or len(existing) != len(PAGES):
                raise ValueError("sources.json: expected metadata for 13 documents")
            files, blocks = build_corpus(existing)
        else:
            # Fetch and convert all pages before updating any local files.
            files, blocks = build_corpus()
            for path, content in files.items():
                target = DATA / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
        verify(files)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError) as error:
        parser.exit(1, f"Corpus error: {error}\n")

    print(f"Verified {len(PAGES)} HTML pages, {len(PAGES)} Markdown documents and {blocks} preformatted blocks.")


if __name__ == "__main__":
    main()
