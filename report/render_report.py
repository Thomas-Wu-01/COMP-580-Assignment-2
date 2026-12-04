"""Render REPORT_DRAFT.md to a submission PDF using an installed Chromium browser.

This intentionally uses only the Python standard library.  It supports the
Markdown constructs used by the report and creates an intermediate HTML file
in a temporary directory, so no temporary artifact enters the repository.
"""

from __future__ import annotations

import argparse
import html
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]


def inline(text: str) -> str:
    escaped = html.escape(text)
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"\[([^]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', escaped)
    return escaped


def markdown_to_html(markdown: str) -> str:
    lines = markdown.splitlines()
    output: list[str] = []
    paragraph: list[str] = []
    in_code = False
    code_lines: list[str] = []
    index = 0

    def flush_paragraph() -> None:
        if paragraph:
            output.append("<p>" + inline(" ".join(item.strip() for item in paragraph)) + "</p>")
            paragraph.clear()

    while index < len(lines):
        line = lines[index]
        if line.startswith("```"):
            flush_paragraph()
            if in_code:
                output.append("<pre><code>" + html.escape("\n".join(code_lines)) + "</code></pre>")
                code_lines.clear()
                in_code = False
            else:
                in_code = True
            index += 1
            continue
        if in_code:
            code_lines.append(line)
            index += 1
            continue
        image_match = re.fullmatch(r"!\[([^]]*)\]\(([^)]+)\)", line.strip())
        if image_match:
            flush_paragraph()
            source = (ROOT / image_match.group(2)).resolve().as_uri()
            output.append(
                f'<figure><img src="{html.escape(source)}" alt="{html.escape(image_match.group(1))}">'
                f'<figcaption>{html.escape(image_match.group(1))}</figcaption></figure>'
            )
            index += 1
            continue
        heading = re.match(r"^(#{1,3})\s+(.+)$", line)
        if heading:
            flush_paragraph()
            level = len(heading.group(1))
            output.append(f"<h{level}>{inline(heading.group(2))}</h{level}>")
            index += 1
            continue
        if line.strip().startswith("|"):
            flush_paragraph()
            table_lines = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                table_lines.append(lines[index].strip())
                index += 1
            rows = [[cell.strip() for cell in row.strip("|").split("|")] for row in table_lines]
            if len(rows) >= 2 and all(re.fullmatch(r":?-{3,}:?", cell) for cell in rows[1]):
                header, body = rows[0], rows[2:]
            else:
                header, body = rows[0], rows[1:]
            output.append("<table><thead><tr>" + "".join(f"<th>{inline(cell)}</th>" for cell in header) + "</tr></thead><tbody>")
            for row in body:
                output.append("<tr>" + "".join(f"<td>{inline(cell)}</td>" for cell in row) + "</tr>")
            output.append("</tbody></table>")
            continue
        if re.match(r"^[-*]\s+", line):
            flush_paragraph()
            items = []
            while index < len(lines) and re.match(r"^[-*]\s+", lines[index]):
                items.append(re.sub(r"^[-*]\s+", "", lines[index]))
                index += 1
            output.append("<ul>" + "".join(f"<li>{inline(item)}</li>" for item in items) + "</ul>")
            continue
        if not line.strip():
            flush_paragraph()
        else:
            paragraph.append(line)
        index += 1
    flush_paragraph()
    return "\n".join(output)


def browser_paths() -> list[Path]:
    candidates = (
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    )
    found = [candidate for candidate in candidates if candidate.exists()]
    for name in ("google-chrome", "chromium", "chromium-browser", "microsoft-edge"):
        located = shutil.which(name)
        if located:
            found.append(Path(located))
    if not found:
        raise SystemExit("No supported Chromium browser found; print the generated Markdown to PDF manually.")
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "REPORT_DRAFT.md")
    parser.add_argument("--output", type=Path, default=ROOT / "REPORT_FINAL.pdf")
    args = parser.parse_args()
    body = markdown_to_html(args.input.read_text(encoding="utf-8"))
    document = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>MinHash for Efficient Agent Trajectories</title>
<style>
@page {{ size: A4; margin: 14mm 14mm 15mm; }}
* {{ box-sizing: border-box; }}
body {{ color: #172033; font: 9.5pt/1.38 "Segoe UI", Arial, sans-serif; margin: 0; }}
h1 {{ color: #102a43; font-size: 23pt; margin: 0 0 14pt; border-bottom: 2px solid #2f6f9f; padding-bottom: 7pt; }}
h2 {{ color: #174c73; font-size: 15pt; margin: 18pt 0 7pt; break-after: avoid-page; }}
h3 {{ color: #245c7f; font-size: 11.5pt; margin: 13pt 0 5pt; break-after: avoid-page; }}
p {{ margin: 0 0 6pt; orphans: 3; widows: 3; }}
code {{ font-family: Consolas, "Courier New", monospace; font-size: 0.88em; background: #eef3f7; padding: 0.06em 0.2em; }}
pre {{ background: #f4f7fa; border: 1px solid #cbd5df; border-radius: 4px; padding: 6pt; font-size: 6.2pt; line-height: 1.28; white-space: pre-wrap; overflow-wrap: anywhere; break-inside: avoid; }}
pre code {{ background: transparent; padding: 0; }}
table {{ width: 100%; border-collapse: collapse; margin: 6pt 0 10pt; font-size: 7.6pt; break-inside: avoid; }}
th {{ background: #dcebf5; color: #102a43; font-weight: 600; }}
th, td {{ border: 0.6pt solid #9fb3c3; padding: 3.2pt; vertical-align: top; }}
tr:nth-child(even) td {{ background: #f7fafc; }}
figure {{ margin: 9pt auto 13pt; text-align: center; break-inside: avoid; }}
figure img {{ max-width: 94%; max-height: 160mm; }}
figcaption {{ color: #526777; font-size: 8pt; margin-top: 3pt; }}
ul {{ margin: 3pt 0 8pt 18pt; padding: 0; }}
a {{ color: #1d5f8a; text-decoration: none; }}
</style></head><body>{body}</body></html>"""
    args.output = args.output.resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="assignment2-report-") as temporary:
        temp = Path(temporary)
        html_path = temp / "report.html"
        html_path.write_text(document, encoding="utf-8")
        # Render into the temporary directory first: some browsers exit 0
        # without writing, and an existing output must never pass as fresh.
        rendered = temp / "report.pdf"
        for number, browser in enumerate(browser_paths()):
            subprocess.run([
                str(browser), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                f"--user-data-dir={temp / ('browser-profile-%d' % number)}",
                f"--print-to-pdf={rendered}", html_path.as_uri(),
            ], check=False, timeout=120, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if rendered.exists() and rendered.stat().st_size >= 10_000:
                break
        else:
            raise SystemExit("PDF rendering did not produce a plausible output file")
        shutil.copyfile(rendered, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
