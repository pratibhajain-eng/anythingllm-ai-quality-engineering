from datetime import datetime
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape


TEMPLATE_DIR = Path(__file__).parent / "templates"


def generate_report(
    results: list[dict],
    output_path: Path,
) -> None:

    environment = Environment(
        loader=FileSystemLoader(TEMPLATE_DIR),
        autoescape=select_autoescape(["html"]),
    )

    template = environment.get_template(
        "evaluation_report.html"
    )

    html = template.render(
        results=results,
        generated_at=datetime.now().strftime(
            "%d %b %Y, %H:%M:%S"
        ),
        total_tests=len(results),
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        html,
        encoding="utf-8",
    )