import pytest
from pathlib import Path

from framework.reporting.report_generator import generate_report

@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):

    outcome = yield
    report = outcome.get_result()

    if not hasattr(item, "report_data"):
        item.report_data = {
            "test_name": item.name,
            "node_id": item.nodeid,
            "phases": {},
        }

    item.report_data["phases"][report.when] = {
        "status": report.outcome,
        "duration": round(report.duration, 3),
        "stdout": report.capstdout,
        "stderr": report.capstderr,
        "logs": report.caplog,
        "error": (
            str(report.longrepr)
            if report.failed
            else None
        ),
    }

    item.report_data["evaluation"] = getattr(
        item,
        "evaluation_data",
        None,
    )

def pytest_sessionfinish(session, exitstatus):

    results = []

    for item in session.items:

        report_data = getattr(
            item,
            "report_data",
            None,
        )

        if report_data is not None:
            results.append(report_data)

    if not results:
        return

    root = Path(__file__).resolve().parents[2]

    output_path = (
        root / "reports" / "ai_evaluation_report.html"
    )

    generate_report(results, output_path)

    print(f"\nAI Evaluation Report: {output_path}")