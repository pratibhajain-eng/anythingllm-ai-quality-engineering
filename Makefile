.PHONY: unit evaluation api

unit:
	python -m pytest tests/unit/ --html=reports/unit_test_report.html

evaluation:
	python -m pytest tests/evaluation/
api:
	python -m pytest tests/api/