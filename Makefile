PYTHON ?= python

.PHONY: install lint test run report eval-sentiment all clean

install:
	$(PYTHON) -m pip install -r requirements-dev.txt
	$(PYTHON) -m pip install -e . --no-deps

lint:
	ruff check .
	ruff format --check src tests scripts

test:
	pytest

run:  ## offline run on the committed sample, outputs/ is git-ignored
	$(PYTHON) -m x_trend_analyst run --out outputs

report:  ## regenerate the committed results in reports/
	$(PYTHON) -m x_trend_analyst run --out reports
	$(PYTHON) -m x_trend_analyst eval-sentiment --out reports/sentiment_validation.json

eval-sentiment:
	$(PYTHON) -m x_trend_analyst eval-sentiment

all: lint test run

clean:
	rm -rf outputs .pytest_cache .ruff_cache build *.egg-info src/*.egg-info
