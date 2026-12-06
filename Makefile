PY ?= python3

.PHONY: all quick test experiments figures numbers verify paper clean

all:            ## tests + experiments + figures + numbers (about three minutes with numba)
	$(PY) -m reward_id

quick:          ## smoke test with ten times fewer repetitions (writes to results_quick/)
	$(PY) -m reward_id --quick

test:           ## machine checks of the mathematical claims
	$(PY) -m reward_id --only tests

experiments:    ## run the four experiments, write results/*.json
	$(PY) -m reward_id --only exp1,exp2,exp3,exp4

figures:        ## results/*.json -> figures/*.pdf
	$(PY) -m reward_id.figures

numbers:        ## results/*.json -> results/numbers.tex, results/table_exp3.tex
	$(PY) -m reward_id.numbers

verify:         ## re-run everything into results_verify/ and compare with results/
	$(PY) -m reward_id.verify

paper:          ## compile the paper, which lives outside this tree (../main_revised.tex)
	cd .. && pdflatex main_revised && bibtex main_revised && pdflatex main_revised && pdflatex main_revised


pip-sync:
	uv sync --default-index https://pypi.org/simple

clean:
	rm -rf results_quick figures_quick results_verify
	find . -name __pycache__ -prune -exec rm -rf {} +
