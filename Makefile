PY ?= python3

.PHONY: all quick test experiments figures numbers verify paper clean

all:            ## tests + experiments + figures + numbers (about three minutes with numba)
	$(PY) run_all.py

quick:          ## smoke test with ten times fewer repetitions (writes to results_quick/)
	$(PY) run_all.py --quick

test:           ## machine checks of the mathematical claims
	$(PY) tests/test_claims.py

experiments:    ## run the four experiments, write results/*.json
	$(PY) run_all.py --only exp1,exp2,exp3,exp4

figures:        ## results/*.json -> figures/*.pdf
	$(PY) make_figures.py

numbers:        ## results/*.json -> results/numbers.tex, results/table_exp3.tex
	$(PY) make_numbers.py

verify:         ## re-run everything into results_verify/ and compare with results/
	$(PY) verify_reproduction.py

paper:          ## compile ../main_revised.tex (needs the figures and numbers above)
	cd .. && pdflatex main_revised && bibtex main_revised && pdflatex main_revised && pdflatex main_revised

clean:
	rm -rf __pycache__ tests/__pycache__ results_quick figures_quick results_verify
