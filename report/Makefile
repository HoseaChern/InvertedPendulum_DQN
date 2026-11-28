.PHONY: shots pdf clean

shots:
	cd .. && uv run python report/make_code_shots.py

pdf: shots
	latexmk -xelatex -interaction=nonstopmode main.tex

clean:
	latexmk -C main.tex
