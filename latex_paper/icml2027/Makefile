.PHONY: all venue arxiv clean

all: venue arxiv

venue:
	pdflatex -interaction=nonstopmode main.tex
	bibtex main
	pdflatex -interaction=nonstopmode main.tex
	pdflatex -interaction=nonstopmode main.tex

arxiv:
	pdflatex -interaction=nonstopmode main_arxiv.tex
	bibtex main_arxiv
	pdflatex -interaction=nonstopmode main_arxiv.tex
	pdflatex -interaction=nonstopmode main_arxiv.tex

clean:
	rm -f *.aux *.log *.bbl *.blg *.out *.toc *.fls *.fdb_latexmk *.synctex.gz
