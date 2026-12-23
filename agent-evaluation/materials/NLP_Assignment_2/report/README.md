# Assignment 2 LaTeX report

## Files

- `main.tex` — complete self-contained LaTeX source.
- `figures/accuracy_comparison.png` — accuracy on the 95-question and 92-valid-question benchmarks.
- `figures/response_time_valid92.png` — mean response time on the 92 valid questions.
- `figures/agent_component_outcomes.png` — Agent initial-vs-final accuracy and decision outcomes.

`references.bib` is not required because references are embedded in `main.tex` with a `thebibliography` block.

## Copy into Overleaf

1. Create a new Overleaf project and upload:
   - `main.tex`
   - the entire `figures/` directory
2. Set the compiler to **pdfLaTeX**.
3. Replace the author placeholder `[Your Name]` and `[Student ID]` at the top of `main.tex`.
4. Compile. No BibTeX run is needed because the bibliography is embedded.

## Local compilation

From this directory:

```powershell
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

## Notes

- All numerical results in the report come from the saved experiment CSVs,
  metadata, and audit reports in `../results/`.
- The report uses pdfLaTeX and contains no Chinese characters. If you add Chinese
  text, switch to XeLaTeX or LuaLaTeX and add a CJK package such as `xeCJK`.
- The original Overleaf template, `report_outline.md`, `report_evidence_table.md`,
  and `report_asset_checklist.md` were not present in the workspace, so this
  report uses a clean, standard article layout rather than a specific course
  template.

