# Manuscript and Supporting Information

- [Main manuscript](riboflavin_jcim_manuscript.pdf)
- [Supporting Information](riboflavin_jcim_si.pdf)
- [Editable LaTeX project for Overleaf](riboflavin_jcim_source.zip)
- [Replication data and scripts](https://github.com/D3V-D/riboflavin-code/tree/292e82e4003a11eab8edc0b772c9b264710190b7/eval_results_replication)

For Overleaf, upload the source ZIP and set the main document to riboflavin_jcim_manuscript.tex or riboflavin_jcim_si.tex. Use pdfLaTeX. Each document compiles separately. All table fragments and figures are included. The project has no runtime dependency on the microscopy workspace.

For local builds from this folder, run each command twice to resolve references.

```
pdflatex -halt-on-error riboflavin_jcim_manuscript.tex
pdflatex -halt-on-error riboflavin_jcim_si.tex
```

The full analysis archive and regeneration commands are described in [README.md](README.md). The primary comparison uses 108 cohort-specific adapters across 18 cohorts, two objectives and three training seeds. Exploratory offset, shared-model and cosine experiments are labeled separately.

The adapted external fields in Figure 5 derive from OpenCrystalData [agrochemical](https://www.kaggle.com/datasets/opencrystaldata/agcrystal-images) and [cephalexin](https://www.kaggle.com/datasets/opencrystaldata/cephalexin-reactive-crystallization) collections under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). They were converted to grayscale and resized. Further details are in SI Section S6.
