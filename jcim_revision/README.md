# Morphological Fidelity and Domain Dependence of Diffusion-Generated Crystal Micrographs

[Manuscript PDF](riboflavin_jcim_manuscript.pdf) ? [Supporting Information PDF](riboflavin_jcim_si.pdf) ? [Overleaf source ZIP](riboflavin_jcim_source.zip) ? [Build instructions](BUILD.md)

# Reproducing the paper analyses

Use the project root as the working directory. The [replication notes](../eval_results_replication/README.md) identify the numerical inputs and software versions. The scripts below do not start diffusion training.

1. `python jcim_revision/check_results.py` recomputes the primary Wasserstein scores from the published real and synthetic tables. It also checks the seed substitution and reports leave-one-dilution-out differences. This needs NumPy, pandas and SciPy.
2. `python jcim_revision/tables.py` writes four LaTeX fragments for the validation, seed, cohort and weighting tables. Run after the distance checks.
3. `python jcim_revision/predict.py` refits the random forests for the synthetic regression plots and confusion matrices. It requires the project root on PYTHONPATH and the dependencies of features.py. It checks predictions against the archived accuracy and regression scores. Its output is already included in the replication directory.
4. `python jcim_revision/figures.py` builds the publication panels. This last step needs the selected [sample gallery](https://github.com/D3V-D/riboflavin-code/tree/pi-figures/sample_images) and the original local external images listed in controls/grid_sources.json. The gallery uses the four-arm matched-seed rule in sample_images/select_samples.py.

The supplementary pilot tables are from separate single-seed, checkpoint, or cosine-schedule studies. For the 1,500-step replicated comparison, use eval_results_replication/three_seed only. Full training logs, model weights, raw microscopy fields and image archives are excluded.
