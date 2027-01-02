# Model F coauthor review

Start with the [33-page reading copy](Reading_copy.pdf). For a closer look at the microscopy plates, use [Results.pdf](Results.pdf). The two PDFs contain the same measurements. The [compact packet](For_coauthors.zip) includes the reading copy, workbook, checklist and supporting tables.

## How to review

1. Read pages 2–6 before comparing outcomes. Check the definitions of the 71 evaluation descriptors, the 16 quantities used for training and the 288 cohort-level calibration checks. The [method record](https://github.com/D3V-D/riboflavin-code/blob/def061858610f778ee8fa96ffcd42ffeaac7dd22/standard_methods/FINAL_METHODS.md) documents the implementation.
2. Follow [Review_order.md](Review_order.md). Use the Code review sheet in [Review.xlsx](Review.xlsx) to assign reviewers, record evidence and track unresolved questions. Keep a separate copy of the completed workbook before rebuilding.
3. Compare the unconstrained control and F within dataset, cohort and training seed. The primary comparison uses 5,398 matched images per arm. Separate the six cohorts used during selection from the other twelve. Training seeds measure run variability. Multiple captures may come from the same crystal.
4. Check the example selection records against the plates on pages 14–20. Use pages 21–22 for decisions on interpretation, limitations and provenance.

5. Review pages 23–26 for paired RF changes, baseline performance, feature subsets and permutation importance. Extract the entire packet so relative links work. Fold IDs in the benchmark files run from 0 to 4. The paired comparison and reference use 1 to 5.

6. Review pages 27–28 for buffered RF-63, real split references, Model F nearest neighbors and frozen VAE reconstruction. The [control methods](../standard_methods/controls/README.md) describe the reference populations and reproducibility checks.

7. Review pages 29?33 for the corrected OpenCrystalData controls, model comparisons and grayscale examples. The [interactive comparison](../external_phase2/corrected_schema/comparison.html) includes 138 rows for individual cohorts and summaries. The external model labels describe the original training objectives. Only their evaluation was updated.

## Verify the numbers

The analysis snapshot is [b6dd3ab](https://github.com/D3V-D/riboflavin-code/tree/b6dd3abcc60e2af172ccb241b63d013243e19a04). The corrected real-image benchmark and paired comparison supplement this snapshot. The historical root CSVs remain unchanged. Use standard_methods/benchmarks for corrected baselines. The two reference splits use the same corrected measurement definitions as the transfer analysis. The [earlier packet](https://github.com/D3V-D/riboflavin-code/tree/def061858610f778ee8fa96ffcd42ffeaac7dd22/coauthor_review) preserves the historical controls and external experiments separately. Check their measurement definitions before citing them.

From the analysis checkout or the extracted full archive's sources directory, run the following with Python, NumPy and pandas.

~~~sh
python standard_methods/replicate_f/audit_tables.py
~~~

[Source_index.csv](Source_index.csv) lists the files included in the offline source archive with SHA-256 hashes. The compact packet links to the analysis snapshot. Raw microscopy, generated collections and trained weights are excluded from both archives. Table verification cannot establish sample independence or reproduce training.

## Rebuild from the repository root

- Run `python -m coauthor_review.real_reference` to recompute the CPU reference using the project environment.
- Run `python -m coauthor_review.build_final` with the original and generated images and the frozen external VAE array available. Set `VAE_CACHE` if the verified array is outside `/tmp/ocd_vae_f_verified.npy`. The [external methods](../external_phase2/corrected_schema/README.md) describe how to check those tables independently. This requires the analysis environment plus ReportLab, PyMuPDF and XlsxWriter. It replaces the PDFs, workbook, guide, index, derived tables and compact packet. The older build.py produces the historical review only.
- Run `python coauthor_review/assemble.py` to create Coauthor_review_external.zip with the indexed sources and both PDFs. It checks source hashes and refuses to overwrite an existing archive.
