# Riboflavin coauthor review

[Download the review packet](For_coauthors.zip?raw=true) and extract it before opening the workbook so that its local links work. The packet is for independent author review.

| File | Use |
| --- | --- |
| [Reading copy](Reading_copy.pdf) | Browse the 30-page report with compressed figures. |
| [Full-resolution report](Results.pdf?raw=true) | Inspect the microscopy panels at full resolution. |
| [Workbook](Review.xlsx?raw=true) | Assign reviewers, record questions and inspect the 40 data sheets. |
| [Code checklist](Review_order.md) | Start with the core scripts and follow the sections relevant to each claim. |
| [Source inventory](Source_index.csv) | Locate tables and scripts, check row counts and verify file hashes. |

The reports refer to [study revision 7a48ec1](https://github.com/D3V-D/riboflavin-code/tree/7a48ec16185f8bbcf52db0eb0991e591fba14050). Files marked local in the snapshot are included under [sources](sources/). They consist of two post hoc checks with their outputs and the image selection manifest.

## Full offline archive

From the root of a clean checkout of this branch, run `python coauthor_review/assemble.py` to package the existing full-resolution report, workbook, checklist, index, original report builder and 390 source files into `coauthor_review/Coauthor_review.zip`. This uses the Python standard library and verifies the indexed source hashes. The 12 legacy notebooks are linked only.

[build.py](build.py) is the archived report generator for the original study workspace. Regenerating the reports requires that checkout, its local inputs and the original selected PNGs. The offline archive can be assembled without regenerating any reports. Raw acquisition folders, training weights and generated image directories are excluded.
