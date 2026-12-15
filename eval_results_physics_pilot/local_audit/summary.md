# Local morphology audit

The strongest result is suppression of rare geometry at DS1 12.5 T0. The physics models move farther below the real reference. No consistent evidence of fewer physically impossible structures emerged.

Open gallery.html locally alongside maps/ and data.js. Choose cohort and seed, then click an orange circle to inspect clean crops across arms. Real captures are ordered from highest to lowest score, initially near median. Their coordinates are independent. The browser displays a center crop, while measurements use the bicubic preprocessing in features.prepare. Do not move the folder independently of the workspace.

## Protocol

Run extract_local.py, score.py, maps.py in order with repository root as current directory and on PYTHONPATH. Cache files depend on index order. Use a fresh folder if changing inputs. All images are 512 square after preprocessing. Capture numbers occupy the seed column for real images.

Within each cohort real fields are sorted by capture number into five contiguous folds. Each real field is assessed against four other folds. Generated seeds cycle over those same five reference sets, identical across arms. The models saw the original real training data. Blocking here calibrates the measurement thresholds only. No crystal IDs are available.

The default mask is grayscale below 100. Sensitivity checks use 90 and 110. Each descriptor uses a strict upper exceedance of its pooled training 99th percentile, also tested at the 95th. Discrete ties can give zero exceedances. Each image averages its available descriptor rates equally, scaled by 1000, then images have equal weight. These are overlapping opportunities, never counts of distinct defects. High images exceed the 95th percentile of training image scores. Severity is mean standardized positive excess conditional on flagging, weighted by within-image flag rates.

Boundary samples are spaced five contour indices apart on contours of at least 40 points. Scores are absolute signed turn magnitude over five steps divided by five, absolute signed turn difference over five steps divided by five, and absolute turn over ten steps in radians. These are pixel geometry proxies. DS2 uses only these three. DS1 also uses the following.

- Junctions are centroids snapped to skeleton candidates with at least three neighbors. Count foreground arcs on a radius-seven ring with 48 samples. At least three arcs are required. Use arc count, widest to narrowest arc width ratio, and 180 degrees minus minimum angular gap. Adjacent structures can intersect the ring. Acute angle scores saturated at the primary threshold.
- Trace five skeleton edges each way from subsampled degree-two pixels. Use path length divided by chord and absolute radius change divided by path length. No growth direction is inferred.
- Component count for interior components of 5 to 40 pixels per 1000 foreground pixels is one image-level observation. A fragment flag marks a candidate location for review. Border exclusions and eligibility are in extract_local.py.

Paired.csv reports model minus control using 3000 paired image-seed bootstrap samples, percentile intervals and centered two-sided bootstrap tests. BH correction is separate for the 18 primary and 126 secondary comparisons. Uncertainty is conditional on one training seed, the chosen cohorts and real references. No independent blinded expert labels were available. An outlier may be genuine, a projection effect, or a segmentation artifact. Reduced outlier frequency can reflect reduced diversity.
