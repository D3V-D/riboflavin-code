from spatial import *
def main():
    e=read(P/'errors.csv')
    z=e.groupby(['ds','family','condition']).error.mean().unstack()
    z['median_R2_from71']=read(P/'redundancy.csv').groupby(['ds','family']).r2.median()
    z['accuracy_pct']=read(P/'cv.csv').groupby(['ds','family']).accuracy.mean()
    z['residual_W']=read(P/'residuals.csv').groupby(['ds','family']).residual_w.mean()
    z.to_csv(P/'summary.csv')
    g=read(P/'controls.csv')
    trial=g[g.family.isin(['direction','curvature','spectrum'])].groupby(['ds','key','control']).loss.mean().unstack()
    print('combined controls',trial.lt(trial.real,axis=0).sum())
    print(e[e.condition=='dynamic_005'].query("family=='curvature'").nlargest(5,'error').to_string())
    print(e.groupby(['ds','condition']).error.mean().unstack().to_string())
    for f in P.glob('*.csv'):
        a=read(f)
        assert not a.isna().any().any() and np.isfinite(a.select_dtypes('number')).all().all(),f
    lines=['''# Static spatial feasibility study

The evidence supports a small physics-inspired morphology pilot. It does not identify a crystal growth equation. Images represent different locations at similar times, and adjacent views may be from a common crystal. All measurements are unitless or in pixels. The soft intensity mask is an image proxy, not a calibrated phase field.

## Design

The study used all 8,262 real views and 9,000 synthetic images in five per-cohort arms, with the existing 512 px preprocessing. Use sigmoid((100 - grayscale)/4) as the soft mask. The 35 outputs include normalized centered two-point covariance (columns s2, not raw joint probabilities), angular SD over 32 rounded lattice directions at seven lags, eight fractions of non-DC power, positive integrated normalized covariance through 128 px, gradient and double-well proxies, four interface-weighted curvature summaries, second and fourth angular moments of normals and four multiscale interface densities. The energy proxies are not in joules. The autocorrelation uses zero padding and valid overlap. Angular sampling on a square grid can bias short lags. The radial and spectral views overlap mathematically.

Each W value is a mean of one-dimensional Wasserstein distances scaled by real within-cohort sample SD, then averaged equally across descriptors in a family and cohorts in a dataset. The capture reference compares the earliest and latest disjoint sets of up to 100 views in each cohort. It is sensitive to spatial drift and acquisition order. Illumination entries are paired absolute changes in SD units averaged over both signs of a global multiplicative shift and 20 real images per cohort. They are not Wasserstein distances.

## Results
''','|Dataset|Family|Real blocked W|Control .05 W|Dynamic .05 W|5% shift|Median R2 from 71|RF accuracy %|','|---|---|---:|---:|---:|---:|---:|---:|']
    for (ds,f),r in z.iterrows():
        lines.append(f'|{ds}|{f}|{r.blocked:.3f}|{r.unconstrained_005:.3f}|{r.dynamic_005:.3f}|{r.shift5:.3f}|{r.median_R2_from71:.3f}|{r.accuracy_pct:.2f}|')
    lines.append('''
## Interpretation and limits

A 150-tree RF without filtering compared the same five concentration-stratified capture-order blocks. The 71 to 106 descriptor change was 92.25 to 92.73 percent for DS1 and 94.84 to 95.09 for DS2. These are exploratory view-level results, not crystal-independent estimates. A 120-tree multioutput ExtraTrees regressor predicted standardized spatial targets from the 71 original descriptors with out-of-fold predictions. Lower R2 is a signal of possible additional information or noise. Residual W compares out-of-fold real residuals to synthetic residuals averaged over five models, scaled by real residual SD. Small residual SD and extrapolation can inflate this diagnostic.

A local image-gradient check used a smooth robust penalty sqrt(1+z^2)-1 per descriptor, averaged by family. A normalized step of 0.05 in full-image grayscale L2 reduced all 288 losses (two offset 0.05 images per cohort across eight families). These are image gradients only. Flat images at gray 0, 100 and 255 gave finite zero gradients for the sum of measurements. One real image per cohort was compared to 90-degree rotation, flat gray 220 and 9x9 mean blur. The largest rotation change was below 0.00002 real SD. Length alone rewarded blur in 11 of 18 cases. Energy and interface density each rewarded blank images in two cases.

Prioritize directional correlation, with curvature or spectrum as a complementary constraint. Validate the choice against smoothing, mask threshold, flat images and independent crystals before training. Avoid adding all measurements to the primary evaluation or using them both to select and independently validate a generator. Test distribution matching rather than penalizing every individual deviation from a cohort mean.

## Reproduction

From the repository root with PYTHONPATH set to the root and CUDA_VISIBLE_DEVICES=-1, run spatial.py, check_light.py, evaluate.py, gradient.py, controls.py, then report.py from this directory in that order. All inputs must be present locally.
''')
    (P/'summary.md').write_text('\n'.join(lines))
if __name__=='__main__':main()
