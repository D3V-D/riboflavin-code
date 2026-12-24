# Riboflavin descriptor validation and replication

Start with the [final measurement definitions and reproducibility guide](standard_methods/FINAL_METHODS.md).
The [cohort validation table](eval_results_replication_F/analysis/feature_validation.csv) records each target, its source column, valid sample count and agreement with the image measurement.
The [paired results](eval_results_replication_F/analysis/effects.csv) compare Model F and the unconstrained control.

Run `python standard_methods/replicate_f/audit_tables.py` with NumPy and pandas to check the tables without a GPU, images or weights.

## Original container commands
'''docker run --gpus all -it --rm -v "${PWD}:/workspace" -p 8888:8888 --shm-size=16g --name ribo_training nvcr.io/nvidia/pytorch:26.04-py3'''

then
''jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root''


## JCIM pipeline

The working directory in the GPU container is /workspace. The commands below
assume the container above is running. Its writable layer is temporary with
--rm. Reinstall dependencies after recreating it. Set SD15_BASE inside Docker
to override the local /root/sd15 snapshot or the default Hugging Face
stable-diffusion-v1-5/stable-diffusion-v1-5 repository.

```powershell
docker exec ribo_training pip install diffusers==0.43.0 transformers==5.27.1 peft==0.22.0 accelerate==1.16.0 bitsandbytes==0.51.0 datasets==5.2.0 scikit-image==0.26.0 scikit-learn==1.10.0 opencv-python-headless==5.1.0.95
.\.conda\python.exe features.py
.\.conda\python.exe run_ml_benchmarks.py
# Use the frozen calibration and cohort files from this branch.
docker exec -e OMP_NUM_THREADS=2 ribo_training python check_pipeline.py
docker exec -e OMP_NUM_THREADS=4 ribo_training python run_all_24_loras.py --smoke
```

The CPU extraction and benchmark environment used NumPy 2.4.3, pandas 3.0.2,
SciPy 1.17.1, scikit-learn 1.8.0, OpenCV 4.13.0, scikit-image 0.26.0,
Pillow and tqdm. Both CSVs contain 71 descriptors and three metadata fields.
The prepare function crops the center square before bicubic resizing.
The grayscale descriptor pipeline uses luminance. Structural targets and
decoded VAE images both use channel means.

Each split removes training rows outside six training standard deviations in
any descriptor. The scaler fits retained rows only. RF uses 300 trees for
each task, linear uses logistic regression and Ridge, and HGB uses histogram
gradient boosting. Summary SD uses the five fold scores with ddof=1.
Blocking divides the sorted captures within each label into five consecutive
parts. The same part number is tested across all six concentrations.

Calibration selects the better silhouette of k=2 and k=3 on standardized
DS1 descriptors within each concentration, retaining splits above 0.22.
The manifests bind every image to its profile. DS2 uses concentration alone.
The loss omits cohort terms with SD below 1e-5 because the seven erosion steps
can saturate max_thickness. The smoke log records the pre-clipping gradient
norm, weighted structural loss, cumulative seconds and CUDA allocator peaks
in bytes. Smoke weights are isolated under jcim_models/smoke.

### Complementary descriptors and CPU analyses

[Benchmark, ablation and top-15 permutation tables](results_71.md)

Clustering stays pinned to ORIGINAL_61. The 10 additions enter evaluation
only. The regression checks use reference_sha256.json with data hashes from d41dd0c and updated v2 trainer and loss hashes to verify
the original CSV fields, trainer, loss, manifests and calibration files.
Run the checks against the committed artifacts before any recalibration.

Shape summaries use eight-connected dark regions (gray below 100). A region
can represent a projected aggregate. Singleton axes can yield ratios below 1
because the denominator is floored at one pixel. Lacunarity averages mass
variation over nonoverlapping boxes of width 8, 16 and 32. Coherence uses
3x3 Sobel derivatives with Gaussian smoothing of the tensor entries at
sigma 1.5 px. The FFT ratio uses squared log(1 + magnitude) outside radius
128 px divided by the total squared log magnitude. CIELAB b* uses float RGB.
Check focus and illumination as possible confounders of Laplacian variance
and b* before attributing predictive performance to crystal morphology.

The blocked ablation compares morphology (15), texture and intensity (50),
spatial/fractal (3), frequency (2), color (1), original 61, new 10 and all 71.
Each group fits its own training-only filter and scaler on identical splits.
Permutation importance uses the full RF on held-out blocked folds. Positive
scores measure Macro-F1 decrease (fraction) or MAE increase after shuffling.
Ten permutations per feature use seed 42 and matched index permutations.
Means and sample SD are across five fold averages. Correlated descriptors can
share predictive information and dilute individual rankings.

### Full training and subsequent evaluation

Launch only after reviewing the smoke results. The runner holds a process
lock, starts each model from the base weights, and refuses existing full-run
directories. The eight square symmetries are enumerated in memory.

```powershell
docker exec -e OMP_NUM_THREADS=4 ribo_training python run_all_24_loras.py
```

After all adapters are available, run the following command. Add --audit-only
to reuse saved images. Showcase pairs put the unconstrained image on the left.

```powershell
docker exec -e OMP_NUM_THREADS=4 ribo_training python evaluate_synthetic.py
```

The primary seeds are 42 through 141 in each cohort. The safety checker stays
active. Flagged images receive two retries at seed offsets 100 and 200. The
generation log records each attempt. Exhausted slots are omitted, and the
audit reads only accepted slots from that log. Showcase pairs require matched
actual seeds. Report counts and exclusion rates by cohort before interpreting
results. The feature_set_summary.csv file reports MAZ and RMSZ within each
cohort for 16 conventional counterparts of the loss terms, the 10 held-out
complementary descriptors and all 71 descriptors. The conventional and soft
implementations of the 16 measurements differ. BH correction is applied
separately within each cohort and test family across descriptors with valid
p-values. MAZ and RMSZ summarize cohort mean differences divided by real
sample SD, excluding zero-SD descriptors. The paired augmentation experiment
uses the same 10% or 20% subset of each training fold in both arms.

**Interpretation limit.** All 24 generators use full cohorts. The augmentation
test holds out real images from the RF, but those images were available to
the generators. Treat this as exploratory. An independent augmentation claim
requires an external test set or generators and calibration fit exclusively
on each permitted training subset. Only DS2 has an unconstrained comparator.

### Balanced v2 run

Run run_and_eval_v2.py from /workspace in the prepared container. The
--check-only option validates the inputs without training or generating.
The runner reads the original lock, preserves the original weights and CSVs,
copies the verified 6.25 retest adapter and trains five water and twelve NaOH
adapters sequentially. Each job logs to jcim_models_v2/<group>/<key>.partial/train.log
until completion, then the directory loses its .partial suffix. Rerunning
skips completed adapters and completed generation cohorts. Failed training
jobs restart from the base model.

The --balanced_v2 option sets a one-SD dead zone before the existing tail
softening. For t below 200 the detached multiplier is the smaller of 0.01
and 0.05 times pixel loss divided by (raw penalty + 1e-5). Legacy commands
keep their fixed multiplier and zero-width dead zone.

The original 600 unconstrained and 1,800 fixed-weight feature rows are
reused from eval_results, along with the 100 original retest images.
The other 1,700 slots use generated_images_v2. Accepted retries retain
their actual seeds. The v2 generation log covers the 18 dynamic cohorts.
The audit writes eval_results_v2, including matched-seed sensitivity tables,
and compares real-only augmentation with each available method separately.
DS1 has no unconstrained arm. Augmentation remains exploratory because the
generators saw the downstream holdout images.
