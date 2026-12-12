# commands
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
docker exec -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 ribo_training python calibrate.py
docker exec -e OMP_NUM_THREADS=2 ribo_training python check_pipeline.py
docker exec -e OMP_NUM_THREADS=4 ribo_training python run_all_24_loras.py --smoke
```

The CPU extraction and benchmark environment used NumPy 2.4.3, pandas 3.0.2,
SciPy 1.17.1, scikit-learn 1.8.0, OpenCV 4.13.0, scikit-image 0.26.0,
Pillow and tqdm. Both CSVs contain 61 descriptors and three metadata fields.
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

Seeds 42 through 141 are shared across cohorts. BH correction is applied
separately within each cohort and test family across descriptors with valid
p-values. MAZ and RMSZ summarize cohort mean differences divided by real
sample SD, excluding zero-SD descriptors. The paired augmentation experiment
uses the same 10% or 20% subset of each training fold in both arms.

**Interpretation limit.** All 24 generators use full cohorts. The augmentation
test holds out real images from the RF, but those images were available to
the generators. Treat this as exploratory. An independent augmentation claim
requires an external test set or generators and calibration fit exclusively
on each permitted training subset. Only DS2 has an unconstrained comparator.
