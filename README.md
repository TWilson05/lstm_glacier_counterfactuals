# Can glacier runoff signals be recovered from streamflow? A counterfactual evaluation of deep hydrological models

Official code repository and computational pipeline for:
> **Can glacier runoff signals be recovered from streamflow? A counterfactual evaluation of deep hydrological models**  
> Tyler Wilson and Valentina Radić 
> *Department of Earth, Ocean and Atmospheric Sciences, University of British Columbia*  
> (Submitted 2026)  
> **Correspondence:** Tyler Wilson (twilson@eoas.ubc.ca)

## Citation

**APA:**
> Wilson, T. (2026). LSTM Glacier Counterfactuals Code (Version v1.1.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24988374

**BibTeX**
```bibtex
@misc{wilson_lstm_counterfactual_2026_zenodo,
  author = {Wilson, Tyler},
  title = {LSTM Glacier Counterfactuals Code},
  month = dec,
  year = 2026,
  copyright = {Creative Commons Attribution 4.0 International},
  howpublished = {Zenodo},
  doi = {https://doi.org/10.5281/zenodo.24988374}
  }
```

---

## Overview

This repository implements a regional deep-learning framework to investigate whether glacier contributions to streamflow can be inferred directly from hydrological observations without explicit glacier physics or mass-balance training data.

Using a regional Long Short-Term Memory (LSTM) network trained across 269 catchments in western Canada (1980–2022), we perform a **counterfactual experiment**:
1. **Factual Simulation ($Q_f$):** Streamflow predicted using observed meteorological forcing and actual catchment attributes (including fractional glacier cover $g$).
2. **Counterfactual Simulation ($Q_{cf}$):** Streamflow predicted after setting fractional glacier cover to zero ($g = 0$) while holding all meteorological forcings and other topographic attributes identical.
3. **Inferred Glacier Runoff ($Q_g$):** $Q_g = Q_f - Q_{cf}$, representing the glacier-driven streamflow component learned by the model.

The code in this repository can reproduce all figures and findings in the study. All data used is publicly available. Setup instructions are given below.

---

## Local Setup & Preprocessing
Before training on the cluster, it is recommended that the data be downloaded and preprocessed locally. To avoid conflicts with other projects, you should do this within an isolated Python virtual environment.

*Note: If downloading from Zenodo, data are provided and you can skip right to the postprocessing step.*

1. **Create and Activate a Virtual Environment:**
   Ensure you have Python 3.10+ installed. Open your terminal in the project root and run:

   *For Windows (Command Prompt / PowerShell):*
   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   ```
   *(Note: If PowerShell returns an "UnauthorizedAccess" or "running scripts is disabled" error, run `Set-ExecutionPolicy RemoteSigned -Scope CurrentUser` as an administrator or for your current user, then try activating again).*

   *For macOS/Linux*
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
2. **Install Dependencies:**
   With the environment active (you should see `(.venv)` in your terminal prompt), install the training requirements and the local package:

   ```bash
   pip install -r preprocessing_requirements.txt
   pip install -e .
   ```

3. **Run Preprocessing:**
   Launch Jupyter Notebook from your active environment:
   ```bash
   jupyter notebook
   ```
   Open and run `notebooks/01_data_preprocessing.ipynb` in full.
   * Note: This notebook downloads ERA5 reanalysis data which can take a significant amount of time depending on the Copernicus server queues.
   * Outcome: This generates the lightweight CSVs in `data/processed/` required for the training pipeline.

---

**Files of particular note:**
* `data/processed/combined_streamflow.csv`: this is the ground-truth streamflow data in units of $m^3/s$. Note that there will be some gaps in this data.
* `data/processed/glacier_volume_change_x.csv`: this is the monthly changes in mass balance from the mass balance model aggregated for each station. Units are in millions of cubic meters of water (MCM). The three files are different outputs of the mass balance model. `x=1` is the best performing model. Using all three models allows for an estimate of model confidence.
* `data/processed/static_attributes.csv`: this is the values of static variables for each station. Area is in units of $\mathrm{km}^2$, elevation is in $\mathrm{m}$, and slope is unitless.
* `data/processed/climate/`: this folder contains CSV files of the dynamic variables, structured in the same way as `combined_streamflow.csv`. Temperature has units of degrees celcius while precipitation variables are in units of millimeters averaged over the basin. Climate days use fixed UTC-7 (no daylight saving). ERA5-Land precipitation accumulations are differenced to hourly amounts, assigned to the preceding hour, and summed; temperature is sampled at each hour. Incomplete days are missing. Rain and snow use the temperature at the end of each precipitation interval. The notebook downloads the following January to complete the final study year.
* `data/output` contains daily predictions for each model, structured in the same manner as `combined_streamflow` except using units of millimeters over the basin area.
* `src/config.py` is used to consistantly reference common files and directories. Include this in your import statment when developing code or performing analysis. `from src.config import ___`.

---

## Repository Structure

```text
lstm_glacier_counterfactuals/
├── data/
│   ├── output/                  # model predictions of streamflow
│   ├── processed/               # data processed for use in model training and analysis
│   │   ├── climate/                    # daily climate data for each basin
│   │   │   ├── daily_precipitation.csv # daily precipitation by basin
│   │   │   ├── daily_rainfall.csv      # daily rainfall by basin
│   │   │   ├── daily_snowfall.csv      # daily snowfall by basin
│   │   │   ├── daily_temp_max.csv      # daily max temperature by basin
│   │   │   └── daily_temp_min.csv      # daily min temperature by basin
│   │   ├── combined_streamflow.csv     # daily observed mean streamflow per basin
│   │   ├── glacier_volume_change_1.csv # monthly mass balance by basin for fnn file
│   │   ├── glacier_volume_change_2.csv # monthly mass balance by basin for fnn_cluster file
│   │   ├── glacier_volume_change_3.csv # monthly mass balance by basin for lstm file
│   │   └── static_attributes.csv       # static attributes for each basin
│   └── raw/                     # raw data downloads (unmodified)
│       ├── dem_data/            # downloaded digital elevation maps
│       ├── drainage_areas/      # drainage area polygons
│       ├── era5/                # temperature and precipitation data downloaded from ERA5
│       │   ├── precipitation/   # raw hourly precipitation data
│       │   └── temperature/     # raw hourly temperature data
│       ├── mass_balance/        # Modeled monthly mass balance data
│       │   ├── ts_monthly_const_area_fnn.csv
│       │   ├── ts_monthly_const_area_fnn_cluster.csv
│       │   └── ts_monthly_const_area_lstm.csv
│       ├── RGI-western-canada/  # RGI glacier data and polygons
│       ├── spatial_bounds.csv   # latitude and longitude bounds used for downloads
│       └── station_metadata.csv # raw HYDAT station metadata
├── figures/                     # Manuscript figures
├── hpc/                         # HPC (UBC Sockeye) submission & environment scripts
│   ├── job.sh                   # Main SLURM execution script
│   ├── setup_env.sh             # Conda environment setup for PyTorch/CUDA
│   └── submit.sh                # Job submission wrapper
├── models/                      # Saved models
├── local_postprocessing/        # Local setup for figures notebook
│   ├── clean_local.sh           # Cleanup script for local cached evaluation runs
│   └── setup_local.sh           # Setup script for local analysis environment
├── notebooks/                   # Jupyter notebooks for data processing & paper figures
│   ├── 01_data_preprocessing.ipynb # Gauge filtering, ERA5-Land extraction, & attribute building
│   └── 02_paper_figures.ipynb      # Main manuscript figure generation
├── src/                         # Core Python package
│   ├── __init__.py
│   ├── climate.py               # ERA5-Land climate processing routines
│   ├── config.py                # Central experiment configuration & default paths
│   ├── data_ingestion.py        # HYDAT hydrometric data readers
│   ├── data_utils.py            # Normalization, sequence building, & masking utilities
│   ├── dataset.py               # PyTorch Dataset classes for sequence windows
│   ├── inference.py             # Factual and Counterfactual (g=0) prediction engine
│   ├── models.py                # Regional LSTM architecture definitions
│   ├── processing.py            # Data pipeline orchestration
│   ├── spatial_utils.py         # Geospatial intersections & polygon operations
│   └── training.py              # Loss functions (Masked NSE*) and training loop
├── .gitignore
├── bundle_project.py            # Utility to bundle project dependencies for HPC transfer
├── preprocessing_requirements.txt  # Dependencies for local file downloading and preprocessing
├── postprocessing_requirements.txt # Dependencies for local analysis & figure generation
├── requirements.txt             # Primary PyTorch training dependencies for HPC
├── README.md
├── run_training.py              # Main CLI entry point for training and evaluation
├── secrets.env                  # Email and allocation code for HPC setup
└── setup.py                     # Local package installation setup
```

---

## Model & Experiment Configurations
The `run_training.py` pipeline supports multiple architectures, loss functions, and input feature sets to facilitate broad experiment testing. The specific setup used in the paper was the combination of `lstm`, NSE*, and `topographic` input set.

1. **Model Architectures** (`<model_type>`):
* `lstm`: A standard Long Short-Term Memory network where static catchment attributes are concatenated with dynamic meteorological inputs at each timestep.
* `ealstm` An Entity-Aware LSTM where static catchment attributes are explicitly separated from dynamic inputs to modulate the input gate.

2. **Loss Functions**:
* NSE* (`BasinAveragedNSELoss`): A basin-averaged Nash-Sutcliffe Efficiency loss function. This normalizes the loss across catchments to prevent high-variance basins from dominating the optimization. (Set as default in `run_training.py`)
* MSE (`MaskedMSELoss`): A standard Mean Square Error loss function. (To use this, modify the `criterion` variable inside `run_training.py`)

3. **Input Feature Configurations** (`<exp_name>`)
* `baseline`:
  * Dynamic: `temp_max`, `temp_min`, `precip`
  * Static: `glacier_pct`
* `area`:
  * Dynamic: `temp_max`, `temp_min`, `precip`
  * Static: `basin_area_km2`, `glacier_pct`
* `topographic`:
  * Dynamic: `temp_max`, `temp_min`, `precip`
  * Static: `basin_area_km2`, `mean_elev`, `elev_range`, `mean_slope`, `glacier_pct`
* `phase-split`:
  * Dynamic: `temp_max`, `temp_min`, `rain`, `snow`
  * Static: `basin_area_km2`, `mean_elev`, `elev_range`, `mean_slope`, `glacier_pct`

---

## Multi-task streamflow and glacier training

[run_training.py](./run_training.py) also supports glacier supervision with a standard
LSTM. Existing commands remain streamflow-only by default, and existing checkpoint
formats are unchanged. Multi-task runs use separate filenames.

Run four station folds for each approach (eight models in total):

```bash
python run_training.py --exp_name topographic --model_type lstm --multitask both
```

Use `--multitask traditional` or `--multitask counterfactual` for four models of one
approach. Add `--fold_id 0` to run one fold (IDs 0–3); omit `--member_id` for
multi-task training. Both approaches use the same random station partition,
controlled by `--fold_seed 42`. Each eligible glacier station is withheld from
glacier training exactly once. All stations retain their training-period
streamflow observations in every fold. Eligibility requires positive glacier area
and at least two usable training-period observations in the selected months.

The architectures are defined in [src/models.py](./src/models.py):

- **Traditional:** a two-output dense layer predicts streamflow and `g(h)`. The
  second output is interpreted as metres of water per day over glacier area, so
  `glacier_area_km2 * g(h)` is glacier runoff in MCM/day. Multiplying by
  `1000 / basin_area_km2` converts it to basin mm/day. Physical, unnormalized
  glacier area gates the output, guaranteeing zero at non-glacierized stations.
- **Counterfactual:** daily glacier runoff is the factual streamflow minus the
  prediction after setting glacier cover to physical zero (then normalizing).
  Both branches retain gradients and use the same dropout mask. All other
  inputs remain identical. Predictions are signed; neither approach clips the
  glacier signal to positive values or enforces glacier runoff ≤ streamflow.

Training defaults:

| Setting | Default | CLI option |
| --- | --- | --- |
| Streamflow batch | 512 station-days | `--batch_size` |
| Glacier batch | 8 complete station-months | `--glacier_batch_size` |
| Glacier months | August | `--glacier_months 8` |
| Glacier loss weight | 1 | `--glacier_weight` |
| Glacier loss interval | `floor(Q batches / glacier batches)` | `--glacier_every_k` |
| Glacier variance floor | 0.000001 basin mm² | `--glacier_variance_floor` |
| Model / fold seeds | 42 / 42 | `--seed` / `--fold_seed` |
| Epochs / early-stop patience | 50 / 5 | `--epochs` / `--patience` |
| Hidden size / learning rate | 256 / 0.001 | `--hidden_size` / `--learning_rate` |
| Lookback / loader workers | 365 days / 4 | `--sequence_length` / `--num_workers` |

Streamflow uses the existing modified NSE loss. Daily glacier predictions are
summed over each complete calendar month **before** computing squared error.
Glacier loss is the mean squared monthly error divided by that station's
population variance of usable, selected-month targets in **1980–2005 only**.
The small configurable variance floor handles constant observations. Missing
daily input windows invalidate the entire glacier month; missing streamflow
observations do not invalidate glacier supervision. As in the original model,
the prediction for day `t` uses meteorological inputs `[t - lookback : t]`.

Every kth streamflow update minimizes `Lq + lambda * Lg`; other updates minimize
`Lq`. Each glacier batch is consumed once per epoch, including partial final
batches. The default interval may leave streamflow-only updates at the end of
the epoch. A manually supplied interval must fit all glacier batches into the
epoch. Lambda is the weight on participating updates; there is no additional
rescaling by k, so sparse scheduling reduces glacier influence over an epoch.

Checkpoint selection uses `validation Lq + lambda * validation Lg`, with glacier
validation restricted to the three training-station folds in 2006–2012. Held-out
glacier stations never influence optimizer updates or checkpoint selection.
Their training-year variances are used only to normalize their final evaluation.
Final reports distinguish station holdout status from train/validation/test years;
2013–2022 is the temporal test period.

**Target interpretation:** the default target comes from
[glacier_volume_change_1.csv](./data/processed/glacier_volume_change_1.csv), or a
matching wide monthly CSV supplied with `--glacier_target_file`. Dates may be
any day of their calendar month; duplicate months are rejected. The conversion is
`target_mm = -mass_change_MCM * 1000 / basin_area_km2`, without clipping positive
mass-balance months. August net mass loss is a proxy for glacier runoff, not a
measurement of all glacier melt, rainfall and storage fluxes. The default local
data has 87 eligible stations, giving holdouts of 22, 22, 22 and 21 stations.
Random station folds also do not guarantee independence between nested or
overlapping glacier catchments.

Outputs are prefixed `<experiment>_lstm_<approach>_fold_<id>`:

- [models/](./models) receives model weights and a manifest containing features,
  normalization, seeds, station folds, loss settings and training variances.
- [data/output/](./data/output) receives daily `*_streamflow.csv` and
  `*_glacier_runoff.csv` (basin mm/day), plus `*_noglacier.csv` for the
  counterfactual approach. Invalid input windows remain NaN.
- `*_monthly_glacier.csv` contains observed/predicted monthly basin mm, station
  holdout status and temporal split; `*_metrics.json` contains separate scores.
- `*_history.csv` records task losses, glacier batch counts and the average
  scheduled update objective. `--skip_full_predictions` skips the daily exports
  while retaining monthly evaluation, useful for development runs.

On Sockeye, the optional third argument selects multi-task training and changes
the job array to four folds:

```bash
./hpc/submit.sh topographic lstm both
# Example: a different lambda, with the same folds for both approaches
GLACIER_WEIGHT=0.5 FOLD_SEED=42 ./hpc/submit.sh topographic lstm both
```

The default two-argument submission still launches the existing ten-member
streamflow ensemble. Run the focused tests with `python -m unittest discover -s tests -v`.

## High Performance Compute Setup (UBC ARC Sockeye)
To train the LSTM model, this project utilized UBC ARC Sockeye. The following steps can be followed to set up this project on Sockeye:

1. **Create a Secrets File**
   Create a file named `secrets.env` in the project root containing your email and Sockeye allocation code.
   ```text
   # secrets.env
   EMAIL="<your email>"
   ACCOUNT="<alloc-code>-gpu"
   ```
   Note: The -gpu suffix is required for running in a GPU environment.
2. **Bundle the Project**
   Run the bundle script, `python bundle_project.py`, in your terminal from the project root. This creates a zip file excluding the raw data.
3. **Upload to Sockeye**
   Run `scp project_upload.zip <cwl>@sockeye.arc.ubc.ca:/scratch/<alloc-code>/` replacing `<cwl>` with your UBC CWL and `<alloc-code>` with your Sockeye allocation code.
   Note that to connect to Sockeye you must be connected to a UBC secure network or connect to [UBC myVPN](https://it.ubc.ca/services/email-voice-internet/myvpn/setup-documents)
4. **Connect and Extract**
   SSH into Sockeye and unzip the project.
   ```bash
   ssh <cwl>@sockeye.arc.ubc.ca
   cd /scratch/<alloc-code>
   unzip project_upload.zip -d lstm_glacier_counterfactuals
   cd lstm_glacier_counterfactuals
   ```
5. **Setup Environment (One-time)**
   This script loads the required Python modules, creates a virtual environment, and installs dependencies.
   ```bash
   chmod +x hpc/setup_env.sh
   ./hpc/setup_env.sh
   ```
   *Troubleshooting*: If you recieve an error, try running this first and then trying again:
   ```bash
   sed -i 's/\r$//' setup_env.sh
   sed -i 's/\r$//' submit.sh
   sed -i 's/\r$//' job.sh
   ```
6. **Submit the Job**
   The submit script automatically handles directory setup, secrets injection, and SLURM submission. You must provide the experiment name and model type as command-line arguments. 
   ```bash
   chmod +x hpc/submit.sh
   ./hpc/submit.sh <experiment_name> <model_type>
   ```
   (Example: `./hpc/submit.sh topographic lstm`) 

### Monitoring and Results
* **Check Status:** Run `squeue -u <cwl>` to see your job in the queue.
* **View Logs:** Once running, track progress live: `tail -f logs/train_*.out`
* **Retrieve Results:**
   Once the job status has changed to `COMPLETED`, you can download the trained model and the factual/counterfactual predictions to your local machine. Saved files can be found at the following locations, with `member_id` corresponding to each of the 10 ensemble runs (0-9):
   * Trained models: `models/<exp_name>_<model_type>_member_<member_id>.pth` (*Example:* `topographic_lstm_member_0.pth`)
   * Factual predictions: `data/output/<exp_name>_<model_type>_preds_member_<member_id>.csv` (*Example:* `topographic_lstm_preds_member_0.csv`)
   * Counterfactual predictions: `data/output/<exp_name>_<model_type>_preds_noglacier_member_<member_id>.csv` (*Example:* `topographic_lstm_preds_noglacier_member_0.csv`)
   The following code will download the necessary files:
   ```bash
   # download the factual and counterfactual predictions
   scp -r <cwl>@sockeye.arc.ubc.ca:/scratch/<alloc-code>/lstm_glacier_counterfactuals/data/output/* ./data/output/
   ```
   ```bash
   # download saved models
   scp -r <cwl>@sockeye.arc.ubc.ca:/scratch/<alloc-code>/lstm_glacier_counterfactuals/models/* ./models/
   ```

---

## Postprocessing & Figure Generation
After retrieving the factual and counterfactual predictions from the HPC cluster (or downloading the paper results from Zenodo), use the local postprocessing environment to generate the manuscript figures.

### Option 1: `venv` (Recommended for Windows)
1. Create the virtual environment:
```bash
python -m venv lstm-counterfactual-postprocessing-env
```
2. Activate the environment:
  * PowerShell: `.\lstm-counterfactual-postprocessing-env\Scripts\Activate.ps1`
  * Command Prompt: `.\lstm-counterfactual-postprocessing-env\Scripts\activate.bat`
3. Upgrade `pip` and install the required dependencies:
```bash
python -m pip install --upgrade pip
pip install -r postprocessing_requirements.txt
```
4. Install `ipykernel` and register the environment:
```bash
pip install ipykernel
python -m ipykernel install --user --name lstm-counterfactual-postprocessing-env --display-name "LSTM Counterfactual Postprocessing"
```
5. Install the local project configuration:
```bash
pip install -e .
```

### Option 2: Automated via `pyenv` (Recommended for macOS & Linux)
*Prerequisite: Ensure `pyenv` and `pyenv-virtualenv` are installed on your system.*

An automated bash script is provided to handle the entire lifecycle of the environment, including Python installation, environment creation, dependency installation, and kernel registration.

1. Open your terminal and navigate to the local postprocessing directory:
```bash
cd local_postprocessing
```
2. Make the setup script executable:
```bash
chmod +x setup_local.sh
```
3. Run the setup script:
```
./setup_local.sh
```
*(Note: To completely remove the kernel and virtual environment from your system later, you can run `./clean_local.sh`)*

### Run the figure notebook
Once the setup is complete, open `notebooks/02_paper_figures.ipynb` and select your new environment from the kernel dropdown menu. This notebook processes the downloaded prediction arrays and reproduces all figures and performance summary tables from the manuscript.

---

## Funding & Acknowledgements
* **Funding** This research was supported by a Canada Graduate Scholarship – Master's (CGS M) from the Natural Sciences and Engineering Research Council of Canada (NSERC) awarded to Tyler Wilson.
* **Compute** Computational resources and systems administration were provided by Advanced Research Computing at the University of British Columbia (UBC ARC Sockeye).
