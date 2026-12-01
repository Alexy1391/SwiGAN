# SwiGAN: generative SWI trajectories and drought subsidence costs

This repository holds two connected pieces of work:

1. **SwiGAN**, a conditional generative adversarial network that produces monthly maps of the Soil
   Wetness Index (SWI) on Météo-France's SAFRAN grid from climate covariates. Rolled out month
   after month on its own output, it turns a climate scenario into an ensemble of possible SWI
   trajectories for a region.
2. **A pricing chain** (`pricing/`) that turns SWI maps, observed or generated, into each commune's
   eligibility to the French natural-catastrophe (CatNat) drought regime, and then into the cost
   of drought claims (clay shrink-swell, or "subsidence"), per department of the Grand Est region.

```text
climate covariates (DRIAS or SIM2) + observed SWI
        │  python -m swigan.train
        ▼
trained generator: checkpoint + standardisation statistics
        │  python -m utils.dispersion_select (optional), then python -m swigan.inference
        ▼
ensemble of generated monthly SWI maps (.npy)
        │  python pricing/cout_secheresse_swi_genere.py, with the components fitted in pricing/
        ▼
CatNat eligibility per commune and drought cost per department, for every trajectory
```

Contents: [How the pieces fit](#how-the-pieces-fit) · [Datasets](#datasets) ·
[Code files](#code-files) · [Installation](#installation) · [Data layout](#data-layout) ·
[Running the project end to end](#running-the-project-end-to-end) · [Tests](#tests) ·
[Notes](#notes)

## How the pieces fit

### SwiGAN

For a given month, the generator receives that month's climate covariates, the SWI maps of the
preceding months (`train.input_steps` of them), an embedding of the calendar month and random
noise, and returns the SWI map of the month. It is a UNet with scSE attention, stochastic depth,
dropout and noise injected in every block (optionally also a spatially coherent noise channel).
Two critics share a convolutional trunk with minibatch discrimination: a patch critic that scores
tiles of the map and a frame critic that scores the whole map. Training uses the Wasserstein loss
with gradient penalty and DiffAugment on the critics' inputs. The generator loss adds a pixel term
(L1, or a proper score over a mini-ensemble) and a feature-matching term. Every reduction over
space can be restricted to the region's cells, so a region of any shape can sit on a rectangular
grid.

At inference the model is rolled out. It is seeded with observed SWI, and every generated month is
fed back as history for the next one, with fresh noise at each step. Repeating this gives an
ensemble of trajectories. Optional inference-time settings widen and recentre the ensemble: state
dispersion, seasonal offsets, the amplitude of the coherent noise and dropout left active.
`utils/dispersion_select.py` selects them on past windows.

### Cost chain

For each year and each SWI scenario (observed, or one generated trajectory):

1. **Eligibility.** For each SAFRAN cell, the annual indicator is the SWI of the driest month. Its
   return period is read from its rank in a 30-year sliding window, and thresholds 1 and 2 of the
   CatNat drought criterion flag abnormal cells. A commune is eligible as soon as one cell covering
   it is.
2. **Cost of a commune if it is recognised:** `C_c = τ_c × Σ_m t_m × p_d × S_m`, where `τ_c` is the
   share of the commune's houses damaged in a recognised year, and for each house `m`, `t_m` is
   the damage rate given by a GLM, `p_d` the price per square metre in its department and `S_m`
   its floor area.
3. **Intensity.** `τ_c` is scaled by a frequency multiplier `g` (a hierarchical negative-binomial
   model of drought claim counts against drought intensity), and the cost per claim by a severity
   multiplier `h` (a hierarchical Gamma model). Both are normalised so that, on average over the
   data they were calibrated on, they keep the frequency and cost levels unchanged. Their
   posterior draws are carried through to the cost. For commune `c` in year `t`:
   `C_ct = τ_ct × Σ_m (t_m × p_d × S_m) × h_ct / h̄`, with `τ_ct = min(τ_c × g_ct / ḡ_c, τ_max)`
   and `τ_max` = 10 %.
4. **Recognition.** The SWI criterion makes far more communes eligible than the decrees
   recognise (4,957 against 829 in Grand Est in 2022): a commune is recognised only if its mayor
   applies and the interministerial commission accepts. The cost of an eligible commune is
   therefore weighted by `π = P(recognition | eligibility)`, 0.15 by default
   (`--p-reconnaissance`), an arbitrary value taken from outside studies. The result is the
   expected cost; recognition is not drawn commune by commune.
5. **Cost of the year:** `Σ_c eligible_ct × π_c × C_ct` over the communes, reported per
   department with posterior intervals, next to the expected number of recognised communes
   `Σ_c eligible_ct × π_c`. For generated SWI the spread across trajectories is reported as
   well.

On observed SWI, the per-commune parameters of this formula are written to a table you can edit,
and frozen values are reused by the next run (see
[step 7](#7-edit-or-freeze-the-cost-parameters-optional)).

## Datasets

No data is stored in the repository: `.gitignore` excludes data files and run artefacts. The
scripts read them from the locations given under [Data layout](#data-layout).

### Climate and soil moisture

- **Soil Wetness Index (SWI), Météo-France.** Monthly soil wetness index produced by the
  SAFRAN-ISBA-MODCOU hydrometeorological chain, with soil and vegetation held uniform across France
  ("uniform SWI"), on the SAFRAN grid.
  - _Role:_ the variable SwiGAN learns to generate. Observed SWI seeds every rollout with its
    recent history and is the reference that generated maps are scored against. In the pricing
    chain it is the input of the CatNat drought criterion, which is defined on this uniform SWI.
    It provides the past years of the sliding return-period window, the fixed climatology that
    drought intensity is measured against, and the "observed" scenario that generated costs are
    compared with.
- **DRIAS regional climate projections.** Bias-corrected daily climate variables on the SAFRAN
  grid for the historical period and the RCP 4.5 and RCP 8.5 scenarios: potential
  evapotranspiration, specific humidity, precipitation, downwelling long-wave and short-wave
  radiation, wind speed, and mean, maximum and minimum temperature. They are aggregated to monthly
  values per grid cell. The data used are the RACMO22E_EC-EARTH projections produced by Royal Netherlands Meteorological Institute.
  - _Role:_ the covariates that condition the generator. Training pairs them with observed SWI;
    at inference, the covariates of a scenario drive the generated SWI.
- **SIM2 reanalysis, Météo-France.** Daily SAFRAN-ISBA-MODCOU reanalysis of observed weather on the
  same grid. The monthly SIM2 files are read only for plots.
  - _Role:_ an alternative source of the DRIAS data for the same covariates, computed from observed weather rather than from a climate model. `utils/sim2_to_monthly.py` converts it to the training format, so that a model can be trained and compared on observed weather (`config/train_swigan_sim2*.yaml`).
- **Region tables (derived from the previous data).** One table per region and period, with one row per grid cell and
  month: grid coordinates, date, covariates and the SWI target. Training tables come as
  chronological train, validation and test files. Inference tables hold the months that seed a
  rollout followed by the months to generate. France-wide tables of observed SWI feed the national
  intensity indicators of the pricing chain.
  - _Role:_ the direct inputs of training, inference and evaluation. They are built outside this
    repository by the DRIAS preprocessing pipeline (daily netCDF files to monthly tables), or here
    with the SIM2 scripts of `utils/`.

### Insurance claims and CatNat decisions

- **Allianz natural-catastrophe claims database (confidential).** Individual claim records of the
  insurer's natural-catastrophe claims, drought claims among them. It is not distributed with the
  repository.
  - _Role:_ the only source of claim-level losses. It is used to match claims to individual houses
    and fit the damage-rate model (claim cost relative to the value of the house, by house
    characteristics), to estimate how the frequency of drought claims varies with drought intensity
    (multiplier `g`), and to estimate how the cost of a claim varies with it (multiplier `h`). The
    cost scripts read only the fitted parameters, never the database.
- **ONRN indicators (Observatoire national des risques naturels, built on CCR data).** Indicators
  per commune of the drought claims indemnified under the CatNat regime: average claim frequency,
  cumulative cost and average cost, given in classes.
  - _Role:_ the frequency indicator sets the level of `τ_c`, the share of houses damaged in a
    recognised year. The cost indicators are the benchmark that the cost computed on observed SWI
    is checked against.
- **National export of CatNat recognition decrees, datagouv.fr.** One line per commune, recognised episode and decree, for all perils. This dataset is called « Arrêtés de catastrophe naturelle par commune » on data.gouv.fr.
  - _Role:_ tells which commune-years were recognised for drought. It turns the ONRN average
    frequency into a rate per recognised year, defines the commune-years the frequency and severity
    models are fitted on, and calibrates the intensity multipliers on past recognitions.
- **CatNat decrees published in the Journal officiel (DILA open-data feeds).** Full texts of the
  decrees, listing recognised and rejected applications and, for recent drought decrees, which
  criteria were met.
  - _Role:_ measures the share of applications that succeed, and lets the eligibility computed from
    SWI be compared with official decisions. Downloaded by `pricing/taux_succes_catnat.py`.

### Buildings, values and exposure

- **BDNB (Base de données nationale des bâtiments), departmental exports for Grand Est.** Building
  data: usage, footprint, number of levels, construction year, materials, clay shrink-swell hazard
  class, address points and transaction statistics. The data can be downloaded by departments on the BDNB website.
  - _Role:_ the exposed houses. It gives the individual houses of each commune with their floor
    area and characteristics, the buildings that claims are matched to, and the covariates of the
    damage-rate model.
- **DVF (Demandes de valeurs foncières, DGFiP).** Raw files of property transactions.
  - _Role:_ the departmental price per square metre of houses (`p_d`), which values the damaged
    houses; prices per commune are also computed, for analysis. The Alsace-Moselle departments are
    absent from DVF; departmental median prices from the notaries' website are hard-coded for them.
- **SDES indicator of exposure to clay shrink-swell, per commune.** Number of individual houses per
  commune and how many sit in medium or high hazard on the BRGM hazard map. Downloaded
  automatically in frequence_secheresse_swi.py (URL_RGA).
  - _Role:_ the exposure (houses) and the clay-share covariate of the national frequency model, and
    the clay share used by the intensity multipliers.
- **FFB construction cost index (Fédération française du bâtiment).** Quarterly building cost index,
  read from the FFB website.
  - _Role:_ deflates claim costs to constant euros before the intensity models are fitted.

### Geographic references

- **Commune boundaries** (Etalab administrative contours, and geo.api.gouv.fr for Grand Est),
  downloaded (cf apparier_sinistres_maisons.py and confronter_eligibilite_catnat.py for Grand Est and prix_m2_communes.py for the rest) and cached.
  - _Role:_ maps SAFRAN cells to the communes they cover, with the area of intersection, and gives
    the adjacency between communes used by the neighbouring-commune rule, the spatial effect of the
    frequency model and the smoothing of prices.
- **INSEE table of commune changes** (mergers and code changes). Downloaded in prix_m2_communes.py (URL_MOUVEMENTS) and cached.
  - _Role:_ brings the commune codes of DVF, CatNat decrees and SDES to the current list of
    communes.
- **Commune reference table** (`communes-france-<year>.parquet`).
  - _Role:_ adds commune populations to the table `τ_c` is modelled on.

## Code files

### Entry points: `swigan/`

| File                           | Purpose                                                                                                                                                                                                                                                                                                                                                                                         |
| ------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `swigan/train.py`              | Training entry point (Hydra, `config/train_swigan.yaml`). Reads the region tables and turns them into map stacks, cuts the year-based splits (train, val, calibration, test) and computes the standardisation statistics on the training split. Builds the model, or loads a checkpoint to fine-tune it with the current config's objective and schedule. Trains with Lightning, checkpointing on the free-running validation rollout, then copies the best checkpoint to `checkpoints/best.ckpt` and tests it. |
| `swigan/inference.py`          | Inference entry point (`config/inference_swigan.yaml`). Loads a checkpoint and its training statistics, optionally recalibrates BatchNorm on the training split, seeds the rollout with the observed SWI preceding the start date and generates N trajectories month by month, optionally with a dispersion spec. Saves them as a `.npy` array in SWI units.                                           |
| `swigan/evaluate.py`           | Scores generated trajectories against observed SWI over the same months (`config/evaluate_swigan.yaml`): per-pixel MSE, RMSE, MAE, SMAPE, R² and correlation, averaged over trajectories and saved as `.npz`.                                                                                                                                                                                   |
| `swigan/engines/swigan_lit.py` | `TTTSWIGAN`, the Lightning module: generator and critics, WGAN-GP critic step, generator step (adversarial, pixel or proper-score, and feature-matching terms), DiffAugment, masks and padding to the generator canvas, validation and test metrics, AdamW optimisers (with a separate learning rate for the noise gains) and cosine schedules.                                                      |
| `swigan/__init__.py`, `swigan/engines/__init__.py` | Package markers.                                                                                                                                                                                                                                                                                                                                                            |

### Configuration: `config/` (Hydra)

| File                                      | Purpose                                                                                                                                                                                                                      |
| ----------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `train_swigan.yaml`                       | Base training configuration (DRIAS covariates, Grand Est by default): data files and year splits, grid size, architecture, losses, noise and mask options, rollout metric, BatchNorm recalibration, checkpointing. Every option is documented inline. |
| `train_swigan_sim2.yaml`                  | The base configuration with SIM2 covariates instead of DRIAS.                                                                                                                                                                |
| `train_swigan_sim2_pyramid_coherent.yaml` | SIM2 variant with the full mask-aware path (mask channels, masked normalisation, critics on the padded canvas, mask pyramid) and the coherent noise channel.                                                                  |
| `finetune_energy_swigan.yaml`             | Fine-tunes a checkpoint with the energy score over a mini-ensemble.                                                                                                                                                          |
| `finetune_coherent_swigan.yaml`           | Energy-score fine-tune with the coherent noise channel switched on.                                                                                                                                                          |
| `inference_swigan.yaml`                   | Inference: input table and start date, checkpoint and statistics, number of trajectories, dispersion spec, inference dropout, BatchNorm recalibration. Most diagnostic scripts of `utils/` read it too.                       |
| `evaluate_swigan.yaml`                    | Evaluation of a saved `.npy` against observations.                                                                                                                                                                           |
| `dispersion_select.yaml`                  | Search grid and windows for `utils/dispersion_select.py`.                                                                                                                                                                    |

### Model building blocks: `modules/`

| File                                                                         | Purpose                                                                                                                                                                                  |
| ---------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `modules/generator/unet_generator.py`                                        | `UNetGenerator`: frame encoder, noise vector concatenated at the bottleneck, frame decoder.                                                                                              |
| `modules/generator/unet_frame_encoder.py`                                    | Encoder blocks: strided convolutions with scSE attention, stochastic depth, noise injected with learned gains, optional coherent noise and late dropout, followed by the centre block.   |
| `modules/generator/unet_frame_decoder.py`                                    | Decoder blocks: transposed convolutions, skip connections, scSE attention, dropout on the first blocks, noise injection.                                                                 |
| `modules/generator/center_block.py`                                          | Convolution block at the end of the downsampling path.                                                                                                                                   |
| `modules/generator/temporal_encoder.py`, `temporal_decoder.py`               | LSTM/GRU encoder and decoder from an earlier spatio-temporal variant. Not used by the current model.                                                                                     |
| `modules/discriminator/base_discriminator.py`                                | Shared critic trunk: three strided convolution blocks and minibatch discrimination, mask-aware and independent of the grid size.                                                        |
| `modules/discriminator/patch_gan_discriminator.py`                           | Patch critic head: one score per tile, aggregated by a mean or a learned readout.                                                                                                        |
| `modules/discriminator/frame_discriminator.py`                               | Frame critic head: convolutions, pooling over the tiles that hold data, linear readout.                                                                                                  |
| `modules/discriminator/minibatch_discrimination.py`                          | Minibatch discrimination layer.                                                                                                                                                          |
| `modules/discriminator/info_gan_network.py`, `temporal_discriminator.py`     | InfoGAN head and 3D temporal critic from the earlier variant. Not used.                                                                                                                  |
| `modules/base_conv_blocks.py`                                                | Convolution building blocks (2D and 3D, generator and critic) and `MaskedSequential`, which passes the region mask to the layers that take one.                                          |
| `modules/masking.py`                                                         | Mask-aware operations: masked BatchNorm, InstanceNorm and GroupNorm, coverage pyramids for the critics and the generator, masked means, DiffAugment that carries the mask along.         |
| `modules/scse.py`                                                            | Spatial and channel squeeze-and-excitation attention, with mask-aware pooling.                                                                                                           |
| `modules/batchnorm.py`                                                       | Stops the generator passes made during the critic step from writing BatchNorm running statistics.                                                                                        |
| `modules/diff_augment.py`                                                    | Differentiable augmentation (DiffAugment) of the critics' inputs.                                                                                                                        |
| `modules/utils.py`                                                           | Noise-gain initialisation, coherent noise field, Glorot initialisation, channel presets.                                                                                                 |
| `modules/__init__.py`, `modules/generator/__init__.py`, `modules/discriminator/__init__.py` | Package markers.                                                                                                                                                          |

### Data, training support and diagnostics: `utils/`

Modules marked "library" are imported by other code; the others are run as `python -m utils.<name>`.

**Data preparation and loading**

| File                                 | Purpose                                                                                                                                                                                                 |
| ------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `utils/preprocessing.py`             | Library. Reads tables (CSV, TSV, Parquet, or several files as one chronological frame), filters years, converts comma decimals, completes the grid with padding cells, turns tables into map stacks, standardises the SWI history. |
| `utils/swi_dataset.py`               | Library. `SWIDataset` (covariates of the month plus previous SWI maps, to the SWI of the month) and the builders of standardised train, val and test datasets.                                         |
| `utils/sim2_to_monthly.py`           | Converts daily SIM2 files into the monthly covariate table, on the grid and in the units of the DRIAS tables. Can restrict the output to a region and merge the observed SWI.                           |
| `utils/sim2_build_splits.py`         | Builds SIM2 train, val and test tables on exactly the cell-months of the DRIAS splits, taking the observed SWI from them.                                                                                |
| `utils/swi_autoregressive_dataset.py` | Dataset of the earlier forecasting variant. Not used.                                                                                                                                                   |

**Training and inference support**

| File                                | Purpose                                                                                                                                       |
| ----------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| `utils/callbacks.py`                | Library. Lightning callbacks: BatchNorm recalibration before validation, free-running rollout metrics on val and test, map figures during training. |
| `utils/rollout.py`                  | Library. Free-running rollout over a split and its scores (RMSE, CRPS, spread, monthly spread shape).                                        |
| `utils/rollout_score.py`            | Rescores a finished checkpoint's rollout on the val, calibration and test splits, with the training configuration.                           |
| `utils/batchnorm_recalibration.py`  | Library. Recomputes the generator's BatchNorm running statistics on the training split.                                                     |
| `utils/inference_modes.py`          | Library. Context manager that keeps dropout active at inference.                                                                              |
| `utils/metrics.py`                  | Library. Per-date and per-pixel metrics (RMSE, MSE, MAE, SMAPE, R², correlation).                                                             |

**Ensemble calibration**

| File                          | Purpose                                                                                                                                                                  |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `utils/ensemble_scores.py`    | Proper ensemble scores (fair CRPS, rank histogram, spread-skill ratio); scores the ensemble described by the inference configuration.                                    |
| `utils/spread_shape.py`       | Library. Ratio of ensemble spread to error for each calendar month, at region and pixel level, and the pass/fail test built on it.                                       |
| `utils/dispersion.py`         | Library. State dispersion (members that see a neutral history, per-member history shift) and seasonal offsets; reads and writes the dispersion spec.                    |
| `utils/dispersion_select.py`  | Selects the dispersion settings and the coherent-noise amplitude on past windows, scores the transfer to held-out windows and writes `state_dispersion.json` for inference. |
| `utils/coherent_channel.py`   | Library. Loads checkpoints into a model that has the coherent noise channel and sets its amplitude at scoring time.                                                      |
| `utils/bias_correction.py`    | Estimates a global bias offset on the calibration window and scores its transfer to the test rollout.                                                                    |
| `utils/bias_structure.py`     | Splits the rollout's mean error into a model offset and the climate anomaly of the scored window.                                                                        |
| `utils/climatology_anchor.py` | Anchors the settled part of the rollout to the training climatology, without observations of the scored window.                                                          |
| `utils/noise_gain_sweep.py`   | Sweeps a global gain on the injected noise and scores calibration by lead time.                                                                                          |
| `utils/noise_gain_transfer.py` | Picks the noise gain on calibration windows and scores the transfer to the test window.                                                                                 |

**Diagnostics**

| File                          | Purpose                                                                                       |
| ----------------------------- | --------------------------------------------------------------------------------------------- |
| `utils/stochasticity_probe.py` | How much of the ensemble spread comes from the noise vector and how much from the noise injected in the blocks. |
| `utils/noise_scale_probe.py`  | Size of the injected noise relative to the activations, per block, and how far the gains moved. |
| `utils/dropout_probe.py`      | What dropout left active at inference adds to the ensemble.                                   |
| `utils/epoch_sweep.py`        | Scores (CRPS, spread, RMSE) along the saved checkpoints of a run.                             |
| `utils/critic_diagnostics.py` | How well each critic head separates observed from generated maps (AUC, Cohen's d).            |
| `utils/batch_composition.py`  | The same separation with real and generated maps mixed in one batch.                          |
| `utils/fresh_critic.py`       | Trains a new critic against a frozen generator to measure how detectable its samples are.     |
| `utils/field_stats.py`        | Roughness, spatial standard deviation and mean of generated versus observed maps.             |
| `utils/generator_gradient.py` | Share of the generator update that comes from each loss term.                                 |
| `utils/lipschitz_probe.py`    | Distribution of the critics' input-gradient norms.                                            |
| `utils/compare_regions.py`    | Scores the saved trajectories of several regions side by side.                                |

**Plots**

| File                          | Purpose                                                                                                        |
| ----------------------------- | -------------------------------------------------------------------------------------------------------------- |
| `utils/plot_inference_maps.py` | Month-by-month figures of an inference: observation, ensemble mean, one member, spread.                       |
| `utils/plot_region_maps.py`   | Monthly maps of SWI, temperature and precipitation for a region, from a region table or a monthly SIM2 file.  |
| `utils/rasters_utils.py`      | Plotting helper from the earlier code. Not used.                                                               |
| `utils/__init__.py`           | Package marker.                                                                                                |

### Pricing chain: `pricing/`

The pricing scripts and their docstrings are written in French; on the main chain, `--help`
prints the full methodology of each script. Scripts marked _claims_ read the confidential claims
database.

**Main cost chain, in run order**

| File                              | Purpose                                                                                                                                                                                                      |
| --------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `prix_m2_departements.py`         | Price per square metre of houses and flats per department, from the raw DVF files.                                                                                                                           |
| `prix_m2_communes.py`             | Price per square metre of houses per commune, completed with neighbouring communes where sales are few (not used by the cost itself). Downloads and caches the commune contours and the INSEE table of commune changes, and holds the commune adjacency and Alsace-Moselle prices that later scripts import. |
| `extract_maisons.py`              | Extracts individual houses and their characteristics from the BDNB exports, per department and for the whole region.                                                                                         |
| `taux_destruction_onrn.py`        | `τ_c`, the share of houses damaged in a recognised year, per commune: from the ONRN frequency indicator and the recognised years, and modelled where ONRN gives no value.                                     |
| `apparier_sinistres_maisons.py`   | _Claims._ Matches claims to BDNB houses by location.                                                                                                                                                         |
| `glm_taux_dommage.py`             | _Claims._ Gamma GLM of the damage rate (claim cost over house value) on house characteristics, fitted on all perils and on drought claims alone; the drought fit gives `t_m`.                                |
| `indice_ffb.py`                   | Reads the FFB construction cost index and caches it.                                                                                                                                                         |
| `intensite_swi.py`                | Drought intensity per commune and year from France-wide observed SWI (anomaly of the driest month, deficit from June to October), with the rank and the eligibility; cached for the scripts below.           |
| `frequence_secheresse_swi.py`     | _Claims._ Hierarchical negative-binomial model (PyMC) of drought claim counts per recognised commune-year against intensity and clay exposure, with commune effects (iid or BYM2) and year effects. Writes the posterior draws of `g`. |
| `severite_secheresse_swi.py`      | _Claims._ Hierarchical Gamma model (PyMC) of the deflated cost per drought claim against intensity. Writes the posterior draws of `h`.                                                                        |
| `cout_secheresse_departements.py` | Drought cost per Grand Est department and year on observed SWI, optionally with `g` and `h`, compared with the ONRN cost indicators. Writes the parameters of every commune to `output/parametres_cout_communes.csv`, which you can edit and freeze for later runs (step 7). |
| `cout_secheresse_swi_genere.py`   | The same chain on the SWI generated by `swigan/inference.py`: eligibility, intensity and cost per trajectory and per department, next to the same chain run on observed SWI.                                  |
| `eligibilite_catnat.py`           | Library and command line: from SWI to CatNat drought eligibility (driest-month indicator, sliding-window rank, thresholds 1 and 2, commune rule). Used by the cost scripts.                                   |
| `extraire_catnat.py`              | Reads the CatNat decree export, corrects drought periods shifted by one day and writes the drought and ground-movement subsets. Its reader is used by the other scripts.                                      |

**CatNat decisions and validation of the criterion**

| File                                | Purpose                                                                                                                       |
| ----------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `taux_succes_catnat.py`             | Parses the Journal officiel CatNat decrees (DILA feeds) and counts recognised and rejected applications per peril and year. |
| `confronter_eligibilite_catnat.py`  | Compares the eligibility computed on observed SWI with the published decisions, for the communes of Grand Est.               |
| `m_kappa_eligibilite.py`            | Beta-binomial parameters (`m`, `κ`) of commune eligibility across years.                                                     |
| `correspondance_communes_mailles.py` | Approximate commune-to-cell correspondence from BDNB address points (earlier approach, superseded by the contours).          |

**Exploratory analyses and earlier approaches**

| File                          | Purpose                                                                                                                                          |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| `glm_secheresse_swi.py`       | _Claims._ Drought damage-rate GLM with the year effect replaced by SWI intensity. Its deflator is reused by `severite_secheresse_swi.py`.       |
| `sinistres_valeur.py`         | _Claims._ First exploration of the claims database: column detection, and claims set against the house values of their commune.               |
| `analyse_exposition_argile.py` | Exposure counted per commune versus exposure from the clay hazard of each building, on one department.                                         |
| `modele_valeur.py`            | Predictive power of the BDNB variables for DVF house values.                                                                                    |
| `validation_cout_pondere.py`  | Whether the error on predicted house values holds once weighted by hazard and vulnerability.                                                    |
| `calibration_cout_paper.py`   | Calibrates a per-building cost scale on the cost function of the SwiGAN article (equation 6.1).                                                 |
| `cout_subsidence_futur.py`    | The article's cost function (section 6.2) applied to eligibility tables of future trajectories.                                                 |
| `cout_argile_attendu.py`      | Expected cost through a model of the probability of recognition (complementary log-log, beta prior on applications).                            |
| `plot_prix_m2.py`             | Histogram of the DVF price per square metre of houses in one department.                                                                        |

### Tests: `tests/`

The tests build small synthetic inputs and need no data. Run them with `python -m pytest tests`.

| File                                   | What it checks                                                                                                                   |
| -------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| `test_batchnorm_recalibration.py`      | Which generator passes write BatchNorm running statistics, and their recalibration.                                              |
| `test_coherent_channel.py`             | Setting the coherent channel's amplitude at scoring time, and loading checkpoints written before the channel existed.           |
| `test_coherent_noise.py`               | The spatially coherent noise channel survives spatial averaging, unlike the per-pixel noise.                                     |
| `test_dispersion.py`                   | State dispersion and seasonal offsets; the unperturbed rollout stays identical when they are off.                                |
| `test_energy_loss.py`                  | Fair CRPS and energy-score pixel terms (estimator and properness) and history dropout.                                           |
| `test_finetune_overrides.py`           | Fine-tuning from a checkpoint uses the current configuration's objective, schedule and noise-gain learning rate.                 |
| `test_generator_masking.py`            | The mask-aware generator path: unchanged when off, independent of the region's coverage when on.                                 |
| `test_inference_standardization.py`    | Inference feeds the SWI history in the standardised units used in training.                                                      |
| `test_masking.py`                      | The mask-aware critic path and end-to-end training steps on several grid shapes.                                                 |
| `test_sim2_to_monthly.py`              | SIM2 daily-to-monthly conversion: units, statistics, incomplete months, compatibility with the trainer.                          |
| `test_split_years.py`                  | Year-based splits, context carried across splits, statistics on training years only, export of `best.ckpt`.                    |
| `test_spread_shape.py`                 | The monthly spread-shape test and the ensemble scores on the rollout path.                                                       |
| `__init__.py`                          | Package marker.                                                                                                                  |

### Project files

| File                      | Purpose                                                                                                                       |
| ------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `pyproject.toml`          | Package metadata, dependencies, the `dev` and `pricing` extras, Ruff settings.                                                |
| `uv.lock`                 | Locked dependency versions for `uv`.                                                                                          |
| `.pre-commit-config.yaml` | Pre-commit hooks: file checks, Prettier (YAML, Markdown, JSON), TOML formatting, mypy, Ruff lint and format.                  |
| `.gitignore`              | Keeps data, checkpoints, logs, run outputs and local driver scripts out of version control.                                   |
| `data/.gitkeep`           | Keeps the empty `data/` folder in the repository.                                                                             |

## Installation

```bash
uv sync --extra dev --extra pricing      # or: pip install -e ".[dev,pricing]"
```

- Python 3.11 or 3.12. Versions are pinned in `pyproject.toml` and `uv.lock`. Training uses a CUDA
  GPU when one is available.
- The `pricing` extra adds DuckDB, GeoPandas, Shapely, SciPy, statsmodels, PyMC, ArviZ, nutpie and
  numba. The PyMC models are compiled with nutpie's numba backend, so no C++ compiler is needed
  (the scripts set `PYTENSOR_FLAGS=cxx=` themselves).
- Run every command from the repository root. The SwiGAN side is run as modules
  (`python -m swigan.train`, `python -m utils.<name>`), so `swigan`, `modules` and `utils` import
  without installation. The pricing scripts import each other by file name and are run as
  `python pricing/<script>.py`.
- The SwiGAN scripts use Hydra: choose a configuration with `--config-name <name>` and override
  simple values with `key=value`. Paths are easier to set in the YAML files.

## Data layout

The SwiGAN configurations use paths relative to the launch directory, the repository root:

```text
Outputs/                                            (not versioned)
├── <scenario>/<Region>/data_train.parquet          training tables, DRIAS covariates
├── <scenario>/<Region>/data_val.parquet
├── <scenario>/<Region>/data_test.parquet
├── <scenario>/<Region>/<Region>_<first>_<last>.parquet   inference input tables
├── sim2/<Region>/data_{train,val,test}.parquet     training tables, SIM2 covariates
├── dispersion/<name>/state_dispersion.json         dispersion spec
└── inference_<name>.npy                            generated trajectories
<experiment_name>/<date_time>/                      one folder per training run
```

A table holds one row per grid cell and month with the columns `year`, `month`, `x`, `y`,
`scenario` (non-zero on real cells; padding rows get 0), the covariates listed in
`dataset.input_columns` and the target `swi_u`.

The pricing scripts take their defaults from constants at the top of each file, resolved from the
`pricing/` folder. Most can be overridden on the command line (`--swi`, `--catnat`, `--sin`, ...).

```text
<parent folder>/
├── <repository>/
│   ├── catnat.csv                          CatNat decree export (--catnat)
│   ├── communes-france-<year>.parquet      commune reference table
│   ├── Outputs/inference_<name>.npy        default of --swi-genere
│   └── pricing/
│       ├── ONRN_*.xlsx                     ONRN indicator workbooks
│       ├── bdnb_grand_est/dep_<code>/csv/  BDNB exports
│       ├── dvf/ValeursFoncieres-*.txt      DVF raw files
│       ├── cache/                          downloads and intermediate caches
│       └── output/                         results, among them:
│           ├── cout_secheresse_{communes,departements,intensite}.csv
│           │                               cost on observed SWI (step 6b)
│           ├── parametres_cout_communes.csv
│           │                               parameters per commune, editable (step 7)
│           └── parametres_cout_communes_precedent.csv
│                                           the same table before the last run
└── SwiGAN/Outputs/rcp_8.5/
    ├── Grand Est/                          observed SWI tables of Grand Est,
    │                                       data_{train,val,test}.parquet (--swi)
    └── France/                             France-wide observed SWI tables (intensite_swi.py --swi)
```

The claims database never goes into the repository. Give its path with `--sin` or the
`SIN_EVT_NAT` environment variable.

`confronter_eligibilite_catnat.py`, and the defaults of `eligibilite_catnat.py` and
`correspondance_communes_mailles.py`, still point to an earlier folder layout: pass the paths
explicitly or adjust the constants.

## Running the project end to end

### 1. Prepare the SwiGAN input tables

**DRIAS covariates.** Place the region tables under `Outputs/<scenario>/<Region>/` (see
[Data layout](#data-layout)): `data_train.parquet`, `data_val.parquet`, `data_test.parquet`, plus
an inference table that holds the months seeding the rollout followed by the months to generate.
The DRIAS preprocessing pipeline that builds them is not part of this repository.

**SIM2 covariates (optional).** To train on observed weather, build the same tables from the daily
SIM2 files:

```bash
python -m utils.sim2_to_monthly "<SIM2 folder>/QUOT_SIM2_*.csv" \
    --points "Outputs/rcp_8.5/Grand Est/data_train.parquet" \
    --output Outputs/sim2/Grand_Est/covariates.parquet
python -m utils.sim2_build_splits \
    --covariates Outputs/sim2/Grand_Est/covariates.parquet \
    --splits-dir "Outputs/rcp_8.5/Grand Est" \
    --output-dir Outputs/sim2/Grand_Est
```

`--points` keeps exactly the cells of an existing region table. By default (`--stat max`) the
monthly aggregation matches the DRIAS tables.

### 2. Train SwiGAN

```bash
python -m swigan.train                                  # config/train_swigan.yaml
python -m swigan.train --config-name train_swigan_sim2  # SIM2 covariates
```

For another region or variant, copy `config/train_swigan.yaml`, set the three file paths,
`dataset.split_years`, `dataset.map_dimensions` (the height and width of the region's grid) and
`experiment_name`, then run `python -m swigan.train --config-name <your config>`.

A run writes to `<experiment_name>/<date_time>/` (or `logging.save_directory`):

- `checkpoints/best.ckpt`, the checkpoint selected on the free-running validation rollout, and
  `checkpoints/best_checkpoint.json`, its epoch and score;
- `checkpoints/last.ckpt`, to resume training;
- `train_dataset_statistics.npz`, the standardisation statistics needed at inference;
- `lightning_logs/` for TensorBoard (`tensorboard --logdir <run>/lightning_logs`) and `figures/`.

Optional follow-ups:

```bash
# Rescore a checkpoint's rollout on the val, calibration and test splits
# (add --config-name if the run did not use the default configuration)
python -m utils.rollout_score train.checkpoint_path=<run>/checkpoints/best.ckpt
# Fine-tune a checkpoint with the energy score
python -m swigan.train --config-name finetune_energy_swigan \
    train.checkpoint_path=<run>/checkpoints/best.ckpt
```

### 3. Select the ensemble dispersion (optional)

In `config/dispersion_select.yaml`, set `model.checkpoint_path`,
`model.train_dataset_statistics_path`, `dataset.filepaths` (the region's tables, concatenated into
one continuous record) and `output.directory`, then run:

```bash
python -m utils.dispersion_select
```

The spec is written to `<output.directory>/state_dispersion.json`. Skip this step to run the
unperturbed rollout.

### 4. Generate SWI maps

In `config/inference_swigan.yaml`, set:

- `dataset.filepath`: the inference table. It must hold at least `train.input_steps` observed
  months before the start date, then the covariates of every month to generate;
- `dataset.starting_year` and `dataset.starting_month`: the first generated month. The pricing
  chain needs January and whole calendar years;
- `dataset.input_columns`: the same list, in the same order, as in training;
- `model.checkpoint_path` (`<run>/checkpoints/best.ckpt`) and
  `model.train_dataset_statistics_path` (`<run>/train_dataset_statistics.npz`);
- `model.saving_path`: the output file (`.npy` is appended);
- `model.num_trajectories`, `model.num_trajectories_per_batch`, `model.noise_std`;
- `model.dispersion`: the spec from step 3, or `null`, and `model.inference_dropout` (the value
  the spec was selected with);
- `model.batchnorm_recalibration`: the run's training table, with `years` set to the training
  years when the run used `dataset.split_years`, or `null` to keep the stored statistics.

Then run:

```bash
python -m swigan.inference
```

The output array has the shape (trajectories, months, 1, height, width), in SWI units, with zeros
outside the region.

### 5. Check the generated maps (optional)

```bash
python -m swigan.evaluate               # config/evaluate_swigan.yaml: per-pixel metrics, .npz
python -m utils.plot_inference_maps     # figures in <model.saving_path>_figures/
python -m utils.ensemble_scores         # CRPS, rank histogram, spread-skill ratio
```

All three compare the generated maps with observations, so the generated months must have been
observed. In `config/evaluate_swigan.yaml`, use the same table and start date as the inference,
and set `dataset.map_dimensions`, `evaluation.trajectories_path` and `evaluation.saving_path`. The
other two scripts read `config/inference_swigan.yaml`: `plot_inference_maps` plots the saved
`.npy`, while `ensemble_scores` reruns the ensemble from that configuration, with dropout off and
on.

### 6. Compute drought costs

**6a. Fit the pricing components, once.** The order below respects the dependencies between
scripts. Results go to `pricing/output/` and `pricing/cache/`.

```bash
# Prices, houses and frequency level (public data)
python pricing/prix_m2_departements.py
python pricing/prix_m2_communes.py
python pricing/extract_maisons.py
python pricing/taux_destruction_onrn.py

# Damage rate (claims database)
python pricing/apparier_sinistres_maisons.py --sin <path to the claims database>
python pricing/glm_taux_dommage.py --sin <path to the claims database>

# Drought intensity and the intensity multipliers g and h (claims database for the last three)
python pricing/indice_ffb.py
python pricing/intensite_swi.py
python pricing/frequence_secheresse_swi.py --effet-commune iid --seuil --sin <path>
python pricing/frequence_secheresse_swi.py --effet-commune bym2 --seuil --sin <path>
python pricing/severite_secheresse_swi.py --sin <path>
```

The two frequency runs produce the variants `deficit_iid_seuil` and `deficit_bym2_seuil`, and the
severity run the variant `deficit`, which are the defaults of the cost on generated SWI. The BYM2
model needs a lot of memory; its docstring gives sampler settings that fit.

**6b. Cost on observed SWI (optional).** This reference run checks that every component is in
place and compares the cost with the ONRN indicators:

```bash
python pricing/cout_secheresse_departements.py --annees <years> \
    --intensite deficit_iid_seuil deficit_bym2_seuil --severite deficit
```

It writes the cost per commune, per department and per intensity variant to
`pricing/output/cout_secheresse_{communes,departements,intensite}.csv`. It also writes the
parameters it used for each commune to `pricing/output/parametres_cout_communes.csv`. To edit or
freeze them, see [step 7](#7-edit-or-freeze-the-cost-parameters-optional).

**6c. Cost on generated SWI.**

```bash
python pricing/cout_secheresse_swi_genere.py \
    --swi-genere Outputs/<inference>.npy \
    --grille "<inference table read in step 4>.parquet" \
    --intensite deficit_iid_seuil deficit_bym2_seuil --severite deficit
```

Requirements:

- the inference comes from a Grand Est model, on the Grand Est grid;
- it starts in January and covers whole calendar years;
- `--grille` is the table the inference read;
- the observed SWI tables (`--swi`) reach at least the year before the first generated year,
  because the sliding window of the CatNat criterion mixes observed and generated years.

The script prints eligibility and cost per year, per variant and per department. It writes
`pricing/output/cout_secheresse_swi_genere_{trajectoires,synthese,departements,communes}.csv`,
with the same chain run on observed SWI alongside for the years where it exists.
`--annee-dommage` chooses the year whose GLM effect sets the cost level, and `--plafond-s` caps the
intensity at the largest value seen during estimation. `--p-reconnaissance` sets the probability
that an eligible commune is recognised (0.15 by default, 1 to cost every eligible commune); the
same value applies to every commune, since this script does not read the parameter table.

### 7. Edit or freeze the cost parameters (optional)

`cout_secheresse_departements.py` writes the parameters it used for every commune to
`pricing/output/parametres_cout_communes.csv`. It reads that file back at the start of the next
run. You can edit values in the file and freeze them, which changes the cost without refitting
any part of the chain. `cout_secheresse_swi_genere.py` does not read this table.

**The table.** It has one row for each commune that has houses in `maisons_grand_est.csv`: 5,111
communes for Grand Est. Its columns are the terms of

```text
cost(t) = Σ_c eligible_ct × π_c × C_ct
C_ct = τ_ct × Σ_m (t_m × p_d × S_m) × h_ct / h̄
τ_ct = min(τ_c × g_ct / ḡ_c, τ_max)
```

| Column                        | Meaning                                                                                                                         | Computed by                  | Can be frozen |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------- | ---------------------------- | ------------- |
| `code_commune_insee`          | INSEE code of the commune, key of the table                                                                                     | `extract_maisons.py`         | key           |
| `libelle_commune`, `dep`      | name and department code (`57` for Moselle)                                                                                     | reference tables             | no            |
| `freeze`                      | 1 to keep every value of the row on the next run                                                                                | you                          |               |
| `n_maisons`                   | number of houses                                                                                                                | `extract_maisons.py`         | no            |
| `surface_plancher_m2`         | total floor area of the houses, `Σ_m S_m`                                                                                       | `extract_maisons.py`         | no            |
| `p_d`                         | price per m² applied to the commune, that of its department                                                                     | `prix_m2_departements.py`    | yes           |
| `tau_c`                       | share of houses damaged in a recognised year                                                                                    | `taux_destruction_onrn.py`   | yes           |
| `tau_max`                     | cap on the share of damaged houses, 10 % by default (`TAU_MAX`)                                                                 | `taux_destruction_onrn.py`   | yes           |
| `t_m`                         | damage rate of the commune: the houses' `t_m` averaged with floor-area weights, so that `Σ_m t_m p_d S_m = t_m × p_d × surface_plancher_m2` | `glm_taux_dommage.py`        | yes           |
| `p_reconnaissance`            | `π_c`, probability that the commune is recognised when it is eligible, `--p-reconnaissance` (0.15 by default)                   | this script                  | yes           |
| `g_sur_gbar_<year>_<variant>` | `g_ct / ḡ_c`, posterior mean, for each year of `--annees` and each variant of `--intensite`                                     | `frequence_secheresse_swi.py` | yes           |
| `h_sur_hbar_<year>_<variant>` | `h_ct / h̄`, posterior mean, for each year of `--annees` and each variant of `--severite`                                        | `severite_secheresse_swi.py` | yes           |
| `cout_si_reconnue`            | `C_c` without intensity: `min(τ_c, τ_max) × p_d × t_m × surface_plancher_m2`                                                    | this script                  | no            |

The `g` and `h` columns exist only after a run with `--intensite` and `--severite`, for example
`g_sur_gbar_2022_deficit_iid_seuil` and `h_sur_hbar_2022_deficit`. Every run recomputes the
columns that cannot be frozen, so editing them has no effect. `t_m` and `S_m` are per commune
here: to change the damage rate of individual houses, refit `glm_taux_dommage.py`.

**Editing the file.** Open it in Excel or LibreOffice, change the cells, then save it as CSV under
the same name. The script accepts:

- the file as written (comma separator, decimal point), or the French Excel CSV (semicolon
  separator, decimal comma);
- UTF-8 or Windows-1252 encoding;
- codes that lost their leading zero in the spreadsheet (`8001` for `08001`, `8` for `08`);
- percentages: `8 %` is read as 0.08;
- in `freeze`: `1`, `x`, `oui`, `vrai`, `true` or `yes`. Anything else, or an empty cell, means
  the row is not frozen.

Rules to follow:

- keep the column names; a column the script does not know is ignored and dropped at the next
  write;
- an empty cell is recomputed, even on a frozen row;
- a negative value or a commune listed twice stops the run with an error;
- close the file in the spreadsheet before running. Otherwise the script cannot rewrite it: it
  writes the cost outputs, then stops with a message.

**Freezing values.** An edited value is used only if it is frozen; otherwise the next run
overwrites it. There are three ways to freeze:

| To keep                                     | Do                                                                                                                    |
| ------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| every value of some communes                | set `freeze` to 1 on their rows, then run as usual                                                                    |
| some parameters, for every commune          | `--freeze p_d`, `--freeze tau_max t_m`, ... `g_sur_gbar` and `h_sur_hbar` cover all their year and variant columns    |
| the whole table                             | `--freeze` with no name                                                                                               |

The two ways combine: a cell is frozen if its row is frozen or its parameter is named. The `freeze`
flags are written back, so a row stays frozen on later runs until you set it back to 0. The
`--freeze` option applies only to the run it is given to.

**How a frozen value enters the cost.**

- `p_d`, `t_m`: `C_c` changes in proportion.
- `tau_c`: `C_c` changes in proportion, and `τ_ct = min(τ_c × g_ct / ḡ_c, τ_max)` uses the new
  value.
- `tau_max`: the cap for that commune, on `τ_c` in `C_c` and on `τ_ct`.
- `p_reconnaissance`: the cost of the commune in every year where it is SWI-eligible changes in
  proportion, in the comparison with ONRN as well (`model × π E`). Costs computed on the
  recognition decrees (`model × R`) do not use it. A value above 1 stops the run.
- `g_sur_gbar_<year>_<variant>`: sets the posterior mean of `g_ct / ḡ_c` for that commune, year
  and variant. Each posterior draw is multiplied by the frozen value divided by the recomputed
  mean, so the 90 % interval keeps the model's spread. The cap `τ_max` applies after. `ḡ_c`
  itself is not changed. A frozen value for a year between 1995 and 2021 also enters the
  comparison with ONRN over that period.
- `h_sur_hbar_<year>_<variant>`: the same, on the cost per claim, in the `× h` results.
- Without `--intensite`, frozen `g` and `h` values are not used, and the run says so.

**What the run reports and keeps.**

- At the start, it prints how many rows are frozen and how many values were taken from the table
  for each parameter.
- Before rewriting the table, it copies it to `parametres_cout_communes_precedent.csv`. Recover
  an edit lost by mistake from there; the copy is replaced at every run.
- It lists, per column, the cells of unfrozen rows whose recomputed value differs from the
  previous table. Each is either an edit you forgot to freeze or a part of the chain refitted
  since.
- `g` and `h` columns for years or variants absent from the run are carried over unchanged.
- A frozen commune that is no longer in the chain is ignored with a warning.
- The department summary prints the median `p_d` of the department's communes.

**Examples.**

```bash
# 1. Create the table
python pricing/cout_secheresse_departements.py --annees 2003 2022 \
    --intensite deficit_iid_seuil deficit_bym2_seuil --severite deficit
# 2. Edit pricing/output/parametres_cout_communes.csv in a spreadsheet, save, close it
# 3. Run again with the same options, adding --freeze ... if needed
```

- **Another price per m² for Moselle.** Set `p_d` on the rows where `dep` is 57, then run with
  `--freeze p_d`. Every `p_d` is then taken from the table, the other departments' values
  included, until you run without the option.
- **A cap of 8 % instead of 10 %.** Fill the `tau_max` column with 0.08, then run with
  `--freeze tau_max`.
- **A recognition probability that depends on the commune.** Fill `p_reconnaissance` (for
  example higher for large communes, whose mayors apply more often), then run with
  `--freeze p_reconnaissance`. For one value everywhere, `--p-reconnaissance 0.2` is enough.
- **Stress one commune in 2022.** On its row, multiply `g_sur_gbar_2022_deficit_iid_seuil` by 1.5
  and set `freeze` to 1. Its other values are frozen at their current level too.
- **Back to the fitted values.** Set `freeze` back to 0, or empty the edited cells, then run
  without `--freeze`.

Frozen values do not follow the chain. If you refit a part of it (a new GLM, new posterior draws
of `g`), frozen cells keep their old values: unfreeze them to pick up the new fit.

## Tests

```bash
python -m pytest tests
```

## Notes

- **Confidentiality of the claims database.** Scripts read it in place from its path and never
  copy it. What they write stays in `pricing/output/`, which is not versioned and must not be
  committed. The cost scripts read only fitted parameters. `parametres_cout_communes.csv` holds
  parameters fitted on the claims (`t_m`, `g`, `h`) but no claim, and stays in `pricing/output/`
  like the other results.
- **Files not in version control.** The `run_*.sh` launchers used for the experiments, the logs and
  JSON results at the root, and the SwiGAN research article are kept locally. Some docstrings
  mention these launchers, and "the paper" or "the article" in comments refers to that article.
- **Docstrings.** Most modules explain in their docstring why each option exists and what it was
  measured to do. Read them before changing a default.
