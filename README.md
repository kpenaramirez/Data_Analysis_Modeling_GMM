# Data Analysis & Modeling Utilities

## Overview
A collection of Python and R tools for statistical modeling, clustering, peak extraction, and large-scale data exploration. The scripts support both exploratory analysis and probabilistic modeling workflows, including 2-D clustering, Gaussian mixture modeling, and automated peak detection.

## Why it matters
Analysts working with complex or high-volume datasets often need reproducible, script-based workflows to extract structure, identify patterns, and visualize results. These utilities streamline common tasks such as clustering, peak identification, and model fitting, enabling faster iteration and more consistent analytical outputs.

## Setup
- Python = 3.8
- R (optional, for visualization history files)

Install Python dependencies:

`bash
python -m pip install -r requirements.txt

## Usage
The repository includes several standalone analysis scripts and notebooks:

- **clus_2D_emcee.py**
  Performs 2-D clustering using MCMC-based sampling methods. Useful for probabilistic cluster estimation and uncertainty quantification.

- **get_all_peak.py**
  Extracts peaks from datasets, supporting automated identification of local maxima for signal or distribution analysis.

- **get_combi_all.py**
  Generates combined or aggregated outputs across multiple datasets or parameter configurations.

- **XDGMM_LargeScaleData.ipynb**
  A Jupyter notebook demonstrating large-scale modeling using Extreme Deconvolution Gaussian Mixture Models (XDGMM).

- **DataVisualization_R.Rhistory**
  RStudio command history capturing exploratory visualization steps.

Each script can be run independently. Outputs typically include processed arrays, diagnostic plots, or model summaries depending on the workflow.

## License
MIT — feel free to adapt these tools for your own projects.
