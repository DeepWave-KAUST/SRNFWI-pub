![LOGO](https://github.com/DeepWave-Kaust/SRNFWI-dev/blob/main/asset/logo.png)

Reproducible material for **Full-waveform inversion with integrated seismic data processing via a shared representation network - Xinru Mu, Omar M. Saad and Tariq Alkhalifah.**

[Click here](https://kaust.sharepoint.com/:f:/r/sites/M365_Deepwave_Documents/Shared%20Documents/Restricted%20Area/REPORTS/DW0132?csf=1&web=1&e=PrcMOD) to access the Project Report. Authentication to the _Restricted Area_ filespace is required.

# Project structure
This repository is organized as follows:

* :open_file_folder: **asset**: folder containing logo;
* :open_file_folder: **velocity**: folder containing Marmousi model;
* :open_file_folder: **utils**: set of common function to run FWI;
* :open_file_folder: **results/fwi_image**: containing the inverted results;
* :open_file_folder: **Model**: convolutional autoencoder neural network;
* :open_file_folder: **observed_data**: containing the synthetic dataset

## Notebooks
The following notebooks are provided:

- :orange_book: ``Forward.ipynb``: notebook performing forward modeling to generate the synthetic dataset;
- :orange_book: ``SRNFWI.ipynb``: notebook performing SRNFWI;


## Getting started :space_invader: :robot:
To ensure reproducibility of the results, we suggest using the `environment.yml` file when creating an environment.

Simply run:
```
sh install_env.sh
```
It will take some time, if at the end you see the word `Done!` on your terminal you are ready to go. 

Remember to always activate the environment by typing:
```
conda activate SRNFWI
```

**Disclaimer:** All experiments have been carried on a Intel(R) Xeon(R) Silver 4316 CPU @ 2.30GHz equipped with a single NVIDIA A100 GPU. Different environment configurations may be required for different combinations of workstation and GPU.

## Cite us 
DW0132 - Xinru Mu, Omar M. Saad and Tariq Alkhalifah. (2026) Full-waveform inversion with integrated seismic data processing via a shared representation network.
