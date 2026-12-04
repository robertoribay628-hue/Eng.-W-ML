Physics Informed Machine Learning for Rotating Detonation Engines; Roberto Ribay

This repository contains all files for the final project in MANE-4961 Engineering with Machine Learning. A physics-informed machine learning model was developed and trained on two rotating detonation engine datasets in order to predict the maximum temperature and pressure in such an engine.

The two datasets used include one publicly available dataset created by Mohammed Bello Sani containing operational conditions of several OpenFOAM CFD simulations of an RDE. The second dataset was generated using a Matlab RDE simulator developed by Paul Augustus.

In this model, the theoretical maximum temperature and pressure are calculated either as a 1D shock tube expansion (for the OpenFOAM data) or from the Von Neumann spike (for the Matlab data). Then, a Gaussian process regressor is fed the log ratio of this value to the simulated values (from the corresponding dataset) as a target, while the values used in the previous calculations are used as input features.

To run the model, download the model files ("plot_vae_pt_evolution.py", "rde_OpenFOAM_Model.ipynb", and "rde_Matlab_Model.ipynb") the "matlab_cases.csv" from the data folder of this repository, and the files "RDE_hybrid_dataset_v9.csv" and "rde_full_dataset_72cases.npz" from the link to Mohammed Bello Sani's dataset: https://www.kaggle.com/datasets/mohammedbellosani/rde-72-spatiotemporal-cfd-dataset?resource=download

In the two jupyter notebooks, ensure that the correct csv and npz names are input into section 1. Afterwards, these notebooks should run normally. For the python code, run the command "python plot_vae_pt_evolution.py rde_full_dataset_72cases.npz --csv RDE_hybrid_dataset_v9.csv" and the respective plots should be automatically saved in the folder. Ensure that all dataset files are contained within the same folder as the code that is being run.

The results from this project appear to show that the model initially performed well using the OpenFOAM dataset, with less than 5% error using a leave-one-out cross-validation compared to using a constant correction factor on the theoretical values to obtain the simulated values. Unfortunately, this error increased to nearly 20% when using the Matlab dataset. Ultimately, with only a total of 31 cases, and with models and datasets inconsistent with one another, further work is required to determine the efficacy of PIMLs for RDE design analysis compared to simply using CFD simulations.
