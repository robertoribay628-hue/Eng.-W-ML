Physics Informed Machine Learning for Rotating Detonation Engines; Roberto Ribay

This repository contains all files for the final project in MANE-4961 Engineering with Machine Learning. A physics-informed machine learning model was developed and trained on two rotating detonation engine datasets in order to predict the maximum temperature and pressure in such an engine.

The two datasets used include one publicly available dataset created by Mohammed Bello Sani containing operational conditions of several CFD simulations of an RDE. The second dataset was generated using a Matlab RDE simulator developed by Paul Augustus.

In this model, the theoretical maximum temperature and pressure is calculated using . Then, a gaussian process regressor 

To run the model, download the model files ("plot_vae_pt_evolution.py", "rde_OpenFOAM_Model.ipynb", and "rde_Matlab_Model.ipynb") the matlab_cases.csv from the 

Instructions to run the code 
Summary of results and key findings
