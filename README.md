## Dataset Availability 
The datasets used are not included in the repository due to file size limits. However the datasets can be downloaded from the original sources. 
- Broad Species Datasets (BrSp): ECOTOX dataset - https://www.epa.gov/comptox-tools/ecotoxicology-ecotox-knowledgebase-resource-hub
- Broad Chemical Datasets (BrCh): Fish_with_DEB dataset - https://www.sciencedirect.com/science/article/pii/S0160412024001934

## Workflow  
If you want to replicate the analysis, the notebooks must be run in the following order  

0. [Ecotox Data Cleaning](./ECOTOX_cleaning.ipynb)
1. [Species Space](./Species_Space.ipynb)
2. [Chemical Space](./Chemical_Space.ipynb)

This creates the dataset BrSp and the input feature datasets. 

After these scripts you can run the repeated Cross Validation on 2 different datasets (BrSp or BrCh).
3a. [CV for BrSp](./Deep_MLP_BS_dataset/MLP_BS_RepCV.ipynb)
3b. [CV for BrCh](./Deep_MLP_BC_dataset/MLP_BC_RepCV.ipynb)

Finally you can train the same model structure on the entirety of the BrSp dataset and infer the missing data in it, by running the script
4. [Inference Phase](./outputs/3_Model/DeepMLP_inference.ipynb)

## .zip Files
- To mantain a compact size, the folder `mkCOInr_processing` has been compressed to a zip. Extract it to have access to the scripts used to obtain the genetic features of the species. 
- The file `mlp_model_obj.zip` contains the `mlp_model_obj.pkl` trained model object that can be imported in python. 