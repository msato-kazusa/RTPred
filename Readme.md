# Environment Setup
Install Miniconda (https://continuumio-docs.readthedocs-hosted.com/miniconda/install/) and　make the "conda" command available.

Clone this repository and create conda environment as followed.
```
conda env create -f environment.yml  
```

---

# Data Preparation
## Molecule Data
The 3D structure will be generated from SMILES. Prepare tab-delimited text file as followed.
```
[Compound ID]    [Compound Name]    [SMILES]
```

## Retention Time Data
The retention time data required in the model construction process is a tab-delimited text file as follows. 
```
[Compound ID]    [Retention Time]
```

---

# Model Construction Workflow
## 3D coodinate generation
In the "Molecule Generator" directory, run the python script.
```
python XTB_MMFF_GFN2.py [Your Input File]
```

Output files are organized into separate folders for each compound and are generated within the "Optimization_Run_" directory.


If pH-dependent structures are required, add the command option (ex. pH 2.5) as followed.
```
python XTB_MMFF_GFN2.py [Your Input File] --pH 2.5
```

If the 3D coordinate is not converged into local minima, the compound entry will be written in the RestartMol_(date & time).smiles. Rerun the script above with the restart file.

If the 3D coordinate will not be converged in several rerun process, we recommend to use "XTB_UFF_GFN2.py" instead of "XTB_MMFF_GFN2.py"

(Optional) If pH dependent structure will be used, we recommend to check the input ionized structure using the script below before 3D coordinate generation.
```
python MoleculeGenerator/Check_pH_dependent_Smiles.py [Your Input File] --pH [Desired pH value]
```

This script will be comment out the compound entry that will be ionized inappropriately. From these compound entries, the 3D coordinates may be generated successfull without --pH option.

## Machine learning input generation

## Model construction

# Inference



# ライセンス関連
POS-EGNNに由来してApache-2.0 licenseを指定
POS-EGNNのmodel.pyにコメントアウトしたことを明記
```
# Modifications: Commented out unused code blocks by msato (2026).
```
