## RTPred

### Verified Operating Systems

- **Linux**: Ubuntu 26.04 LTS
- **macOS**: Tahoe 26.6.2
- **Windows**: 11 (Ubuntu 26.04 LTS on Windows Subsystem for Linux)
![macOS](https://shields.io)

### Environment Setup
Install [Miniconda](https://continuumio-docs.readthedocs-hosted.com/miniconda/install/) and ensure the `conda` command is available in your PATH.  
Download this repository and create the conda environment with the following command:
```bash
conda env create -f environment.yml
```

---

### Data Preparation

#### Molecule Data
3D structures are generated from SMILES strings. Prepare a tab-delimited text file formatted as follows:
```text
[Compound ID]    [Compound Name]    [SMILES]
```

#### Retention Time Data
The retention time data required for model construction should be a tab-delimited text file formatted as follows:
```text
[Compound ID]    [Retention Time]
```

---

### Model Construction Workflow

#### 3D Coordinate Generation
Navigate to the `MoleculeGenerator` directory and run the following Python script:
```bash
python XTB_MMFF_GFN2.py [Your Input SMILES File]
```
Output files are organized into separate folders for each compound and are generated within the `Optimization_Run_` directory.  
If pH-dependent structures are required, add the command-line option (e.g., for pH 2.5) as follows:
```bash
python XTB_MMFF_GFN2.py [Your Input File] --pH 2.5
```
If the 3D coordinates do not converge to a local minimum, the compound entry will be written to `RestartMol_(date & time).smiles`. Re-run the script above using this restart file.  
If the 3D coordinates do not converge after several attempts, we recommend using `XTB_UFF_GFN2.py` instead of `XTB_MMFF_GFN2.py`.

*(Optional)* If pH-dependent structures are used, we recommend checking the input ionized structures using the script below before generating 3D coordinates:
```bash
python Check_pH_dependent_Smiles.py [Your Input SMILES File] --pH [Desired pH value]
```
This script comments out compound entries that cannot be ionized properly. For these entries, 3D coordinates may still be generated successfully without the `--pH` option.

#### Machine Learning Input Generation
To generate the machine learning input data, run the following Python script in the `MLInputGenerator` directory:
```bash
python MLInput.py [The Directory of 3D Coordinates of Your Molecules]
```

#### Model Construction
In the `ModelGenerator` directory, train the retention time prediction model using the ML input file and the retention time data file:
```bash
python PCA_SVR_Model.py [Your ML Input File] [Your R.T. Data File]
```
After running the script, a `.pkl` file will be generated. This file will be used for the inference process.  
Scripts for other ML models can be found in the `Other_Models` directory.

---

### Inference
Generate the ML input file in the same manner as described in the model construction section. Then, run the following script to predict retention times:
```bash
python Inference.py [Your ML Input File] [Your Model File]
```

---

### License
This project is licensed under the Apache License 2.0 - see the LICENSE file for details.

---
