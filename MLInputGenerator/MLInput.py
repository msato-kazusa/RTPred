from posegnn_ft.model import PosEGNN_FT

import torch
import torch.nn as nn
from torch.utils.data import Dataset, ConcatDataset

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from ase.io import read
from ase.io.cube import read_cube_data
from scipy.fft import fftn, ifftn

from rdkit import Chem
from rdkit.Chem import Descriptors

from tqdm import tqdm
from tqdm.contrib.concurrent import process_map

import numpy as np
import pandas as pd

import glob
import gzip
import os
from pathlib import Path
import pickle
import sys
import psutil
import shutil
import subprocess
import tempfile
from natsort import natsorted


def build_data_from_ase(atoms):
    
    z = torch.tensor(atoms.get_atomic_numbers(), dtype=torch.long)
    box = torch.tensor(atoms.get_cell().tolist()).unsqueeze(0).float()
    pos = torch.tensor(atoms.get_positions().tolist()).float()
    batch = torch.zeros(len(z), dtype=torch.long)
    return Data(z=z, pos=pos, box=box, batch=batch, num_graphs=1)

def calculate_esp_fft(rho, dx, dy, dz):  # AI-Supported Code

    nx, ny, nz = rho.shape
    
    kx = np.fft.fftfreq(nx, d=dx) * 2 * np.pi
    ky = np.fft.fftfreq(ny, d=dy) * 2 * np.pi
    kz = np.fft.fftfreq(nz, d=dz) * 2 * np.pi
    
    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing='ij')
    K2 = KX**2 + KY**2 + KZ**2
    
    rho_fft = fftn(rho)
    
    with np.errstate(divide='ignore', invalid='ignore'):
        esp_fft = 4 * np.pi * rho_fft / K2
    esp_fft[K2 == 0] = 0.0

    esp = np.real(ifftn(esp_fft))
    return esp

def extract_all_descriptors_with_esp(rho, dx, dy, dz):  # AI-Supported Code

    rho = np.clip(rho, a_min=0.0, a_max=None)

    grad_x, grad_y, grad_z = np.gradient(rho, dx, dy, dz)
    grad_norm = np.sqrt(grad_x**2 + grad_y**2 + grad_z**2)
    
    rho_xx = np.gradient(grad_x, dx, axis=0)
    rho_yy = np.gradient(grad_y, dy, axis=1)
    rho_zz = np.gradient(grad_z, dz, axis=2)
    laplacian = rho_xx + rho_yy + rho_zz
    
    eps = 1e-8
    factor = 1 / (2 * (3 * np.pi**2)**(1/3))
    rdg = factor * grad_norm / (rho**(4/3) + eps)
    
    esp = calculate_esp_fft(rho, dx, dy, dz)
    
    mask = rho > 1e-4
    valid_rho = rho[mask]
    valid_lap = laplacian[mask]
    valid_rdg = rdg[mask]
    valid_esp = esp[mask]
    
    features = {
        'rho_max': np.max(valid_rho), 'rho_mean': np.mean(valid_rho), 'rho_std': np.std(valid_rho),
        'lap_min': np.min(valid_lap), 'lap_max': np.max(valid_lap), 'lap_mean': np.mean(valid_lap),
        'rdg_min': np.min(valid_rdg), 'rdg_mean': np.mean(valid_rdg),
        
        'esp_max': np.max(valid_esp), 
        'esp_min': np.min(valid_esp),
        'esp_mean': np.mean(valid_esp),
        'esp_std': np.std(valid_esp), 
        'esp_mean_abs': np.mean(np.abs(valid_esp))
    }
    
    return features

def calc_Electron_Density(molDir):

    cid = os.path.basename(molDir)
    xyzFile = os.path.join(molDir, 'xtbopt.xyz')

    smilesFile = glob.glob(os.path.join(molDir, '*.smiles'))[0]
    with open(smilesFile, 'r') as f:
        smiles = f.read().strip()

    #
    # Load Molecule from SDF & Confirm Charge and Spin Multiplicity
    #
    mol = Chem.MolFromSmiles(smiles)
        
    charge = Chem.GetFormalCharge(mol)
    radical = int(Descriptors.NumRadicalElectrons(mol))

    with tempfile.TemporaryDirectory() as tempdir:

        input = os.path.join(tempdir, 'xtbopt.xyz')
        shutil.copy2(xyzFile, input)

        conf = os.path.join(tempdir, 'conf.inp')
        confString = ['$cube', 'step=0.15', 'boff=3', '$write', 'density=true']
        with open(conf, 'w') as f:
            f.write('\n'.join(confString))
        
        subprocess.run(['xtb', 
                        '--input', conf,
                        'xtbopt.xyz',
                        '--chrg', str(charge),
                        '--uhf', str(radical),
                        ],
                        cwd=tempdir,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        check=True,)

        cube_path = os.path.join(tempdir, 'density.cub')

        with open(cube_path, 'r') as f:
            lines = f.read().strip().split('\n')
            dx = float(lines[3].split()[1]) * 0.52917721
            dy = float(lines[4].split()[2]) * 0.52917721
            dz = float(lines[5].split()[3]) * 0.52917721

        with open(cube_path, 'r') as f:
            rho, atoms = read_cube_data(f)

    features = extract_all_descriptors_with_esp(rho, dx, dy, dz)

    return [cid, features]


if __name__ == '__main__':

    nprocs = psutil.cpu_count(logical=False)

    pathToMollDirs = sys.argv[1]

    datasetName = os.path.basename(pathToMollDirs).replace('_3D_Coord', '')

    #
    # Load POS-EGNN-RT
    #
    device = torch.device('cpu')

    with gzip.open('POS-EGNN-RT.gz', 'rb') as f:
        model_scaler = torch.load(f, weights_only=False, map_location=device)

    scaler = model_scaler['scaler']
    model = model_scaler['model']
       

    '''with open('Scalar_EnamineRT.pkl', 'rb') as f:
        scaler = pickle.load(f)

    model = torch.load('POS-EGNN-RT.pt', weights_only=False, map_location=device)
    '''
    
    model.eval()

    #
    # 3D coordinate directories
    #
    p = Path(pathToMollDirs)
    inputDirs = [dir for dir in p.iterdir() if dir.is_dir()]
    inputDirs = natsorted(inputDirs)

    #
    # Calculate Features
    #
    
    # POS-EGNN-RT Prediction
    compIndices = []
    predRtDict = {}

    for inputDir in tqdm(inputDirs, desc='Predicted R.T.', ascii=' #'):

        if os.path.isdir(inputDir):
            compId = os.path.basename(inputDir)

            # POS-EGNN-RT
            xyzFile = os.path.join(inputDir, 'xtbopt.xyz')

            atoms = read(xyzFile, format='xyz')
            data = build_data_from_ase(atoms)

            with torch.no_grad():
                pred = model(data)

            predRt = scaler.inverse_transform(pred)[0][0]

            compIndices.append(compId)
            predRtDict[compId] = predRt

    # Electron Density Featues
    densityFeatureDict = {}

    results = process_map(calc_Electron_Density, inputDirs, max_workers=nprocs, desc='Electron Density', ascii=' #')
    
    for result in results:
        compId = result[0]
        densityDescriptors = result[1]

        densityFeatureDict[compId] = densityDescriptors


    # Export
    samples = []

    for compId in compIndices:

        features = {'CID': compId, 'PredRT': predRtDict[compId]}
        densityDescriptors = densityFeatureDict[compId]

        for descriptor in densityDescriptors:
            features[descriptor] = densityDescriptors[descriptor]

        samples.append(features)

    samplesDf = pd.DataFrame(samples)
    samplesDf.to_csv(f'{datasetName}_Inference_Input.csv', index=False)







