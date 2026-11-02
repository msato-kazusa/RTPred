import argparse
import datetime
import glob
import numpy as np
import os
import pickle
import psutil
import random
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, MolStandardize
import shutil
import subprocess
import sys

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('optDir')

    args = parser.parse_args() 

    orcaPath = subprocess.run(['which', 'orca'], capture_output=True, text=True).stdout
    orcaPath = orcaPath.strip()
    print('ORCA Abs Path: ' + orcaPath)

    now = datetime.datetime.now()


    rootPath = os.getcwd()

    scriptPath = __file__
    scriptDir = os.sep.join(scriptPath.split(os.sep)[:-1])

    nprocs = psutil.cpu_count(logical=False)

    # 分子の前処理用インスタンス
    normalizer = MolStandardize.rdMolStandardize.Normalizer()
    lfc = MolStandardize.rdMolStandardize.LargestFragmentChooser()
    uc = MolStandardize.rdMolStandardize.Uncharger()

    # 初期構造の拘束
    with open(scriptDir + os.sep + '..' + os.sep + 'conf' + os.sep + 'Constrains.pkl', 'rb') as f:
        constrains = pickle.load(f)

    #
    # Manual Optimization
    #
    os.chdir(rootPath + os.sep + args.optDir)

    smilesPath = glob.glob('*.smiles')[0]
    with open(smilesPath, 'r') as f:
        smiles = f.read().strip()

    

    '''
    # 分子の前処理
    print(Chem.MolToSmiles(mol))

    mol = Chem.RemoveHs(mol)
    mol = lfc.choose(mol)
    mol = uc.uncharge(mol)

    target = Chem.MolFromSmiles('C(=O)[O-]')
    replace = Chem.MolFromSmarts('C(=O)O')
    mol = AllChem.ReplaceSubstructs(mol, target, replace)[0]

    smiles = Chem.MolToSmiles(mol)

    with open(cpd_name + '.smiles', 'w') as f:
        f.write(smiles)

    if args.pH:
        
        smiles = subprocess.run(['obabel',
                                    '-ismi', cpd_name + '.smiles',
                                    '-osmi',
                                    '-p', str(args.pH),],
                                    capture_output=True,
                                    text=True).stdout
        smiles = smiles.strip()

        with open(cpd_name + '.smiles', 'w') as f:
            f.write(smiles)

    '''


    mol = Chem.MolFromSmiles(smiles)
    mol = Chem.AddHs(mol)

    # Descriptors
    charge = AllChem.GetFormalCharge(mol)
    valence = int(Descriptors.NumValenceElectrons(mol))
    radical = int(Descriptors.NumRadicalElectrons(mol))

    print('Exact Mass: ' + '{:.4f}'.format(Descriptors.ExactMolWt(mol)))
    print('Charge: ' + str(charge))
    print('Valence Electrons: ' + '{:.4f}'.format(valence))
    print('Radical Electrons: ' + '{:.4f}'.format(radical))

    '''
    # RDKit
    # Generation of Initial Structure
    try:
        print('\nGenerating 3D Coordinate...')

        # 拘束が必要な分子かどうかを判別
        constrainIdx = -1
        for idx, constrain in enumerate(constrains):  # Constrainが分子量の大きい順に並んでいるので、大きな拘束構造から探索
            if mol.HasSubstructMatch(constrain, useChirality=True):
                constrainIdx = idx
                break

        # 最安定構造のXYZの生成
        params = AllChem.ETKDGv3()
        params.useRandomCoords = True

        numConfs = 100
        
        ## 拘束が必要な場合 要並列化?
        if constrainIdx > 0:
            print('Constrained {}'.format(constrainIdx))

            xyz = ''
            lowestEnergy = float('inf')

            prop = AllChem.MMFFGetMoleculeProperties(mol)

            for i in range(numConfs):
                try:
                    AllChem.ConstrainedEmbed(mol, constrains[constrainIdx], params, randomseed=random.randint(0, 65536))

                    mmff = AllChem.MMFFGetMoleculeForceField(mol, prop, confId=0)
                    mmff.Minimize()
                    energy = mmff.CalcEnergy()

                    if energy < lowestEnergy:
                        xyz = Chem.MolToXYZBlock(mol, confId=0)
                        lowestEnergy = energy

                except Exception:
                    continue
            
        ## 拘束なしの場合
        else:
            conf_indices = AllChem.EmbedMultipleConfs(mol,
                                                        numConfs=numConfs, 
                                                        useRandomCoords=True, 
                                                        numThreads=nprocs)
            
            maxIters = 2000
            while True:
                mmffRes = AllChem.MMFFOptimizeMoleculeConfs(mol, 
                                                            maxIters=maxIters,
                                                            numThreads=nprocs)

                lowestConfId = -1
                lowestEnergy = float('inf')
                for idx, conf_index in enumerate(conf_indices):

                    if mmffRes[idx][0] == 0 and mmffRes[idx][1] < lowestEnergy:
                        lowestEnergy = mmffRes[idx][1]
                        lowestConfId = conf_index

                if lowestConfId != -1:
                    break

                else:
                    maxIters += 100

            xyz = Chem.MolToXYZBlock(mol, confId=lowestConfId)

        print('Done')

        with open('initial.xyz', 'w') as f:
            f.write(xyz)

    except Exception as e:
        print(e)
        os.chdir(rootPath)
        shutil.rmtree(cpd_id)

        restartSmiles.write('!' + entry)
        restartSmiles.write('\n')

        print('Failed')

        continue
    '''

    # Optimization & Frequency Analysis with ORCA(XTB2)
    print('\nXTB Optimization Started...')

    with open('xtbopt.out', 'wb') as f:
        subprocess.run(['xtb', '--input', scriptDir + os.sep + '..' + os.sep + 'conf' + os.sep + 'opt.inp',  
                        'initial.xyz',
                        '--opt',
                        '--chrg', str(charge),
                        '--uhf', str(radical),
                        '--parallel', str(nprocs)],
                        stdout=f, stderr=subprocess.DEVNULL)
        
    # Optimizationの過程ではCenter of Massに揃えられないため別途Frequencyを実行 (cmaオプション付き)
    with open('xtbopt.out', 'ab') as f:
        subprocess.run(['xtb',
                        'xtbopt.xyz',
                        '--hess',
                        '--chrg', str(charge),
                        '--uhf', str(radical),
                        '--parallel', str(nprocs)],
                        stdout=f, stderr=subprocess.DEVNULL)
        

    if os.path.exists('xtbhess.xyz'):
        print('  Imaginary Vibration was Found.')
        print('  Restart Optimization...')

        with open('xtbopt.out', 'wb') as f:
            subprocess.run(['xtb', '--input', scriptDir + os.sep + '..' + os.sep + 'conf' + os.sep + 'opt.inp',  
                            'xtbhess.xyz',
                            '--opt',
                            '--chrg', str(charge),
                            '--uhf', str(radical),
                            '--parallel', str(nprocs)],
                            stdout=f, stderr=subprocess.DEVNULL)
        
        # Optimizationの過程ではCenter of Massに揃えられないため別途Frequencyを実行 (cmaオプション付き)
        with open('xtbopt.out', 'ab') as f:
            subprocess.run(['xtb',
                            'xtbopt.xyz',
                            '--hess',
                            '--chrg', str(charge),
                            '--uhf', str(radical),
                            '--parallel', str(nprocs)],
                            stdout=f, stderr=subprocess.DEVNULL)
        
    #input()
    
    # Check Optimization
    isOptimized = True
    if os.path.exists('vibspectrum'):

        for line in open('vibspectrum', 'r'):
            if line.startswith('$') or line.startswith('#'):
                pass
            else:
                values = line.strip().split()

                freq = float(values[2])

                if freq < 0:
                    isOptimized = False
    else:
        isOptimized = False


    if isOptimized:

        print('Optimization Finished!')

        # Clean Up
        keepExtensions = ['smiles']
        keepFiles = ['xtbopt.xyz']

        files = glob.glob('*', include_hidden=True)

        for file in files:
            if file.split('.')[-1] in keepExtensions:
                pass
            elif os.path.basename(file) in keepFiles:
                pass
            else:
                os.remove(file)
        

        os.chdir(rootPath)

    else:
        print('\nOptimization Failed...')
        
        # Delete Failed Files (exclude initial.xyz & *.smiles)

        files = glob.glob('*', include_hidden=True)
        for file in files:
            if os.path.basename(file) == 'initial.xyz':
                pass
            elif file.split('.')[-1] == 'smiles':
                pass
            else:
                os.remove(file)

        os.chdir(rootPath)

