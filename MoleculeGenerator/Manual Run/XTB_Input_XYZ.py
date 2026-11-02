import argparse
import os
import pickle
import psutil
import random
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, MolStandardize
import shutil
import subprocess

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('smilesFile')
    parser.add_argument('--pH', type=float)

    args = parser.parse_args() 

    rootPath = os.getcwd()

    scriptPath = __file__
    scriptDir = os.sep.join(scriptPath.split(os.sep)[:-1])

    nprocs = psutil.cpu_count(logical=False)

    normalizer = MolStandardize.rdMolStandardize.Normalizer()
    lfc = MolStandardize.rdMolStandardize.LargestFragmentChooser()
    uc = MolStandardize.rdMolStandardize.Uncharger()

    with open(scriptDir + os.sep + '..' + os.sep + 'conf' + os.sep + 'Constrains.pkl', 'rb') as f:
        constrains = pickle.load(f)
    
    inFile = args.smilesFile
    with open(inFile, 'r') as f:
        entries = f.read().strip().split('\n')

    
    for entry in entries:

        if entry.startswith('#'):
            pass
        
        else:

            values = entry.split('\t')

            cpd_id = values[0]

            if entry.startswith('!'):
                cpd_id = cpd_id[1:]

            cpd_name = values[1]
            mol = Chem.MolFromSmiles(values[2])

            if os.path.exists(cpd_id):
                shutil.rmtree(cpd_id)
                os.mkdir(cpd_id)

            else:
                os.mkdir(cpd_id)

            os.chdir(rootPath + os.sep + cpd_id)

            print('\n>' + cpd_id + ': ' + cpd_name)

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


            mol = Chem.MolFromSmiles(smiles)
            mol = Chem.AddHs(mol)

            charge = AllChem.GetFormalCharge(mol)
            valence = int(Descriptors.NumValenceElectrons(mol))
            radical = int(Descriptors.NumRadicalElectrons(mol))

            print('Exact Mass: ' + '{:.4f}'.format(Descriptors.ExactMolWt(mol)))
            print('Charge: ' + str(charge))
            print('Valence Electrons: ' + '{:.4f}'.format(valence))
            print('Radical Electrons: ' + '{:.4f}'.format(radical))


            # RDKit
            # Generation of Initial Structure
            try:
                print('\nGenerating 3D Coordinate...')

                constrainIdx = -1
                for idx, constrain in enumerate(constrains):
                    if mol.HasSubstructMatch(constrain, useChirality=True):
                        constrainIdx = idx
                        break

                params = AllChem.ETKDGv3()
                params.useRandomCoords = True
                params.numThreads = nprocs
                params.timeout = 180

                if entry.startswith('!'):
                    params.enforceChirality = False

                numConfs = 100
                
                if constrainIdx > 0:
                    print('Constrained {}'.format(constrainIdx))

                    xyz = ''
                    lowestEnergy = float('inf')

                    prop = AllChem.UFFGetMoleculeProperties(mol)

                    for i in range(numConfs):
                        try:
                            AllChem.ConstrainedEmbed(mol, constrains[constrainIdx], params, randomseed=random.randint(0, 65536))

                            uff = AllChem.UFFGetMoleculeForceField(mol, prop, confId=0)
                            uff.Minimize()
                            energy = uff.CalcEnergy()

                            if energy < lowestEnergy:
                                xyz = Chem.MolToXYZBlock(mol, confId=0)
                                lowestEnergy = energy

                        except Exception:
                            continue
                    
                else:
                    conf_indices = AllChem.EmbedMultipleConfs(mol,
                                                                numConfs=numConfs, 
                                                                params=params)
                    
                    maxIters = 2000
                    while True:
                        uffRes = AllChem.UFFOptimizeMoleculeConfs(mol, 
                                                                    maxIters=maxIters,
                                                                    numThreads=nprocs)

                        lowestConfId = -1
                        lowestEnergy = float('inf')
                        for idx, conf_index in enumerate(conf_indices):

                            if uffRes[idx][0] == 0 and uffRes[idx][1] < lowestEnergy:
                                lowestEnergy = uffRes[idx][1]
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

                print('Input Generation Failed {cpd_id}')

                continue

            finally:
                os.chdir(rootPath)
