import argparse
import os
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, MolStandardize
import subprocess


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('smilesFile')
    parser.add_argument('--pH', type=float) 

    args = parser.parse_args() 

    normalizer = MolStandardize.rdMolStandardize.Normalizer()
    lfc = MolStandardize.rdMolStandardize.LargestFragmentChooser()
    uc = MolStandardize.rdMolStandardize.Uncharger()

    inFile = args.smilesFile
    with open(inFile, 'r') as f:
        entries = f.read().strip().split('\n')

    with open(os.path.basename(inFile).replace('.smiles', '_Checked.smiles'), 'w') as checkedSmiles:
        for entry in entries:

            if entry.startswith('#'):
                pass
            
            else:

                values = entry.split('\t')

                cpd_id = values[0]
                cpd_name = values[1]
                mol = Chem.MolFromSmiles(values[2])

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

                os.remove(cpd_name + '.smiles')                

                try:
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

                    checkedSmiles.write(entry + '\n')

                except Exception:
                    checkedSmiles.write('#' + entry + '\n')
