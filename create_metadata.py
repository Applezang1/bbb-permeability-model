from src.data_processing.dataset_fn import curate_bbb_data, remove_train_test_conflicts
import pandas as pd, numpy as np, pubchempy as pcp
from tqdm import tqdm
import time


### Define raw training datasets ###
light_bbb_dataset = pd.read_csv('data/raw/LightBBB.csv', 
                                usecols=['SMILES', 'logBB', 'labels'])

deepred_dataset = pd.read_csv('data/raw/DeePred.csv', 
                              usecols=['SMILES', 'labels'])

molecule_net_dataset = pd.read_csv('data/raw/MoleculeNet.csv', 
                                   usecols=['SMILES', 'labels'])

b3db_dataset = pd.read_csv('data/raw/B3DB.tsv',
                           usecols=['compound_name', 'IUPAC_name', 'SMILES', 'logBB'], 
                           sep='\t')

# Filter the logBB column of the B3DB dataset to return class labels 
dropped_indices = []
b3db_bbb_class = []
for index in range(len(b3db_dataset['logBB'])):
    if b3db_dataset['logBB'][index] > 0.3: 
        bbb_class = 1
        b3db_bbb_class.append(bbb_class)
    elif b3db_dataset['logBB'][index] < -1: 
        bbb_class = 0
        b3db_bbb_class.append(bbb_class)
    else: 
        dropped_indices.append(index)

b3db_dataset = b3db_dataset.drop(index=dropped_indices).copy()
b3db_dataset['labels'] = b3db_bbb_class

# Define columns representing dataset source
# LightBBB dataset
light_bbb_dataset['LightBBB'] = 1
light_bbb_dataset['DeePred-BBB'] = 0 
light_bbb_dataset['MoleculeNet'] = 0
light_bbb_dataset['B3DB'] = 0    

# DeePred-BBB dataset
deepred_dataset['LightBBB'] = 0
deepred_dataset['DeePred-BBB'] = 1
deepred_dataset['MoleculeNet'] = 0
deepred_dataset['B3DB'] = 0 

# MoleculeNet dataset
molecule_net_dataset['LightBBB'] = 0 
molecule_net_dataset['DeePred-BBB'] = 0
molecule_net_dataset['MoleculeNet'] = 1
molecule_net_dataset['B3DB'] = 0

# B3DB dataset
b3db_dataset['LightBBB'] = 0
b3db_dataset['DeePred-BBB'] = 0
b3db_dataset['MoleculeNet'] = 0
b3db_dataset['B3DB'] = 1

# Assign columns to databases missing 'compound_name', 'IUPAC_name', 'SMILES', 'logBB', or 'labels' and add NaN to column value
# MoleculeNet dataset
molecule_net_dataset['compound_name'] = np.nan
molecule_net_dataset['IUPAC_name'] = np.nan
molecule_net_dataset['logBB'] = np.nan

# DeePred-BBB dataset
deepred_dataset['compound_name'] = np.nan
deepred_dataset['IUPAC_name'] = np.nan
deepred_dataset['logBB'] = np.nan

# LightBBB dataset
light_bbb_dataset['compound_name'] = np.nan
light_bbb_dataset['IUPAC_name'] = np.nan

# Concatenate training dataset sources
raw_train_dataset = pd.concat([light_bbb_dataset, deepred_dataset, molecule_net_dataset, b3db_dataset], 
                               ignore_index=True)

# Assign additional columns for representing TITAN-BBB and DrugBank source, reported SMILES, and whether database is used for train/test
raw_train_dataset['Reported SMILES'] = raw_train_dataset['SMILES'].copy()
raw_train_dataset['TITAN-BBB'] = 0
raw_train_dataset['DrugBank'] = 0
raw_train_dataset['Train'] = 1
raw_train_dataset['Test'] = 0


### Define raw testing dataset ###
raw_test_dataset = pd.read_csv('data/raw/TITAN-BBB.csv', 
                               usecols=['SMILES', 'labels'])

# Assign additional columns to raw_test_dataset to match all columns present in raw_train_dataset
raw_test_dataset['LightBBB'] = 0
raw_test_dataset['DeePred-BBB'] = 0
raw_test_dataset['MoleculeNet'] = 0
raw_test_dataset['B3DB'] = 0
raw_test_dataset['Reported SMILES'] = raw_test_dataset['SMILES'].copy()
raw_test_dataset['TITAN-BBB'] = 1
raw_test_dataset['DrugBank'] = 0
raw_test_dataset['logBB'] = np.nan
raw_test_dataset['Train'] = 0
raw_test_dataset['Test'] = 1
raw_test_dataset['compound_name'] = np.nan
raw_test_dataset['IUPAC_name'] = np.nan


### Define raw external validation dataset ###
raw_external_val_dataset = pd.read_csv('data/raw/DrugBank.tsv',
                                       usecols=['compound_name', 'IUPAC_name', 'SMILES', 'logBB', 'labels'],
                                       sep='\t')

# Convert BBB permeability label to numerical label
for index in raw_external_val_dataset.index:
    if raw_external_val_dataset['labels'][index] == 'BBB+':
        raw_external_val_dataset.at[index, 'labels'] = '1'
    elif raw_external_val_dataset['labels'][index] == 'BBB-':
        raw_external_val_dataset.at[index, 'labels'] = '0'

# Convert string dtype to int
raw_external_val_dataset['labels'] = raw_external_val_dataset['labels'].astype(int)

# Assign additional columns to raw_external_val_dataset to match all columns present in raw_train_dataset
raw_external_val_dataset['LightBBB'] = 0
raw_external_val_dataset['DeePred-BBB'] = 0
raw_external_val_dataset['MoleculeNet'] = 0
raw_external_val_dataset['B3DB'] = 0
raw_external_val_dataset['Reported SMILES'] = raw_external_val_dataset['SMILES'].copy()
raw_external_val_dataset['TITAN-BBB'] = 0
raw_external_val_dataset['DrugBank'] = 1
raw_external_val_dataset['Test'] = 1
raw_external_val_dataset['Train'] = 0


### Curate training, testing, and external validation data
train_dataset = curate_bbb_data(raw_train_dataset)
test_dataset = curate_bbb_data(raw_test_dataset)
external_val_dataset = curate_bbb_data(raw_external_val_dataset)

# Remove train test conflicts and duplicates from testing and external validation dataset
train_dataset, test_dataset = remove_train_test_conflicts(train_dataset, test_dataset)
train_dataset, external_val_dataset = remove_train_test_conflicts(train_dataset, external_val_dataset)

# Concatenate train, test, and external validation datasets 
concat_dataset = pd.concat([train_dataset, test_dataset, external_val_dataset], 
                           ignore_index=True)
concat_dataset.rename(columns={'SMILES': 'Canonicalized SMILES'}, inplace=True)
concat_dataset['PubChemID'] = np.nan


### Calculate and input PubChemID, compound name, and IUPAC name wherever needed
# Loop through each canonicalized SMILES in concat dataset
for idx, smiles in enumerate(tqdm(concat_dataset['Canonicalized SMILES'])):
    try:
        # Access PubChem to obtain PubChemID, IUPAC_name, or compound_name is empty
        props = pcp.get_properties(['Title', 'IUPACName'], smiles, namespace="smiles")
        
        # Append PubChemID to current row if empty
        if (pd.isna(concat_dataset['PubChemID'][idx])):
            cid = props[0].get('CID') or np.nan 
            concat_dataset.at[idx, 'PubChemID'] = cid

        # Append IUPAC name to current row if empty 
        if (pd.isna(concat_dataset['IUPAC_name'][idx])):
            iupac_name = props[0].get('IUPACName') or np.nan
            concat_dataset.at[idx, 'IUPAC_name'] = iupac_name

        # Append compound name to current row if empty 
        if (pd.isna(concat_dataset['compound_name'][idx])):
            compound_name = props[0].get('Title') or np.nan
            concat_dataset.at[idx, 'compound_name'] = compound_name

        # Wait 0.25 seconds before moving to the next calculation to avoid PubChem HTTP Error 502 Bad Gateway
        time.sleep(0.25)

    # Assign PubChemID, IUPAC name, or compound name to np.nan if unable to retrieve them
    except (pcp.PubChemHTTPError, Exception):
        # Wait 0.25 seconds before moving to the next calculation to avoid future PubChem HTTP Error 502 Bad Gateway
        time.sleep(0.25)
        continue

# Save metadata to data/metadata.csv
concat_dataset.to_csv('data/metadata.csv', index=False)




