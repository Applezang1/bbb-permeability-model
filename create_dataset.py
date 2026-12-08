import pandas as pd, argparse
from src.data_processing.dataset_fn import raw_bbb_external_val_data, raw_bbb_test_data, raw_bbb_train_data, convert_to_selfies, remove_train_test_conflicts, curate_bbb_data
from rdkit import Chem, RDLogger
from rdkit.Chem.SaltRemover import SaltRemover
from rdkit.Chem.MolStandardize import rdMolStandardize


# Define arguments to run create_dataset.py 
parser = argparse.ArgumentParser()
parser.add_argument('--train', 
                    action='store_true', 
                    help='Saves SMILES/SELFIES training dataframes into data/processed/')
parser.add_argument('--test', 
                    action='store_true', 
                    help='Saves SMILES/SELFIES testing dataframes into data/processed/')
parser.add_argument('--external_val', 
                    action='store_true', 
                    help='Saves SMILES/SELFIES external validation dataframes into data/processed/')
parser.add_argument('--b3clf_test_input', 
                    action='store_true', 
                    help='Formats the SMILES testing dataframe for input into B3clf and saves into data/benchmark/input/')
parser.add_argument('--b3clf_external_val_input',
                    action='store_true',
                    help='Formats the SMILES external validation dataframe for input into B3clf and saves into data/benchmark/input/')
parser.add_argument('--deep_b3_test_input', 
                    action='store_true', 
                    help='Formats the SMILES testing dataframe for input into Deep-B^3 and saves into data/benchmark/input/')
parser.add_argument('--deep_b3_external_val_input', 
                    action='store_true', 
                    help='Formats the SMILES external validation dataframe for input into Deep-B^3 and saves into data/benchmark/input/')
parser.add_argument('--deepred_bbb_test_input', 
                    action='store_true', 
                    help='Formats the SMILES testing dataframe for input into DeePred-BBB and saves into data/benchmark/input')
parser.add_argument('--deepred_bbb_external_val_input', 
                    action='store_true', 
                    help='Formats the SMILES external validation dataframe for input into DeePred-BBB and saves into data/benchmark/input')
parser.add_argument('--ensemble_bbb_test_input', 
                    action='store_true', 
                    help='Formats the SMILES testing dataframe for input into EnsembleBBB_MACCS and saves into data/benchmark/input')
parser.add_argument('--ensemble_bbb_external_val_input', 
                    action='store_true', 
                    help='Formats the SMILES external validation dataframe for input into EnsembleBBB_MACCS and saves into data/benchmark/input')
parser.add_argument('--conflict_data', 
                    action='store_true', 
                    help='Creates a database of conflicting SMILES and saves into data/')
parser.add_argument('--database_contribution_data', 
                    action='store_true', 
                    help='Creates a database of all duplicate SMILES with database contributions and saves into data/')
args = parser.parse_args()


### Create training dataframe based on argument ###
if args.train:
    # Define raw train, test, and external validation data
    raw_train_dataframe = raw_bbb_train_data()
    raw_test_dataframe = raw_bbb_test_data()
    raw_external_val_dataframe = raw_bbb_external_val_data()

    # Curate train, test, and external validation data 
    train_dataframe = curate_bbb_data(raw_train_dataframe)
    test_dataframe = curate_bbb_data(raw_test_dataframe)
    external_val_dataframe = curate_bbb_data(raw_external_val_dataframe)

    # Remove train test conflicts from test and external validation data
    train_dataframe, test_dataframe = remove_train_test_conflicts(train_dataframe, test_dataframe)
    train_dataframe, external_val_dataframe = remove_train_test_conflicts(train_dataframe, external_val_dataframe)

    # Copy training dataframe to create SELFIES version
    smiles_train_dataframe = train_dataframe.copy()
    selfies_train_dataframe = convert_to_selfies(train_dataframe)

    # Drop unnecessary columns
    smiles_train_dataframe = smiles_train_dataframe[['SMILES', 'labels', 'Source']]
    selfies_train_dataframe = selfies_train_dataframe[['SELFIES', 'labels', 'Source']]

    # Save SMILES and SELFIES training dataframes into data/processed/
    smiles_train_dataframe.to_csv('data/processed/smiles_train_dataframe.csv', index=False)
    selfies_train_dataframe.to_csv('data/processed/selfies_train_dataframe.csv', index=False)


### Create testing dataframe based on argument ### 
if args.test:
    # Define raw train, test, and external validation data
    raw_train_dataframe = raw_bbb_train_data()
    raw_test_dataframe = raw_bbb_test_data()
    raw_external_val_dataframe = raw_bbb_external_val_data()
    
    # Curate train, test, and external validation data 
    train_dataframe = curate_bbb_data(raw_train_dataframe)
    test_dataframe = curate_bbb_data(raw_test_dataframe)
    external_val_dataframe = curate_bbb_data(raw_external_val_dataframe)
    
    # Remove train test conflicts from test and external validation data
    train_dataframe, test_dataframe = remove_train_test_conflicts(train_dataframe, test_dataframe)
    train_dataframe, external_val_dataframe = remove_train_test_conflicts(train_dataframe, external_val_dataframe)

    # Copy testing dataframe to create SELFIES version
    smiles_test_dataframe = test_dataframe.copy()
    selfies_test_dataframe = convert_to_selfies(test_dataframe)

    # Drop unnecessary columns
    smiles_test_dataframe = smiles_test_dataframe[['SMILES', 'labels']]
    selfies_test_dataframe = selfies_test_dataframe[['SELFIES', 'labels']]

    # Save SMILES and SELFIES test dataframes into data/processed/
    smiles_test_dataframe.to_csv('data/processed/smiles_test_dataframe.csv', index=False)
    selfies_test_dataframe.to_csv('data/processed/selfies_test_dataframe.csv', index=False)


### Create external validation dataframe based on argument ### 
if args.external_val:
    # Define raw train, test, and external validation data
    raw_train_dataframe = raw_bbb_train_data()
    raw_test_dataframe = raw_bbb_test_data()
    raw_external_val_dataframe = raw_bbb_external_val_data()
    
    # Curate train, test, and external validation data 
    train_dataframe = curate_bbb_data(raw_train_dataframe)
    test_dataframe = curate_bbb_data(raw_test_dataframe)
    external_val_dataframe = curate_bbb_data(raw_external_val_dataframe)
    
    # Remove train test conflicts from test and external validation data
    train_dataframe, test_dataframe = remove_train_test_conflicts(train_dataframe, test_dataframe)
    train_dataframe, external_val_dataframe = remove_train_test_conflicts(train_dataframe, external_val_dataframe)

    # Remove overlap in test and external validation data from the external validation dataset
    test_dataframe, external_val_dataframe = remove_train_test_conflicts(test_dataframe, external_val_dataframe)

    # Copy external validation dataframe to create SELFIES version
    smiles_external_val_dataframe = external_val_dataframe.copy()
    selfies_external_val_dataframe = convert_to_selfies(external_val_dataframe)

    # Drop unnecessary columns
    smiles_external_val_dataframe = smiles_external_val_dataframe[['SMILES', 'labels']]
    selfies_external_val_dataframe = selfies_external_val_dataframe[['SELFIES', 'labels']]

    # Save SMILES and SELFIES external validation dataframes into data/processed/
    smiles_external_val_dataframe.to_csv('data/processed/smiles_external_val_dataframe.csv', index=False)
    selfies_external_val_dataframe.to_csv('data/processed/selfies_external_val_dataframe.csv', index=False)


### Formats SMILES testing dataframe for input into B3clf based on argument ###
if args.b3clf_test_input:
    # Load SMILES testing dataframe
    test_dataframe = pd.read_csv('data/processed/smiles_test_dataframe.csv')

    ### Format test_dataframe for input into B3clf ###
    # Drop labels column
    test_dataframe = test_dataframe.drop(columns='labels')

    # Make index column containing SMILES strings
    test_dataframe['index'] = test_dataframe['SMILES']

    # Swap 'index' and 'SMILES' column order 
    test_dataframe = test_dataframe[['index', 'SMILES']]

    # Save formatted test_dataframe into data/benchmark/input/
    test_dataframe.to_csv('data/benchmark/input/b3clf_input_titan.csv', index=False, sep='\t')


### Formats SMILES external validation dataframe for input into b3clf based on argument ### 
if args.b3clf_external_val_input:
    # Loads SMILES external validation dataframe
    external_val_dataframe = pd.read_csv('data/processed/smiles_external_val_dataframe.csv')

    ### Formats external_val_dataframe for input into B3clf ### 
    # Drop labels column 
    external_val_dataframe = external_val_dataframe.drop(columns='labels')

    # Make index column containing SMILES strings 
    external_val_dataframe['index'] = external_val_dataframe['SMILES']

    # Swap 'index' and 'SMILES' column order 
    external_val_dataframe = external_val_dataframe[['index', 'SMILES']]

    # Save formatted external_val_dataframe into data/benchmark/input/
    external_val_dataframe.to_csv('data/benchmark/input/b3clf_input_drugbank.csv', index=False, sep='\t')


### Formats SMILES test dataframe for input into Deep-B^3 based on argument ###
if args.deep_b3_test_input:
    # Loads SMILES test dataframe 
    test_dataframe = pd.read_csv('data/processed/smiles_test_dataframe.csv')

    ### Format test_dataframe for input into Deep-B^3 ###
    # Drop labels column
    test_dataframe = test_dataframe.drop(columns='labels')

    # Save formatted test_dataframe into data/benchmark/input/
    test_dataframe.to_csv('data/benchmark/input/deep-b3_input_titan.csv', index=False, header=False)    


### Formats SMILES external validation dataframe for input into Deep-B^3 based on argument ### 
if args.deep_b3_external_val_input:
    # Loads SMILES external validation dataframe 
    external_val_dataframe = pd.read_csv('data/processed/smiles_external_val_dataframe.csv')

    ### Format external_val_dataframe for input into Deep-B^3 ### 
    # Drop labels column 
    external_val_dataframe = external_val_dataframe.drop(columns='labels')

    # Save formatted external_val_dataframe into data/benchmark/input/
    external_val_dataframe.to_csv('data/benchmark/input/deep-b3_input_drugbank.csv', index=False, header=False)


### Formats SMILES test dataframe for input into DeePred-BBB based on argument ### 
if args.deepred_bbb_test_input:
    # Load SMILES test dataframe 
    test_dataframe = pd.read_csv('data/processed/smiles_test_dataframe.csv')

    ### Format test_dataframe for input into DeePred-BBB ###
    # Drop labels column 
    test_dataframe = test_dataframe.drop(columns='labels')

    # Create new 'index' column of SMILES
    test_dataframe['index'] = test_dataframe['SMILES']

    # Save formatted test_dataframe into data/benchmark/input/
    test_dataframe.to_csv('data/benchmark/input/deepred-bbb_input_titan.csv', index=False, header=False, sep='\t')


### Format SMILES external_val dataframe for input into DeePred-BBB based on argument ###
if args.deepred_bbb_external_val_input:
    # Load SMILES external_val dataframe 
    external_val_dataframe = pd.read_csv('data/processed/smiles_external_val_dataframe.csv')

    ### Format external_val dataframe for input into DeePred-BBB ### 
    # Drop labels column
    external_val_dataframe = external_val_dataframe.drop(columns='labels')

    # Create new 'index' column of SMILES
    external_val_dataframe['index'] = external_val_dataframe['SMILES']

    # Save formatted external_val_dataframe into data/benchmark/input/
    external_val_dataframe.to_csv('data/benchmark/input/deepred-bbb_input_drugbank.csv', index=False, header=False, sep='\t')


### Format SMILES test_dataframe for input into EnsembleBBB_MACCS based on argument ### 
if args.ensemble_bbb_test_input:
    # Load SMILES test dataframe 
    test_dataframe = pd.read_csv('data/processed/smiles_test_dataframe.csv')

    ### Format test_dataframe for input into EnsembleBBB_MACCS ### 
    # Drop labels column 
    test_dataframe = test_dataframe.drop(columns='labels')

    # Rename 'SMILES' column to 'Smiles'
    test_dataframe = test_dataframe.rename(columns={'SMILES': 'Smiles'})

    # Save formatted test_dataframe into data/benchmark/input/
    test_dataframe.to_csv('data/benchmark/input/ensemble_bbb_input_titan.csv', index=False)


### Format SMILES external_val_dataframe for input into EnsembleBBB_MACCS based on argument ###
if args.ensemble_bbb_external_val_input: 
    # Load SMILES external_val dataframe
    external_val_dataframe = pd.read_csv('data/processed/smiles_external_val_dataframe.csv')

    ### Format external_val dataframe for input into EnsembleBBB_MACCS ###
    # Drop labels column
    external_val_dataframe = external_val_dataframe.drop(columns='labels')

    # Rename 'SMILES' column to 'Smiles'
    external_val_dataframe = external_val_dataframe.rename(columns={'SMILES': 'Smiles'})

    # Save formatted external_val dataframe into data/benchmark/input/
    external_val_dataframe.to_csv('data/benchmark/input/ensemble_bbb_input_drugbank.csv', index=False)


### Create conflicting SMILES database based on argument ###
if args.conflict_data:
    # Define raw bbb train data 
    raw_train_data = raw_bbb_train_data()

    #### Curate raw BBB train data following curate_bbb_data()'s methodology ####
    # Prevent error messages from invalid SMILES configurations
    RDLogger.DisableLog('rdApp.*')
    
    ### 1. Curate the dataset to remove invalid SMILES ### 
    invalid_SMILES = []
    for smiles in raw_train_data['SMILES']:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None: 
            invalid_SMILES.append(smiles) 

    raw_train_data = raw_train_data[~raw_train_data['SMILES'].isin(invalid_SMILES)]

    ### 2. Canonicalize and maintain isomeric form in SMILES ###
    for index, smiles in enumerate(raw_train_data['SMILES']):
        mol = Chem.MolFromSmiles(smiles)
        canonicalized_smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
        raw_train_data.replace(smiles, canonicalized_smiles, inplace=True)

    # Add a new column in BBB_data for the mol object
    mol_list = []
    for smiles in raw_train_data['SMILES']:
        mol_list.append(Chem.MolFromSmiles(smiles))
    raw_train_data['Mol'] = mol_list

    ### 3. Check for salts and solvents in SMILES ### 
    remover = SaltRemover()
    for index in raw_train_data.index:
        mol = raw_train_data.at[index, 'Mol']
        stripped_mol, deleted_fragment = remover.StripMolWithDeleted(mol) 
        if deleted_fragment:
            stripped_smiles = Chem.MolToSmiles(stripped_mol, isomericSmiles=True)
            raw_train_data.at[index, 'SMILES'] = stripped_smiles
            raw_train_data.at[index, 'Mol'] = stripped_mol
    
    ### 4. Check for a charge for each SMILES ###
    uncharger = rdMolStandardize.Uncharger() 
    for index in raw_train_data.index:
        mol = raw_train_data.at[index, 'Mol']
        charge = Chem.GetFormalCharge(mol)
        if charge != 0:
            neutral_mol = uncharger.uncharge(mol)
            neutral_smiles = Chem.MolToSmiles(neutral_mol, isomericSmiles=True)
            raw_train_data.at[index, 'SMILES'] = neutral_smiles
            raw_train_data.at[index, 'Mol'] = neutral_mol
    
    ### 5. Check for explicit Hs for each SMILES ### 
    for index in raw_train_data.index:
        mol = raw_train_data.at[index, 'Mol']
        for atom in mol.GetAtoms(): 
            if atom.GetAtomicNum() == 1:
                inexplicit_Hs_mol = Chem.RemoveHs(mol)
                inexplicit_Hs_smiles = Chem.MolToSmiles(inexplicit_Hs_mol, isomericSmiles=True)
                raw_train_data.at[index, 'Mol'] = inexplicit_Hs_mol
                raw_train_data.at[index, 'SMILES'] = inexplicit_Hs_smiles
                break
    
    ### 6. Check for duplicate fragments for each SMILES ### 
    for index in raw_train_data.index:
        smiles = raw_train_data.at[index, 'SMILES']
        fragments = smiles.split('.')
        unique_fragments = list(set(fragments))
        if len(unique_fragments) != len(fragments):
            clean_smiles = ".".join(unique_fragments)
            clean_mol = Chem.MolFromSmiles(clean_smiles) 
            raw_train_data.at[index, 'SMILES'] = clean_smiles
            raw_train_data.at[index, 'Mol'] = clean_mol

    
    ### Create conflicting SMILES database ###
    # Create a dataset of nonunique SMILES
    SMILES_count = raw_train_data['SMILES'].value_counts()
    nonunique_SMILES = SMILES_count[SMILES_count > 1]

    # Define a list of all nonunique SMILES
    nonunique_SMILES_list = list(nonunique_SMILES.index)

    # Define a final list to store all nonunique SMILES with conflicting BBclass values
    curated_nonunique_SMILES_list = []

    # Loop through each nonunique SMILES to find SMILES with conflicting BBclass values
    for index in range(len(nonunique_SMILES_list)):
        num_classes = raw_train_data.loc[raw_train_data['SMILES'] == nonunique_SMILES_list[index]
                        ,'labels'].nunique()
        if num_classes > 1:
            curated_nonunique_SMILES_list.append(nonunique_SMILES_list[index])

    # Filter the data only include conflicting SMILES
    conflict_data = raw_train_data[raw_train_data['SMILES'].isin(curated_nonunique_SMILES_list)].copy()

    # Drop unnecessary columns 
    conflict_data = conflict_data.drop(columns='Mol')

    # Save conflicting SMILES database into data/
    conflict_data.to_csv('data/conflicting_smiles_data.csv', index=False)


### Create duplicate SMILES database based on argument ###
if args.database_contribution_data:
    # Define raw bbb train data 
    raw_train_data = raw_bbb_train_data()

    #### Curate raw BBB train data following curate_bbb_data()'s methodology ####
    # Prevent error messages from invalid SMILES configurations
    RDLogger.DisableLog('rdApp.*')
    
    ### 1. Curate the dataset to remove invalid SMILES ### 
    invalid_SMILES = []
    for smiles in raw_train_data['SMILES']:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None: 
            invalid_SMILES.append(smiles) 

    raw_train_data = raw_train_data[~raw_train_data['SMILES'].isin(invalid_SMILES)]

    ### 2. Canonicalize and maintain isomeric form in SMILES ###
    for index, smiles in enumerate(raw_train_data['SMILES']):
        mol = Chem.MolFromSmiles(smiles)
        canonicalized_smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
        raw_train_data.replace(smiles, canonicalized_smiles, inplace=True)

    # Add a new column in BBB_data for the mol object
    mol_list = []
    for smiles in raw_train_data['SMILES']:
        mol_list.append(Chem.MolFromSmiles(smiles))
    raw_train_data['Mol'] = mol_list

    ### 3. Check for salts and solvents in SMILES ### 
    remover = SaltRemover()
    for index in raw_train_data.index:
        mol = raw_train_data.at[index, 'Mol']
        stripped_mol, deleted_fragment = remover.StripMolWithDeleted(mol) 
        if deleted_fragment:
            stripped_smiles = Chem.MolToSmiles(stripped_mol, isomericSmiles=True)
            raw_train_data.at[index, 'SMILES'] = stripped_smiles
            raw_train_data.at[index, 'Mol'] = stripped_mol
    
    ### 4. Check for a charge for each SMILES ###
    uncharger = rdMolStandardize.Uncharger() 
    for index in raw_train_data.index:
        mol = raw_train_data.at[index, 'Mol']
        charge = Chem.GetFormalCharge(mol)
        if charge != 0:
            neutral_mol = uncharger.uncharge(mol)
            neutral_smiles = Chem.MolToSmiles(neutral_mol, isomericSmiles=True)
            raw_train_data.at[index, 'SMILES'] = neutral_smiles
            raw_train_data.at[index, 'Mol'] = neutral_mol
    
    ### 5. Check for explicit Hs for each SMILES ### 
    for index in raw_train_data.index:
        mol = raw_train_data.at[index, 'Mol']
        for atom in mol.GetAtoms(): 
            if atom.GetAtomicNum() == 1:
                inexplicit_Hs_mol = Chem.RemoveHs(mol)
                inexplicit_Hs_smiles = Chem.MolToSmiles(inexplicit_Hs_mol, isomericSmiles=True)
                raw_train_data.at[index, 'Mol'] = inexplicit_Hs_mol
                raw_train_data.at[index, 'SMILES'] = inexplicit_Hs_smiles
                break
    
    ### 6. Check for duplicate fragments for each SMILES ### 
    for index in raw_train_data.index:
        smiles = raw_train_data.at[index, 'SMILES']
        fragments = smiles.split('.')
        unique_fragments = list(set(fragments))
        if len(unique_fragments) != len(fragments):
            clean_smiles = ".".join(unique_fragments)
            clean_mol = Chem.MolFromSmiles(clean_smiles) 
            raw_train_data.at[index, 'SMILES'] = clean_smiles
            raw_train_data.at[index, 'Mol'] = clean_mol

    ### 7 Curate the dataset to remove conflicting duplicate SMILES ###
    # Create a dataset of nonunique SMILES
    SMILES_count = raw_train_data['SMILES'].value_counts()
    nonunique_SMILES = SMILES_count[SMILES_count > 1]

    # Define a list of all nonunique SMILES
    nonunique_SMILES_list = list(nonunique_SMILES.index)

    # Define a final list to store all nonunique SMILES with conflicting BBclass values
    curated_nonunique_SMILES_list = []

    # Loop through each nonunique SMILES to find SMILES with conflicting BBclass values
    for index in range(len(nonunique_SMILES_list)):
        num_classes = raw_train_data.loc[raw_train_data['SMILES'] == nonunique_SMILES_list[index]
                        ,'labels'].nunique()
        if num_classes > 1:
            curated_nonunique_SMILES_list.append(nonunique_SMILES_list[index])

    # Filter the data to not include final curated nonunique SMILES
    raw_train_data = raw_train_data[~raw_train_data['SMILES'].isin(curated_nonunique_SMILES_list)].copy()

    
    ### Create duplicate SMILES database ###
    # Drop unnecessary column 
    raw_train_data = raw_train_data.drop(columns='Mol')

    # Filter train_data to only keep duplicate SMILES
    duplicate_train_data = raw_train_data[raw_train_data.duplicated(subset=['SMILES'], keep=False)]

    # Save duplicate SMILES database to data/
    duplicate_train_data.to_csv('data/database_contribution_data.csv', index=False)