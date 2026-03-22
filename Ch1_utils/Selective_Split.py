# %%
import pandas as pd
import numpy as np
import plotly.graph_objects as go

# %% [markdown]
# # Interpolation Set Choice Algorithm   
# Choosing the interpolation set is not a trivial split from the training data.  
# The interpolation test set is the set whose all elements ID1 are ID1 in the training set, all the ID2 are ID2 in the training set but there is no observation for ID1 x ID2 in the training set
# 
# Thus there are 3 conditions that need to be verified while doing this type of split:
# - Each ID1 in the test set must also be present in the ID1 of the training set
# - Each ID2 in the test set must also be present in the ID2 of the training set
# - No ID1 x ID2 interaction must be observed in the training set
# 
# The complexity of this split arise from the fact that when selecting rows to put in the testing set you have to verify that the remaining training set is not losing any ID1 and ID2, but it should only lose the information regarding the interaction ID1xID2.  
# 
# The algorithm I present now will make sure that all the rows selected do not cause a loss of information in the ID1 or ID2 column of the training dataset.  
# 
# *** 
# 
# Imagine we have a training dataframe of observations of interactions of 2 elements in a long format 
# 
# | ID1 | ID2 | val |
# |-----|-----|-----|
# | A   | X   | ... |
# | A   | Y   | ... |
# | B   | X   | ... |
# | B   | Y   | ... |
# | B   | Z   | ... |
# | B   | Z   | ... |
# 
# If we were to randomly pick rows, there is the possibility of losing information either IDs, for example if we move the 5th and 6th rows (B,Z) and (B,Z), in the test set, than the training set would have no information on the ID2=Z anymore because they are the only rowx with that ID2.   
# 
# We need to first transform the table in a cross format, we use `pd.crosstab()` for this. We obtain the following adjacency matrix, where the numbers are the times that the pair (ID1,ID2) is found in the dataset.  
# 
# |   | A | B |
# |---|---|---|
# | X | 1 | 1 |
# | Y | 1 | 1 |
# | Z | 0 | 2 |
# 
# 
# We then calculate the sum and the maximum over rows and columns  
# 
# |        | A | B | sumrow | maxrow |
# |--------|---|---|--------|--------|
# | X      | 1 | 1 | 2      | 1      |
# | Y      | 1 | 1 | 2      | 1      |
# | Z      | 0 | 2 | 2      | 2      |
# | sumcol | 2 | 4 |        |        |
# | maxcol | 1 | 2 |        |        |
# 
# We are trying to sample one of these interaction, and move it to the test set and remove it from the training set. That means that we want a pair whose value we can set to 0 and still have all the columns and rows sum to a value greater than 0.  
# This means that the interactions that cannot be taken out of the dataframe are the ones that have max=sum because if we were to set number of times that interaction is present in the training set to 0 then the sum of the column or row for that interaction would go to 0 and that is not allowed because of the initial conditions.   
# Iterating the following steps will make sure that we do not lose information on either of the IDs.  
# 
# 1. Drop the columns and rows that have Max=Sum  
# 
# |        | A | B |
# |--------|---|---|
# | X      | 1 | 1 |
# | Y      | 1 | 1 | 
# 
# 2. Sample a random row  
# 
# |        | A | B |
# |--------|---|---|
# | X      | 1 | 1 |
# 
# 3. from this row, sample a random column whose value is not 0  
# 
# |        | A |
# |--------|---|
# | X      | 1 |
# 
# 4. Save the (row, col) coordinates
# `(row, col) = (X, A)`
# 
# 5. Set the (row, col) value to 0   
# 
# |        | A | B |
# |--------|---|---|
# | X      | 0 | 1 |
# | Y      | 1 | 1 |
#  
# 6. Recalculate the sums  
# 
# |        | A | B | sumrow | maxrow |
# |--------|---|---|--------|--------|
# | X      | 0 | 1 | 1      | 1      |
# | Y      | 1 | 1 | 2      | 1      |
# | sumcol | 1 | 2 |        |        |
# | maxcol | 1 | 1 |        |        |
# 
# Finally iterate as many times you want (and can) to get a full list of interactions that can be removed from the training set without losing information on either of the IDs. 

# %%
### Functions to create a training dataset for the interpolation test
def long_df_to_cleaned_cross(long_df):
    '''
        This function take a train dataframe in a long format and outputs the same datasets but without the rows and columns that cannot be sampled 
        to make a test set for interpolation
    '''

    cross_pairs = pd.crosstab(long_df['CAS'], long_df['TaxID'])

    ## if the sum and the max in the matrix are the same then that pair cannot be sampled out of the train otherwise no training info remains for the chem/species
    row_sum = cross_pairs.sum(axis=1)
    row_max = cross_pairs.max(axis=1)
    col_sum = cross_pairs.sum(axis=0)
    col_max = cross_pairs.max(axis=0)
    
    cross_pairs = cross_pairs.loc[row_sum != row_max, col_sum != col_max]

    cross_pairs = cross_pairs.loc[(cross_pairs.sum(axis=1) != 0), (cross_pairs.sum(axis=0) != 0)]

    return cross_pairs

def cross_df_to_long(cross_df):
    long_df = cross_df.stack()
    return long_df[long_df>0].reset_index()


def sample_1_observation(cross_df):
    obs = cross_df.sample(1).T
    row = obs.columns[0]
    obs = obs[row]
    obs = obs[obs>0].sample(1)
    col = obs.index[0]
    return (row,col)

def zero_observation(cross_df, row, col):
    df = cross_df.copy()
    df.loc[row, col] = 0
    return df

def interpolation_split(C_tr_S_tr, max_size=30):    
    tdf = C_tr_S_tr.copy()    
    list_of_coords = []

    ##initialize the first cross df
    cross_df = long_df_to_cleaned_cross(tdf)

    for _ in range(max_size):
        row, col = sample_1_observation(cross_df)
        list_of_coords.append((row,col))
        cross_df = zero_observation(cross_df, row, col)
        long_df = cross_df_to_long(cross_df)
        cross_df = long_df_to_cleaned_cross(long_df)
        
        ### check if it's still possible to sample out of the remaining cross_df
        if len(cross_df) == 0:
            break
    
    interp_pairs = pd.DataFrame(list_of_coords).rename(columns={0:'CAS',1:'TaxID'})
    
    CS_test = pd.merge(C_tr_S_tr.reset_index(), interp_pairs, on=['CAS','TaxID'], how='inner').set_index('index')
    CS_test.index.name = None
    CS_train = C_tr_S_tr.drop(index=CS_test.index)
    return CS_train, CS_test

def define_set(cas, tax, cas_train_set, tax_train_set):    
    is_cas_train = cas in cas_train_set
    is_tax_train = tax in tax_train_set
    
    if is_cas_train and is_tax_train: 
        return 'C_tr_S_tr'
    elif is_cas_train and not is_tax_train: 
        return 'C_tr_S_te'
    elif not is_cas_train and is_tax_train: 
        return 'C_te_S_tr'
    elif not is_cas_train and not is_tax_train: 
        return 'C_te_S_te'
    else:
        return 'Unknown'
# %% 
### These are the 2 final function that can be used in other scripts to calculate test sets
def check_df_split(CS_train, CS_test, C_tr_S_te, C_te_S_tr, C_te_S_te):
    ## Check if test species are in train set
    cond = C_tr_S_te['TaxID'].isin(CS_train['TaxID'].values).any() # exp NO
    assert cond == False, 'species data leakage'
    cond = C_te_S_te['TaxID'].isin(CS_train['TaxID'].values).any() # exp NO
    assert cond == False, 'species data leakage'
    cond = C_te_S_tr['TaxID'].isin(CS_train['TaxID'].values).all() # exp YES
    assert cond == True, 'species data missing from train'
    
    ## Check if test chems are in train set
    cond = C_tr_S_te['CAS'].isin(CS_train['CAS'].values).all() # exp YES
    assert cond == True, 'chem data missing from train'
    cond = C_te_S_te['CAS'].isin(CS_train['CAS'].values).any() # exp NO
    assert cond == False, 'chem data leakage'
    cond = C_te_S_tr['CAS'].isin(CS_train['CAS'].values).any() # exp NO
    assert cond == False, 'chem data leakage'
    
    ## check if interpolation is correct 
    cond = CS_test['TaxID'].isin(CS_train['TaxID'].values).all()  # exp YES
    assert cond == True, 'species in CS_test not in CS_train'
    cond = CS_test['CAS'].isin(CS_train['CAS'].values).all()   # exp YES
    assert cond == True, 'chem in CS_test not in CS_train'
    trainpairs = CS_train[['CAS','TaxID']].apply(tuple, axis=1)
    testpairs = CS_test[['CAS','TaxID']].apply(tuple, axis=1)
    cond = testpairs.isin(trainpairs).any() # exp NO
    assert cond == False, 'Some pairs are still in the training set'

def print_split_stats(list_of_dfs):
    lengths = [len(i) for i in list_of_dfs]
    print('Length of DFs:', lengths)
    set_frac = [round(i/sum(lengths),2) for i in lengths]
    print('Percentage of the original data:', set_frac)
    
def split_sets(df:pd.DataFrame, ch_train_frac, sp_train_frac, interpolation_test_size=30, min_set_size=30):        
    """This function takes a dataframe of observations of interactions between TaxID and CAS and split it into a training set CS_train 
       and 4 different test sets

    Args:
        df (pd.DataFrame): dataframe with observations. Must have CAS and TaxID columns
        ch_train_frac (_type_): fraction of chemicals to keep in the training set
        sp_train_frac (_type_): fraction of species to keep in the training set
        interpolation_test_size (int, optional): Amount of Chem/Species pairs to add in the interpolation set CS_test. Defaults to 30.
        min_set_size (int, optional): minimum size of the sets to be returned. Defaults to 30.

    Returns:
        _type_: _description_
    """
    invalid_set_size = True
    while invalid_set_size:
        pairs_df = df[['CAS','TaxID']].copy()

        taxa_train = set(pairs_df['TaxID'].drop_duplicates().sample(frac=sp_train_frac))
        cas_train = set(pairs_df['CAS'].drop_duplicates().sample(frac=ch_train_frac))
        
        ### fixing cases when removing a species will remove also some chemicals and viceversa
        cross_df = pd.crosstab(pairs_df['CAS'], pairs_df['TaxID'])
        rm_cas_train = set(cross_df[cross_df[list(taxa_train)].sum(axis=1) == 0].index.tolist())
        cas_train = cas_train - rm_cas_train

        cross_df = pd.crosstab(pairs_df['CAS'], pairs_df['TaxID'])
        rm_tax_train = set(cross_df.T[cross_df.loc[list(cas_train)].sum(axis=0) == 0].T.columns.tolist())
        taxa_train = taxa_train - rm_tax_train

        df['set'] = df.apply(lambda x: define_set(x['CAS'], x['TaxID'], cas_train, taxa_train), axis=1)
        sampled_set = df['set'].value_counts()
        invalid_set_size = (sampled_set.min() < min_set_size) |  (df['set'].nunique() != 4)

    C_tr_S_tr = df[df['set']=='C_tr_S_tr'].drop(columns='set')
    C_tr_S_te = df[df['set']=='C_tr_S_te'].drop(columns='set')
    C_te_S_tr = df[df['set']=='C_te_S_tr'].drop(columns='set')
    C_te_S_te = df[df['set']=='C_te_S_te'].drop(columns='set')

    CS_train, CS_test = interpolation_split(C_tr_S_tr, max_size=interpolation_test_size)
    
    return CS_train, CS_test, C_tr_S_te, C_te_S_tr, C_te_S_te

# %%
### visualizing the sets using a colored heatmap based on which set each pair is found
def plot_split_dataset(dfs:list, set_names = ['CS_train', 'CS_test', 'C_tr_S_te', 'C_te_S_tr', 'C_te_S_te']):
    def reduce_df(df, set_name:str):
        df = df[['CAS','TaxID']].copy().astype(str)
        df['set'] = set_name
        return df

    set_idx = [1,        2,       3,         4,         5]  ##easier to visualize than a string

    full_sets_df = pd.DataFrame()
    for idx, df in enumerate(dfs):
        tdf = reduce_df(df, set_idx[idx])
        full_sets_df = pd.concat([full_sets_df, tdf])

    cas_rep = {ori:idx for idx,ori in enumerate(full_sets_df['CAS'].unique())}
    full_sets_df['ChemID'] = full_sets_df['CAS'].replace(cas_rep).infer_objects(copy=False)

    tdf = pd.crosstab(full_sets_df['ChemID'], full_sets_df['TaxID'], values=full_sets_df['set'], aggfunc='mean')
    cols = [
        'rgb(38, 70, 83)',
        'rgb(42, 157, 143)',
        'rgb(233, 196, 106)',
        'rgb(244, 162, 97)',
        'rgb(231, 111, 81)',
    ]
    cmap = [
        (r, c)
        for r, c in zip(
            np.repeat(np.linspace(0, 1, len(cols)+1), 2)[1:],
            np.repeat(cols,2),
        )
    ]


    fig = go.Figure(data=go.Heatmap(
                        z=tdf.values.T,
                        x=tdf.index,
                        y=tdf.columns,
                        coloraxis='coloraxis',
                        colorscale='viridis',
                        )
            
            ).update_layout(
                template='plotly_white'
                )
    fig.layout.height = 800
    fig.layout.width = 1600
    fig.update_layout(
                    coloraxis=dict(
                        colorbar = dict(
                            tickmode = 'array',
                            tickvals = [0.6 + x*4/5 for x in range(1,6)],
                            ticktext = set_names,
                        ),
                        colorscale = cmap
                )
                )
    fig.update_layout(
        title='Training Test Split',
        xaxis_title='ChemID',
        yaxis_title='TaxID',
    )

    return fig