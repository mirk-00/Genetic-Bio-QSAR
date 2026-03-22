#%%
from pubchempy import get_compounds
import pandas as pd
def cas2smi(cas):
    comp = get_compounds(cas, 'name')
    try:
        comp = comp[0]
        smi = comp.canonical_smiles
        return smi
    except:
        return None

def cas_to_smiles(df, cas_series_col):
    '''
        The df is a pandas dataframe with a column containing the cas number of the compounds.
        This function returns a dictionary with cas as keys and smiles as values.
    '''

    cas = df[cas_series_col].unique()
    smi = [cas2smi(i) for i in cas]
    dic = dict(zip(cas, smi))
    return dic

#%%
def cas_to_ChemNR(cas_series_col, ori_df_path='../SSD_notebooks/QSAR/Data/ECOTOX_Posthuma/smi_df_CAStoChemNR.csv'):
    ori_df = pd.read_csv(ori_df_path, index_col=0)
    rep_dic = {k:v for v,k in zip(ori_df.index, ori_df['CAS']) }
    return cas_series_col.map(rep_dic)
def ChemNR_to_cas(ChemNR_series_col, ori_df_path='../SSD_notebooks/QSAR/Data/ECOTOX_Posthuma/smi_df_CAStoChemNR.csv'):
    ori_df = pd.read_csv(ori_df_path, index_col=0)
    rep_dic = {k:v for k,v in zip(ori_df.index, ori_df['CAS']) }
    # return ChemNR_series_col.map(rep_dic)
    return rep_dic
