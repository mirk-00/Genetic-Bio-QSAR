# %%
import pandas as pd

def write_fasta(df, headers, sequence_col, filepath, indexed=True, return_fasta=False):
    
    def make_fasta_row(row, headers, sequence_col, index_col = None):
        obs = ''
        if index_col == None:
            head = '>'
        else:
            head = f'>{row[index_col]} '
        for header in headers:
            tmp = f'{row[header]} '
            head = head + tmp
        
        obs = obs + head + '\n' + row[sequence_col] + '\n'
        return obs

    tdf = df.copy()
    tdf['index'] = tdf.index
    if indexed == True:
        series = tdf.apply(lambda x: make_fasta_row(x, headers, sequence_col, index_col='index'), axis=1)
    else:
        series = tdf.apply(lambda x: make_fasta_row(x, headers, sequence_col), axis=1)

    fasta = ''.join(series)
    with open(filepath, 'w') as fp:
        fp.write(fasta)

    if return_fasta == True:
        return 
    
# %%
def calc_alignment_metrics(aligned_col):
    def get_nc_frac(nucleotide, aligned_col):
        try:
            return aligned_col.value_counts()[nucleotide] / aligned_col.__len__()
        except:
            return 0
        
    gap = get_nc_frac('-', aligned_col)
    A_frac = get_nc_frac('A', aligned_col)
    T_frac = get_nc_frac('T', aligned_col)
    C_frac = get_nc_frac('C', aligned_col)
    G_frac = get_nc_frac('G', aligned_col)

    conservation = max([A_frac, T_frac, C_frac, G_frac])
    consensus = pd.Series([A_frac, T_frac, C_frac, G_frac], index=['A','T','C','G']).idxmax()

    res = pd.Series([gap, conservation, consensus, A_frac, T_frac, C_frac, G_frac],
                    index=['gap', 'conservation', 'consensus', 'A', 'T', 'C', 'G'])
    return res