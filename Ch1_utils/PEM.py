'''
This script will evaluate the PEM given a phylogenetic tree.

The tree info will be stored as  
- Influence Matrix B: each node (row) has a 1 if it is influenced by an edge (column) else 0
- Distance vector (phi): The vector containing the length of all edges

The influence Matrix for just the species is called B* (Bstar) and has a row for each species (leaf node) 

The evolutionary model is determined by 2 parameters:  
- a = steepness of evolution after speciation
- psi = relative evolution rate
'''

import numpy as np
import plotly.express as px
import pandas as pd
from sklearn.linear_model import LinearRegression
from Bio import Phylo
import networkx as nx

class PEM:
    def __init__(self, Bstar, phi, a, psi, species_names = None):
        self.Bstar = Bstar  #Bstar is a ndarray (n,m), where n is n_species and m is n_edges
        self.phi = phi  #phi is a ndarray (m,)
        self.a = a
        self.psi = psi
        
        self.n = self.Bstar.shape[0]
        self.m = self.Bstar.shape[1]

        if species_names==None:
            self.species_names = [f's{i}' for i in range(self.n)]
        else:
            self.species_names = species_names

        self.calc_PEM()

    def summary(self):
        print(f'Number of species: {self.n}') 
        print(f'Number of edges: {self.m}') 
        print(f'Shape of left SVD matrix: {self.U.shape}') 
        print(f'Shape of right (transposed) SVD matrix: {self.Vt.shape}') 
        print(f'Shape of singular values diagonal matrix: {self.D_Sigma.shape}') 

    def calc_edge_weights(self, phi, psi, a):
        w = psi * phi**((1-a)/2) 
        return w

    def calc_covariance_mtx(self):
        self.covariance_mtx = self.cent_w_B @ self.cent_w_B.T
        
    def calc_PEM(self):
        # get the number of species 
        I_n = np.diag([1 for _ in range(self.n)])
        # create a centering  matrix
        # we call the [1/n]_nxn matrix mean_mtx
        mean_mtx = np.full((self.n,self.n), 1/self.n )
        Q_n = I_n - mean_mtx
        self.Q_n = Q_n.astype(float)

        #D_w is a diagonal matrix of edges weights. 
        #The jth element in the diagonal of D_W contains 
        # the edge weight w_{a,psi}(phi_j)  
        #Note that the matrix has an order m
        self.edge_weights = self.calc_edge_weights(self.phi, self.psi, self.a)
        D_w = np.diag(self.edge_weights)
        self.D_w = D_w.astype(float)

        # calculate the centered-weighted influence matrix
        self.cent_w_B = self.Q_n @ self.Bstar @ self.D_w

        self.U, Sigma, self.Vt = np.linalg.svd(self.cent_w_B)
        self.D_Sigma = np.zeros([self.U.shape[0], self.Vt.shape[0]])
        np.fill_diagonal(self.D_Sigma, Sigma)
        
        ### Adding variance explained
        variances = Sigma**2 / (self.cent_w_B.shape[0]-1)
        explained_variances = variances / np.sum(variances)
        self.explained_var = explained_variances

        self.U_df = pd.DataFrame(self.U)
        self.U_df.columns = [f'u{i}' for i in range(self.U.shape[0])]
        self.U_df = self.U_df.drop(columns=[self.U_df.columns[-1]])
        self.U_df.index = self.species_names
        self.U_df.columns.name = 'Eigenvectors'
        self.U_df.index.name = 'Species'
        

    def plot_eigenvectors(self):
        fig = px.imshow(self.U, origin='lower', color_continuous_scale='RdBu')
        fig.update_xaxes(title='Eigenvectors')
        fig.update_yaxes(title='Species')
        return fig

    def fit(self, trait_values, **kwargs):
        fit_df = self.U_df.copy()
        if 'columns' in kwargs:
            self.fit_cols = kwargs['columns']
        else:
            self.fit_cols = fit_df.columns

        fit_df['Y'] = trait_values
        self.fit_df = fit_df
        
        x = self.fit_df[self.fit_cols].values
        y = self.fit_df['Y'].values

        self.model = LinearRegression()
        self.model.fit(x,y)
        self.R2 = self.model.score(x, y)
        self.intercept = self.model.intercept_
        self.coef = self.model.coef_
        print('Model Statistics')
        print(f'R2: {self.R2},\nIntercept: {self.intercept},\nCoefficients: {self.coef}\n')
        print(f'Number of Eigenvectors used: {self.fit_cols.__len__()}\nEigenvectors: {self.fit_cols}\n')
    def predict(self, new_Bstar, new_phi, new_species_names = None):
        '''
            new_Bstar is the influence matrix only for the species to predict
            new_phi is the vector of the distances of the branches that connect the new species to the tree
            that means that new_phi is the distance from the last node for each species
        '''
        if new_species_names==None:
            self.new_species_names = [f'ts{i}' for i in range(new_Bstar.shape[0])]
        else:
            self.new_species_names = new_species_names


        def last(mylist):
            return np.max(np.nonzero(mylist))

        def evaluate_intersection(new_Bstar, new_phi, psi, a):
            ## weighted influence as if the new species are not there
            new_Bstar_w = new_Bstar * self.edge_weights

            ## calc the new edges weight
            intersection_w_vec = self.calc_edge_weights(new_phi, psi, a)
            new_Bstar_w = new_Bstar_w.astype(float)
            intersection_pos_vec = []
            ## update the influence matrix with the new edge weights
            for i in new_Bstar_w:
                intersection_pos_vec.append(last(i))
            for i, last_pos in enumerate(intersection_pos_vec):
                new_Bstar_w[i][last_pos] = intersection_w_vec[i]
            return new_Bstar_w

        self.S_mtx = evaluate_intersection(new_Bstar, new_phi, self.psi, self.a)

        def calc_new_sp_position(S_mtx, B_star, D_w, Vt, D_Sigma):
            n = B_star.shape[0]
            U_tg = np.array([])
            for s_vec in S_mtx:
                u_tg = (s_vec - np.full((1,n), 1/n) @ B_star @ D_w) @ Vt.T @ np.linalg.pinv(D_Sigma)
                U_tg = np.vstack([U_tg, u_tg]) if U_tg.size>0 else u_tg
            return U_tg

        self.U_tg = calc_new_sp_position(self.S_mtx, self.Bstar, self.D_w, self.Vt, self.D_Sigma)
        self.U_tg = pd.DataFrame(self.U_tg, columns=[f'u{i}' for i in range(self.U_tg.shape[1])])

        self.predicted_values = self.model.predict(self.U_tg[self.fit_cols].values)
        print('Predicted Traits stored in `self.predicted_values`')

# %% 
## create a Tree_graph class that contains all the useful information for the tree and its graph converted format
def convert_tree_to_networkx(tree):
    import os
    import tempfile

    temp_file = tempfile.NamedTemporaryFile(delete=False)
    # Write the graph to the temporary file
    G = Phylo.to_networkx(tree)
    nx.write_gexf(G, temp_file.name)
    # Close the temporary file
    temp_file.close()

    G = nx.read_gexf(temp_file.name)
    os.remove(temp_file.name)
    return G

# %%
def tree_to_Bmatrix(Phylo_Tree_obj, root_name):
    '''
        The B matrix is the influence matrix as defined in Guenard 2013. 
        For each node N it contains a 1 at column Ex (where Ex is an edge) if moving from N to
        the root of the tree you pass through Ex.  
        That is if the node N is 'influenced' by Ex

        The input is a rooted Phylo.tree object
    '''
    ## read the tree as graph object
    G = convert_tree_to_networkx(Phylo_Tree_obj)

    #get the pandas df of the adjacency matrix
    adj_df = nx.to_pandas_adjacency(G)
    ## check columns and index are the same
    assert (list(adj_df.index) == list(adj_df.columns))
    clade_names = adj_df.index

    ## get the names of the edges from the adjacency
    ## for each edge we also store the branch length information
    edge_names = {}
    edge_length = {}

    k=1
    for i, Ni in enumerate(clade_names):
        for j, Nj in enumerate(clade_names):
            if j>i and (adj_df.loc[Ni,Nj] > 0):
                edge_names[f'E{k}'] = (Ni, Nj)
                edge_length[f'E{k}'] = adj_df.loc[Ni,Nj]
                k+=1
    edge_names = {v:k for k,v in edge_names.items()}
    edge_length = pd.Series(edge_length)

    ## calculate shortest path from the root to all the other nodes
    sp = nx.shortest_path(G, source=root_name)

    def shorpath_to_edge_path(list_shorpath):
        pairs = [(list_shorpath[i], list_shorpath[i+1]) for i in range(len(list_shorpath)-1)]
        edges = pd.Series(pairs).map(edge_names).tolist()
        return edges
    ## calculate the sequence of edges to reach the root node for all the nodes
    edges_series = pd.Series([shorpath_to_edge_path(sp[i]) for i in clade_names], index=clade_names)

    ## Initialize the influence matrix B with the edges and clades names
    B = pd.DataFrame(index=edges_series.index, columns=edge_names.values())
    ## fill the B matrix
    for col in B.columns: 
        B[col] = edges_series.apply(lambda x: 1 if col in x else 0)

    return B, edge_length



# %% 
def rename_nodes(tree, new_names=None):
    '''works inplace, does not return a new Tree object'''
    if type(new_names) == type(None):
        for i,node in enumerate(tree.find_clades()):
            if node.name == None:
                node.name = f'node_{i}'
    elif new_names.isinstance(list):
        for i,node in enumerate(tree.find_clades()):
            if node.name == None:
                node.name = new_names[i]
    else:
        raise TypeError('new_names must be either a list-like or None')