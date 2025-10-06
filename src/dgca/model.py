"""
Implementation of the DGCA system. Partly inspired by the Keras API.
Current one as of June 2024
"""
#%%
from __future__ import annotations
from dgca.util import MatFloat, MatInt, MatBool, VecFloat
from dataclasses import dataclass
from abc import ABC, abstractmethod
from enum import Enum
from multiset import FrozenMultiset
from itertools import product
from typing import Literal, Any
import importlib
from copy import deepcopy
import base64
import numpy as np
import graph_tool.all as gt # TODO: allow networkx as alternative if graph_tool not available
import networkx as nx
from tqdm import tqdm
#import matplotlib.pyplot as plt
from scipy.sparse.csgraph import connected_components
from wrapt_timeout_decorator.wrapt_timeout_decorator import timeout # could make this optional
#from timeout_decorator import timeout # I think wrapt_timeout_decorator works better.
# Have now implemented my own timeout wrapper!
import jsonpickle
import jsonpickle.ext.numpy as jsonpickle_numpy
jsonpickle_numpy.register_handlers()

#%%
type AdjMat[N:int] = MatBool[N,N]
type StateMat[N:int, D:int] = MatBool[N,D]
type NidList = tuple[int] | None

@dataclass(kw_only=True)
class GraphDef[N:int,D:int]:
    """Simply holds the adjacency matrix (A) and the state matrix (S) of a graph.

    Attributes:
        A: The adjacency matrix as a square NumPy array.
        S: The node state matrix (size: n*s)
        s_one_hot: A boolean flag indicating whether the states are one-hot.
        s_dim: The dimension s of the node states. 
    """
    A: AdjMat[N]
    S: StateMat[N,D]
    s_dim: int = 0
    s_one_hot: bool = True
    # Node ids and graph timestep only used for plotting
    nid: NidList = None
    tstep: int = 0

    def __post_init__(self) -> None:
        """
        Just check variables are ok after initialisation.
        And change to smaller dtypes
        """
        assert self.A.shape[0]==self.A.shape[1], "Adjacency matrix must be square"
        assert self.A.shape[0]==self.S.shape[0], "Adjacency and State matrix sizes don't match"
        self.s_dim = self.S.shape[1]
        self.A = self.A.astype(np.bool_)
        if self.s_one_hot:
            self.S = self.S.astype(np.bool_)
        if self.nid is None:
            self.nid = [(i,) for i in range(self.S.shape[0])]

    def num_nodes(self) -> int:
        """
        Returns the number of nodes in the graph.
        """
        return self.A.shape[0]
    
    def num_edges(self) -> int:
        """
        Returns the number of edges in the graph.
        """
        return int(np.sum(self.A))
    
    def density(self) -> float:
        """
        Returns the density of a graph.
        $$d=\\frac{|E|}{|V|^2}$$

        An alternative would be to do:
        $$d=\\frac{|E|}{|V|(|V|-1)}$$
        But then density could be greater than 1 when there are self-loops.
        """
        if self.num_nodes()>0:
            return self.num_edges() / self.num_nodes()**2
        else:
            return np.nan
    
    def describe(self):
        """
        Prints a text description of the graph.
        """
        print(f'Graph with {self.num_nodes()} nodes, {self.num_edges()} edges ({self.density()*100:0.2f}% density)')
    
    def state_hash(self) -> int:
        """
        Returns a hash (int) of the graph by calculating the neighbourhood
        state count at each node. This can be used as a "first pass" vertex-labelled
        isomorphism check (ie. isomorphism conditioned on node states).
        When two state hashes are not equal the graphs *cannot* be the same, BUT
        it is possible for two graphs with the same hash to be different.
        So further checking is needed.
        """
        agg_fn = AggState(direction='both',cat_root=True, renorm=None)
        agg = agg_fn(self.A, self.S)
        return hash(FrozenMultiset(map(tuple, agg.tolist())))
    
    def wl_hash(self, iter: int = 4) -> str:
        """
        Uses the Weisfeiler Lehman graph hashing algorithm (NetworkX implementation).
        This sounds fairly similar to my state_hash() method, in that it aggregates
        the neighbourhood of each node. But it does it iteratively, and hashes at every step.
        Hashes are identical for isomorphic graphs, and *likely* (but not guaranteed) 
        to be different for non-isomorphic graphs.

        We are using 4 iterations by default (one more than the NetworkX default). More iterations
        will give a better hash for larger graphs, but will also take longer to compute.
        """
        # First need to conver to NetworkX graph
        g = self.to_nx()
        h = nx.weisfeiler_lehman_graph_hash(g, node_attr='state', edge_attr=None, iterations=iter)
        # NB the iterations param should be larger for larger graphs. But probably bad to set this dynamically?
        return h
        
    def copy(self) -> GraphDef:
        """
        Returns a deep copy of this `GraphDef` object.
        """
        return GraphDef(A=np.copy(self.A), S=np.copy(self.S), s_one_hot=self.s_one_hot)
        
    def to_edge_list(self) -> MatInt[N,Literal[2]]:
        """
        Returns an edge list as a numpy array of the form
        [[from,to],
         [from,to],
         ...]
        """
        return np.vstack(self.A.nonzero()).T
    
    def to_gt(self) -> gt.Graph:
        """
        Returns a graph-tool graph, with node states as an internal property.
        """
        g = gt.Graph(self.num_nodes())
        g.add_edge_list(self.to_edge_list())
        states = g.new_vertex_property('vector<double>', self.S.tolist())
        g.vp['state'] = states # make into an "internal" property
        return g
    
    def to_nx(self, with_nid: bool = False, 
              edge_wgt: np.ndarray | None = None) -> nx.DiGraph:
        """
        Returns a NetworkX DiGraph with node states as properties.
        """
        g = nx.DiGraph()
        if self.s_one_hot:
            states = np.argmax(self.S,1).tolist()
        else:
            states = self.S.tolist()
        if with_nid and (self.nid is not None):
            g.add_nodes_from([(a,{'state':b}) for a,b in zip(self.nid, states)])
            edge_list = [(self.nid[a], self.nid[b]) for a,b in self.to_edge_list().tolist()]
        else:
            g.add_nodes_from([(idx,{'state':val}) for idx,val in enumerate(states)])
            edge_list = self.to_edge_list().tolist()
        if edge_wgt is None:
            g.add_edges_from(edge_list)
        else:
            g.add_edges_from([(u,v,{'weight': edge_wgt[u,v]}) for u,v in edge_list])
        g.graph['s_one_hot'] = self.s_one_hot
        g.graph['s_dim'] = self.s_dim
        return g

    def get_components(self) -> tuple[np.ndarray]:
        """
        The first output is a component id number for each node indicating 
        which component it is part of.
        eg. [1,1,2,2,1] means nodes 0,1,4 form one connected component
        and nodes 2 & 3 form another.

        The second output is component sizes eg. [3,2] in above example 
        because component 1 has 3 nodes, and component 2 has 2.
        """
        # Treat graph as undirected because we don't care which 
        # way the edges are going for theses purposes.
        _, cc = connected_components(self.A, directed=False)
        _, counts = np.unique(cc, return_counts=True)
        return cc, counts
        # Could use graph_tool.topology.label_components instead
        # (fewer dependencies, but requires converting to gt.Graph first)

    def get_largest_component_frac(self) -> float:
        """
        Returns the size of the largest component as a fraction of 
        the total number of nodes in the graph.
        """
        if self.num_nodes()==0:
            return 0
        else:
            _, component_sizes = self.get_components()
            return np.max(component_sizes) / self.num_nodes()

    def save(self, filename: str = "graphdef.txt") -> None:
        """
        Saves in a format like this (one row per node, A_row | S_row)
        1 0 0 1 ... | 0 0 1
        0 1 1 0 ... | 1 0 0
        """
        with open(filename, "w") as f:
            for row_a, row_b in zip(self.A.astype(int), self.S.astype(int)):
                row_str = " ".join(map(str, row_a)) + " | " + " ".join(map(str, row_b))
                f.write(row_str + "\n")
        print(f'Saved GraphDef as {filename}')

    @staticmethod
    def load(filename: str) -> GraphDef:
        A_loaded = []
        S_loaded = []
        with open(filename, "r") as f:
            for line in f:
                a_part, b_part = line.strip().split(" | ")
                A_loaded.append([int(x) for x in a_part.split()])
                S_loaded.append([int(x) for x in b_part.split()])
        return GraphDef(A=np.array(A_loaded), S=np.array(S_loaded))


@dataclass(kw_only=True)
class GraphDefNN[N:int,D:int](GraphDef):
    """
    WORK IN PROGRESS
    A version of GraphDef which can also be run as a neural net.
    Has the X param which is the (real valued) activation of each node.
    And the forward() method which updates these.
    Note that the activation (X: real) is separate from the node state 
    (S: discrete).
    """

    X: MatFloat[N,Literal[1]]
    global_vec: VecFloat
    act_func: np.ufunc = np.tanh
    rho: int | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        assert self.X.shape[0]==self.S.shape[0], "X is not the right size"
        all_states = list(product([True, False], repeat=self.s_dim))
        combos = list(product(range(len(all_states)), repeat=2))
        all_wgts = np.linspace(start=-1., stop=1., num=len(combos))
        self.wgt_dict = {(all_states[s[0]], all_states[s[1]]): w for s,w in zip(combos, all_wgts)}
        self.wgts = None

    def calc_wgts(self) -> np.ndarray:
        fromnode, tonode = np.nonzero(self.A) 
        wgt_arr = np.zeros_like(self.A, dtype=np.floating)
        for f,t in zip(fromnode, tonode):
            wgt_arr[f,t] = self.wgt_dict[(tuple(self.S[f]), tuple(self.S[t]))] 
        if self.rho is not None:
            eigvals = np.linalg.eigvals(wgt_arr)
            maxeig = np.max(np.abs(eigvals))
            if maxeig > 0:
                # Renormalise the weights to have spectral radius rho
                wgt_arr = (self.rho / maxeig) * wgt_arr
        return wgt_arr

    def forward(self) -> None:
        if self.wgts is None:
            self.wgts = self.calc_wgts()
        self.X = self.act_func(self.wgts.T @ self.X) 

def states_1d(S: np.ndarray, one_hot: bool) -> tuple[np.ndarray, float]:
    """
    Returns a 1D np.arrays of states (and the max val they can take on)
    For one_hot graphs it uses argmax (so [0,0,1] becomes 2).
    For continuous state it uses L2 norm.

    Args:
        S: The n*s state array
        one_hot: bool indicating whether the rows of S should be treated as one-hot

    Returns:
        1D array of states (one int/float per node)
    """
    if one_hot:
        states_1d = np.argmax(S, axis=1)
        max_val = S.shape[1]
    else:
        states_1d = np.linalg.norm(S, ord=2, axis=1)
        max_val = np.linalg.norm([1]*S.shape[1])
    return states_1d, max_val

def split_components(gd: GraphDef) -> list[GraphDef]:
    """
    Divides a graph into its connected components and returns
    them as a list.
    """
    cc, counts = gd.get_components()
    if len(cc)==0:
        # we must have been passed an empty graphdef
        # just return it in a list
        return [gd]
    uids = np.unique(cc)
    out = []
    for u in uids:
        tf = cc==u
        out.append(GraphDef(A=gd.A[:,tf][tf,:], S=gd.S[tf,:], s_one_hot=gd.s_one_hot))
    return out

@timeout(5, use_signals=False)
def is_isomorphic(g1: GraphDef, g2: GraphDef, 
                  consider_states: bool = True
                  #,lib: Literal['gt','nx'] = 'nx'
                  ) -> bool:
    """
    Checks if two graphs are isomorphic conditioned on node states.
    """
    # First do quick check based on neighbourhood agg.
    #h1, h2 = g1.state_hash(), g2.state_hash()
    h1, h2 = g1.wl_hash(iter=100), g2.wl_hash(iter=100) # high iter gives us more chance of finding out they are not isomorphic
    possible_iso = h1==h2
    # If it is possibly isomorphic use networkx / graph-tool
    if possible_iso:
        ne1 = g1.num_edges()
        ne2 = g2.num_edges()
        if ne1==0 or ne2==0:
            # gt.isomorphism can't cope with graphs with no edges
            if ne1>0 or ne2>0:
                # Can't be isomorphic if one of them does have edges
                return False
            else:
                # Structure doesn't matter and we already know from the hashes being equal
                # that we have the same number of nodes in each state
                return True
        else:
            gt1 = g1.to_gt()
            gt2 = g2.to_gt()
            if consider_states:
                # Shortcut. If all nodes in both graphs are in same state,
                # then we can ignore state in the isomorphism check, which makes it quicker.
                all_same_state = (
                    np.all(np.std(g1.S, axis=0)==0)
                    and np.all(np.std(g2.S, axis=0)==0)
                    and np.all(g1.S[0,:]== g2.S[0,:])
                )
                if all_same_state:
                    # Isomorphism ignoring node states
                    tf = gt.isomorphism(gt1, gt2)
                else:
                    # Isomorphism conditional on node states
                    # NO the below doesn't do it conditional on node states
                    # tf = gt.isomorphism(gt1, gt2, 
                    #             vertex_inv1=gt1.vp.state, 
                    #             vertex_inv2=gt2.vp.state)
                    # This is the correct way of doing it.
                    # subgraph=False means it is actually a whole graph isomorphism
                    # despite the function name.
                    mapping = gt.subgraph_isomorphism(gt1, gt2, 
                                vertex_label=[gt1.vp.state, gt2.vp.state],
                                subgraph=False)
                    # is isomorphic if at least one mapping was found
                    tf = False if len(mapping)==0 else True
            else:
                # Isomorphism ignoring node states
                tf = gt.isomorphism(gt1, gt2)
            return tf #type: ignore
    else:
        return False

def soft_iso_check(g1: GraphDef, g2: GraphDef) -> bool:
    """
    A guess at whether two graphs are isomorphic by comparing wl_hash with high iterations.
    This is not guaranteed. May return True for non-isomorphic graphs.
    """
    return g1.wl_hash(iter=10) == g2.wl_hash(iter=10)

@dataclass
class Module(ABC):
    """
    Keeps track of the in and out dimensions
    """
    in_dim: int = None
    out_dim: int = None

    def __call__(self, *args):
        """
        This just passes through to the concrete class call() method.
        But could be useful for intercepting calls and having some 
        explainer output..?
        """
        return self.call(*args)

class AggState(Module):
    """
    Aggregates neighbourhood node states.
    direction may be in, out, both.
    Can also concatenate the root node state with cat_root=True
    """

    def __init__(self, direction: str, cat_root: bool, renorm: str | None = None, in_dim = None):
        self.direction = direction
        self.cat_root = cat_root
        self.renorm = renorm
        if in_dim is None:
            out_dim = None # unknown
        else:
            out_dim = in_dim
            if self.direction=='both':
                out_dim = in_dim*2
            if self.cat_root:
                out_dim += in_dim
        super().__init__(in_dim=in_dim, out_dim=out_dim)
        
    def call[N:int,D:int](self, A: AdjMat[N], S: StateMat[N,D]) -> MatInt[N,Any]:
        if self.direction=='in':
            agg = A.T @ S # Dimensions: (n,s) = (n,n) dot (n,s)
        elif self.direction=='out':
            agg = A @ S
        elif self.direction=='both':
            agg = np.hstack([A.T @ S, A @ S]) # Dimensions: (n,s*2)
        if self.cat_root:
            agg = np.hstack([S, agg]) # Dimensions: (n,s*3)
        if self.renorm is not None:
            agg = renorm(agg, self.renorm)
        return agg


class AggStateLaplacian(AggState):
    """
    Aggregates neighbourhood node states using the graph Laplacian.
    """
    
    def __init__(self, direction: str, renorm: str | None = None, in_dim = None):
        super().__init__(direction=direction, 
                         cat_root=False, # not used when using graph laplacian
                         renorm=renorm, 
                         in_dim=in_dim)

    def call[N:int,D:int](self, A: AdjMat[N], S: StateMat[N,D]) -> MatInt[N, Any]:
        lapl_in = np.diag(np.sum(A.T, axis=1)) - A.T 
        lapl_out = np.diag(np.sum(A, axis=1)) - A
        if self.direction=='in':
            agg = lapl_in @ S 
        if self.direction=='out':
            agg = lapl_out @ S
        if self.direction=='both':
            agg = np.hstack([lapl_in @ S, lapl_out @ S])
        if self.renorm is not None:
            agg = renorm(agg, self.renorm)
        return agg
    

class MLP(Module):
    """
    Implements a simple feedforward MLP.
    NB does not implement training / backprop.
    """

    def __init__(self, layer_sizes: list[int], activations: list[callable]):
        self.weights = [np.random.uniform(low=-1., high=1., size=(i,j)).astype(np.float32) for i,j in zip(layer_sizes[:-1], layer_sizes[1:])]
        self.biases = [np.random.uniform(low=-1., high=1., size=(1,j)).astype(np.float32) for j in layer_sizes[1:]]
        self.act_fns = [f if f is not None else lambda a: a for f in activations]
        super().__init__(in_dim = layer_sizes[0], out_dim=layer_sizes[-1])

    def call(self, x: np.ndarray) -> np.ndarray:
        for w,b,f in zip(self.weights, self.biases, self.act_fns):
            x = f(x @ w + b)
        return x

    def get_params(self) -> list[np.ndarray]:
        """
        Outputs a list of numpy arrays with the weights and biases of each layer.
        """
        # stack wgts and biases of each layer
        out = [np.vstack([w,b]) for w,b in zip(self.weights, self.biases)]
        return out

    def set_params(self, params: list[np.ndarray]) -> None:
        """
        Sets the weights and biases of each layer.
        params should be a list of numpy arrays (one for each layer),
        with the biases in the final row. (This is the same as the format
        output by `get_params()`)
        """
        self.weights, self.biases = [], []
        for i,p in enumerate(params):
            # biases are in final row
            self.weights.append( p[:-1,:] )
            self.biases.append( p[-1,:] )


def renorm[P:int,Q:int](X: MatFloat[P,Q], how: str) -> MatFloat[P,Q]:
    """
    Renorm helper function
    """
    if how == 'maxabs':
        return X / np.clip(np.max(np.abs(X), axis=1, keepdims=True), 1, np.inf)
    elif how == 'sumabs' or how == 'linf':
        # Divide by absolute sum aka infinity norm (L_\inf)
        return X / np.clip(np.sum(np.abs(X), axis=1, keepdims=True), 1, np.inf)
    elif how == 'l2':
        #return agg / np.clip(np.sqrt(np.sum(np.pow(agg), axis=1, keepdims=True)), 1, np.inf)
        return X / np.linalg.norm(X, ord=2, axis=1, keepdims=True)

def onehot[P:int,Q:int](x: MatFloat[P,Q]) -> MatBool[P,Q]:
    """
    One-hot helper function. Turns an array of floats into a boolean array with 
    one True value per row (in the location of the highest valued float of each row).
    """
    return x == np.max(x, axis=1, keepdims=True)
    
def graph_update[N:int](A: AdjMat[N], k: MatBool[N, Literal[12]]) -> np.ndarray: 
    """
    Updates the graph adjacency matrix using the splitflags (k).
    This assumes every node divides. So generates A_plus.
    Use action_update afterwards to shrink it to A_minus.

    Args:
        A: The adjacency matrix as a square NumPy array
        k: The split flags as a NumPy array with N rows and 12 columns

    Returns:
        The new graph adjacency matrix.
    """
    # Define quadrants
    Qm = np.array([[1,0],[0,0]]) # top-left: original adjacency Matrix
    Qf = np.array([[0,1],[0,0]]) # top-right: connections Forward to new nodes from originals
    Qb = np.array([[0,0],[1,0]]) # bottom-left: connections Back from new nodes to originals
    Qn = np.array([[0,0],[0,1]]) # bottom right: connections amongst New nodes
    outer_keys = ['F','B','N']
    inner_keys = ['0','I','A','T']
    #K = {okey: {ikey: torch.diag(c) for ikey,c in zip(inner_keys,arr.T)} for okey,arr in zip(outer_keys, torch.split(k,4,dim=1))}
    K  = {okey: {ikey: np.diag(c) for ikey,c in zip(inner_keys, onehot(arr).T)} for okey,arr in zip(outer_keys, np.split(k,3,axis=1))}
     # Identity matrix
    #I = np.eye(A.shape[-1])
    # Do the duplication for all nodes
    A_dup = (
        np.kron(Qm, A) +
        np.kron(Qf, K['F']['I'] + A @ K['F']['A'] + A.T @ K['F']['T']) + 
        np.kron(Qb, K['B']['I'] + K['B']['A'] @ A + K['B']['T'] @ A.T) +
        np.kron(Qn, K['N']['I'] + K['N']['A'] @ A + K['N']['T'] @ A.T)
    )
    # Remove nodes tagged for removal and those which shouldn't have been duplicated - MOVED TO action_update
    # keep = np.hstack((np.logical_not(action[:,0]), action[:,2])) >0 # 0:remove; 1:remain; 2:divide
    # A_final = A_dup[keep,:][:,keep] 
    # return A_final
    return A_dup

def state_update[N:int,D:int](S: StateMat[N,D], new_states: StateMat[N,D]) -> StateMat[N, Any]:
    """
    Updates the states using the convention that original (surviving)
    nodes get the new states, and newly created nodes get their parents'
    old states
    """
    S_new = np.vstack([new_states, S])
    # keep = np.hstack((np.logical_not(action[:,0]), action[:,2])) >0 # 0:remove; 1:remain; 2:divide
    # return S_new[keep,:]
    return S_new
    
def action_update[Np:int,Dp:int,Nm:int,Dm:int](A_plus: AdjMat[Np], 
                               S_plus: StateMat[Np,Dp], 
                               action: MatBool[Np,Literal[3]]) -> tuple[AdjMat[Nm], StateMat[Nm,Dm]]:
    """
    Expects the fully duplicated A and S matrices and shrinks them
    by removing the original nodes tagged for removal, and the new nodes
    which shouldn't have been duplicated.
    """
    keep = np.hstack((np.logical_not(action[:,0]), action[:,2])) >0 
    A_minus = A_plus[keep,:][:,keep]
    S_minus = S_plus[keep,:]
    return (A_minus, S_minus)

def nid_update[Np:int](nid: NidList, tstep: int, action: MatBool[Np,Literal[3]]) -> NidList:
    keep = np.hstack((np.logical_not(action[:,0]), action[:,2])) >0 
    nid_new = [a+(tstep,) for a in nid]
    nid_plus = nid + nid_new
    nid_minus = [a for a,k in zip(nid_plus,keep) if k]
    return nid_minus

def flatten_params(ps: list | np.ndarray) -> np.ndarray:
    """
    Flattens a nested list of 2D numpy arrays into a single 
    1D numpy array.
    Recursive
    """
    if isinstance(ps, np.ndarray):
        return ps.ravel()
    elif isinstance(ps, list):
        return np.hstack([flatten_params(p) for p in ps])
    else:
        raise ValueError("Was expecting np.ndarray or list[np.ndarray]")

def _unflatten_recursive(ps: np.ndarray, like: list | np.ndarray):
    """
    The underlying recursive function used by unflatten params.
    Because this is a recursive function it returns two outputs.
    You only actually want the first. The second should be empty by the time
    recursion has completed.
    """
    if isinstance(like, np.ndarray):
        return ps[:like.size].reshape(like.shape), ps[like.size:]
    elif isinstance(like, list):
        out = []
        for ll in like:
            done, ps = _unflatten_recursive(ps, ll)
            out.append(done)
        return out, ps

def unflatten_params(ps: np.ndarray, like: list | np.ndarray) -> list | np.ndarray:
    """
    Takes a vector (1D numpy array) of params and puts them in the nested
    list of np.arrays of the same shape as the "like" param.
    Undoes flatten_params: 
    >>> flat_params = flatten_params(orig_nested_params)
    >>> new_nested_params = unflatten_params(flat_params, orig_nested_params)
    # new_nested_params should be exactly the same as orig_nested_params
    """
    # check it is the right size.
    like_sz = flatten_params(like).size
    assert like_sz==ps.size, f'Params vector has {ps.size} elements, but the "like" arg has {like_sz}.'
    out, rest = _unflatten_recursive(ps, like)
    assert rest.size==0, 'Something went wrong.'
    return out


class ModelBase(ABC):
    """
    The base model class which runs the DGCA
    """

    @abstractmethod
    def __init__(self):
        self.has_params = [] # list of layers with params we may want to optimise.

    @abstractmethod
    def __call__(self, gd: GraphDef) -> GraphDef:
        """
        This runs the model for one step on a graph.
        """
        raise NotImplementedError

    def random_copy(self) -> ModelBase:
        """
        Returns a copy of this model with randomised params.
        """
        params = self.get_params(flat=True)
        new_params = np.random.uniform(low=-1, high=1, size=params.shape).astype(np.float32)
        new_model = deepcopy(self) #TODO: check this works
        new_model.set_params(new_params, flat=True)
        return new_model
    
    def num_params(self):
        """
        Return the total number of params (floats) of the model.
        """
        return self.get_params(flat=True).size
    
    def get_params(self, flat: bool = False) -> list | np.ndarray:
        """
        Get the model parameters (usually MLP weights) either as a nested list
        of numpy arrays or a single 1D numpy array (if flat=True)
        """
        if flat:
            return flatten_params([a.get_params() for a in self.has_params])
        else:
            return [a.get_params() for a in self.has_params]
    
    def set_params(self, params: list | np.ndarray, flat: bool = False) -> None:
        """
        Set the model parameters from a nested list of numpy arrays or a 
        single 1D numpy array (if flat=True).
        """
        if flat:
            # We need to unflatten the params first.
            params = unflatten_params(params, like=self.get_params(flat=False))
        for f,p in zip(self.has_params, params):
            f.set_params(p)

    def encode_params(self) -> str:
        """
        Encodes flattened params as a base64 string.
        It is a space-saving representation of the model (more efficient than 
        the save() method) BUT it saves only the param values, not their shape
        or the subclass of model being used.
        It's useful in situations where those things don't change eg. running
        an experiment with a fixed model.
        """
        return base64.b64encode(self.get_params(flat=True)).decode('utf-8')

    def decode_params(self, b64: str) -> None:
        """
        Decodes the params from a base64 string created using encode_params() 
        and applies them to the model. The model structure will need to be the
        same.
        """
        # Note dtype is float32 because we did .astype(np.float32) in MLP.__init__
        params = np.frombuffer(base64.b64decode(b64), dtype=np.float32)
        self.set_params(params, flat=True)

    def params_hash(self) -> str:
        """
        Hashes the parameters, so can be used as an ID for a particular
        instance of a model.
        """
        return hash(self.get_params(flat=True).tobytes())
    
    def save(self, filename: str | None = None) -> str | None:
        """
        JSON encodes the model and its params and returns as a string
        or saves to a file if a filename is provided.
        This is a full representation of the model - no further info
        is needed to reconstruct it.
        """
        enc = jsonpickle.encode(self)
        if filename is None:
            return enc
        else:
            with open(filename,'w') as fh:
                fh.write(enc)
            print(f'Saved model as {filename}')

    @staticmethod
    def load(json_fn) -> ModelBase:
        """
        Loads a JSON encoded model from a file (created with `save()`)
        """
        with open(json_fn,'r') as fh:
            enc = fh.read()
        model = jsonpickle.decode(enc)
        # Annoyingly numpy ufuncs aren't properly relaoded
        for k,v in model.__dict__.items():
            #if isinstance(v, MLP): #Not working for some reason
            if str(type(v)) == "<class 'dgca.model.MLP'>":
                afo = []
                afs = getattr(v, 'act_fns')
                for af in afs:
                    if isinstance(af, dict) and 'py/object' in af:
                        module_name = af.get('__module__')
                        qualname = af.get('__qualname__')
                        if module_name and qualname:
                            mod = importlib.import_module(module_name)
                            fn = mod
                            fn = getattr(fn, qualname)
                            afo.append(fn)
                    else:
                        afo.append(af)
                setattr(v, 'act_fns', afo)
        return model
  


#Behaviour = Enum('Behaviour',['Dies','Runaway','Static','Halts','Slow','Unknown'])
class Behaviour(Enum):
    """
    An Enum for the behaviour class of a run.
    """
    Dies = 1 #: The graph size reaches zero nodes
    Runaway = 2 #: The graph size ends up higher than the maximum number of nodes specified in the run params.
    Static = 3 #: The graph structure does not change at all over the course of the run
    Halts = 4 #: The graph structure changes and then reaches an attractor
    Slow = 5 #: An attractor wasn't reached within the maximm number of steps specified in the run params
    Unknown = 6 #: We weren't able to discover the class (possibly because of a timed-out isomorphism check)

class Archive:

    def __init__(self) -> None:
        self.graphs: dict[int,GraphDef] = dict() # keyed by id
        self.hashes: list[str] = []
        self.ids: list[int] = []
        self.time_ids: list[list] = []
        self.behaviour: Behaviour = Behaviour.Unknown

    def __len__(self) -> int:
        return len(self.hashes)
    
    def add(self, graph: GraphDef, time_id: list[list], hard_iso_check: bool = True) -> int:
        #hash = graph.state_hash()
        hash = graph.wl_hash() 
        already_seen = 0
        use_id = max(self.ids)+1 if len(self.ids)>0 else 0
        if hash in self.hashes:
            # Find the indices of all the graphs in the archive with this hash.
            match_idx = [i for i,x in enumerate(self.hashes) if x==hash]
            if hard_iso_check:
                # Do a proper isomorphism check to (same hash only means isomoprhism is *possible*).
                for m in match_idx: # We have to do it for all graphs with matching hashes (usually only one)
                    try:
                        iso = is_isomorphic(graph, self.graphs[self.ids[m]])
                        if iso:
                            use_id = self.ids[m] # reuse the id of the isomorphic graph
                            already_seen = 1
                            break # All the graphs in the archive should be non-isomorphic, so if we have found one, we can stop checking
                    except TimeoutError:
                        # Isomorphism check timed out. 
                        # Assume it IS isomorphic to be safe (otherwise we might have an infinite loop if we are in an attractor cycle)
                        already_seen = 2
                        print('Warning: isomorphism check timed out')
            else:
                # Just assume we haven't had a hash collision. 
                already_seen = 1
                use_id = self.ids[match_idx[0]]
        if use_id not in self.graphs:
            self.graphs[use_id] = graph
        self.hashes.append(hash)
        self.ids.append(use_id)
        self.time_ids.append(time_id)
        return already_seen
    
    def get_sizes(self) -> list[int]:
        """
        Returns a list of the sizes of the graphs in the archive.
        """
        return [g.num_nodes() for g in self.graphs.values()]
    
    def get_densities(self) -> list[float]:
        return [g.density() for g in self.graphs.values()]
    
    def get_trans_attr_len(self) -> tuple[int,int]:
        """
        Returns the transient length and attractor cycle length
        """
        # scan through the list of ids and find the first time one is repeated
        trans_len = len(self.ids)
        attr_len = 0 # zero is returned if an attractor wasn't found.
        for ix, id in enumerate(self.ids):
            if id in self.ids[:ix]:
                trans_len = self.ids[:ix].index(id)
                attr_len = ix - trans_len
                break
        return trans_len, attr_len
    
    def get_final_graph(self) -> GraphDef:
        return self.graphs[self.ids[-1]]


def run_dgca(model: ModelBase, graph: GraphDef,
              max_nodes: int, max_steps: int,
              max_items: int | None = None,
              component_recursive: bool = False,
              level_id: list[int] = [],
              archive: Archive | None = None,
              verbose: bool = False,
              archive_bad_size: bool = False,
              hard_iso_check: bool = True) -> Archive:
    if archive is None:
        archive = Archive()
    for t in tqdm(range(max_steps), disable = not verbose):
        # Check stopping conditions
        if (max_items is not None) and (len(archive) > max_items):
            if verbose:
                print('Max items in archive exceeded')
            return archive
        size = graph.num_nodes()
        if size == 0:
            archive.behaviour = Behaviour.Dies
            if verbose:
                print('Graph has zero nodes')
            if archive_bad_size:
                archive.add(graph, time_id=[level_id,t], hard_iso_check=hard_iso_check)
            return archive
        if size > max_nodes:
            archive.behaviour = Behaviour.Runaway
            if verbose:
                print(f'Max size ({max_nodes}) exceeded: {size}')
            if archive_bad_size:
                archive.add(graph, time_id=[level_id,t], hard_iso_check=hard_iso_check)
            return archive
        # Size is OK so add to archive
        already_seen = archive.add(graph, time_id=[level_id,t], hard_iso_check=hard_iso_check)
        if already_seen==1:
            archive.behaviour = Behaviour.Halts
            if verbose:
                print('Stopping because this graph has already been seen.')
            return archive
        if already_seen==2:
            archive.behaviour = Behaviour.Unknown
            if verbose:
                print('Stopping because isomorphism check timed out.')
            return archive
        # No reason to stop. Run a step
        graph = model(graph)
        if component_recursive:
            components = split_components(graph)
            graph = components[0]
            for idx, comp in enumerate(components[1:]):
                archive = run_dgca(model, comp, 
                          max_nodes=max_nodes, 
                          max_steps=max_steps,
                          max_items=max_items,
                          component_recursive=component_recursive,
                          level_id=[level_id,t,idx],
                          archive=archive,
                          archive_bad_size=archive_bad_size,
                          verbose=verbose)
    # Have run for max steps
    if verbose:
        print(f'Ran for max steps {max_steps}')
    archive.behaviour = Behaviour.Slow
    return archive

# Build custom models by subclassing ModelBase ----------------------------------------------------

class ModelALife2023(ModelBase):
    """
    Model used in ALife 2023 papers.
    - Graph Laplacian info gathering
    - Simple node division
    """

    def __init__(self, s_dim):
        self.agg_state = AggStateLaplacian(direction='both', in_dim=s_dim)
        self.slp = MLP([s_dim*2, s_dim+2], activations=[np.tanh])
        self.has_params = [self.slp]

    def __call__(self, gd: GraphDef) -> GraphDef:
        agg = self.agg_state(gd.A, gd.S)
        out = self.slp(agg)
        newstates = onehot(out[:,:gd.s_dim])
        indicator = onehot(out)
        keep = np.max(indicator[:,:gd.s_dim], axis=1, keepdims=True)
        remove = indicator[:,-2, np.newaxis]
        divide = indicator[:,-1, np.newaxis]
        action = np.hstack((remove, keep, divide))
        # Make artificial splitflags.
        # In this model the F and B quadrants always have A, and the N quadrant has 0.
        # This implements a "parallel split"
        splitflags = np.zeros(shape=(gd.A.shape[-1],12))
        splitflags[:,[2,6,8]] = 1
        A_plus = graph_update(gd.A, splitflags)
        S_plus = state_update(gd.S, newstates)
        (A_minus, S_minus) = action_update(A_plus, S_plus, action)
        nid_minus = nid_update(gd.nid, gd.tstep+1, action)
        return GraphDef(A=A_minus, S=S_minus, s_one_hot=True, s_dim=gd.s_dim, nid=nid_minus, tstep=gd.tstep+1)
        #return GraphDef(A=A_minus, S=S_minus, s_one_hot=True, s_dim=gd.s_dim)
    

class ModelALife2024(ModelBase):
    """
    Model used in ALife 2024 paper.
    - Simple info gathering.
    - Graph structure is updated first, then neighbourhood info is grathered again before updating node states.
    """

    def __init__(self, s_dim):
        self.agg_state = AggState(direction='both',cat_root=True, renorm='maxabs')
        self.slp_structure = MLP([s_dim*3, 15], activations=[None])
        self.slp_state = MLP([s_dim*3, s_dim],activations=[onehot])
        self.has_params = [self.slp_state, self.slp_structure]

    def __call__(self, gd: GraphDef) -> GraphDef:
        agg1 = self.agg_state(gd.A, gd.S)
        out = self.slp_structure(agg1)
        action = onehot(out[:,:3])
        splitflags = out[:,3:]
        A_plus = graph_update(gd.A, splitflags)
        S_plus = state_update(gd.S, gd.S) # intermediate step: new nodes get same state as parent
        (A_minus, S_minus) = action_update(A_plus, S_plus, action)
        agg2 = self.agg_state(A_minus, S_minus) # final state update
        S_new = self.slp_state(agg2)
        nid_minus = nid_update(gd.nid, gd.tstep+1, action)
        return GraphDef(A=A_minus, S=S_minus, s_one_hot=True, s_dim=gd.s_dim, nid=nid_minus, tstep=gd.tstep+1)
        #return GraphDef(A=A_minus, S=S_new, s_one_hot=True, s_dim=gd.s_dim)


class ModelALife2025(ModelBase):
    """
    Current state of the art model. 
    - Simple info gathering.
    - Graph structure and state are updated at the same time.
    - Separate MLPs for node actions, states, and split types; 
    the number of hidden layers in each can be specified (default 0)
    """

    def __init__(self,s_dim, action_hidden_layers=[], state_hidden_layers=[], splits_hidden_layers=[]):
        self.agg_state = AggState(direction='both', cat_root=True, renorm='maxabs')
        # These are temp arbitrary choices for MLP layer sizes.
        self.mlp_action = MLP([s_dim*3,*action_hidden_layers,3], activations=[np.tanh]*len(action_hidden_layers)+[onehot])
        self.mlp_state = MLP([s_dim*3,*state_hidden_layers,s_dim], activations=[np.tanh]*len(state_hidden_layers)+[onehot])
        self.mlp_splits = MLP([s_dim*3,*splits_hidden_layers,12], activations=[np.tanh]*(len(splits_hidden_layers)+1))
        self.has_params = [self.mlp_action, self.mlp_state, self.mlp_splits]

    def __call__(self, gd: GraphDef):
        agg = self.agg_state(gd.A, gd.S)
        action = self.mlp_action(agg)
        newstates = self.mlp_state(agg)
        splitflags = self.mlp_splits(agg)
        A_plus = graph_update(gd.A, splitflags)
        S_plus = state_update(gd.S, newstates)
        (A_minus, S_minus) = action_update(A_plus, S_plus, action)
        nid_minus = nid_update(gd.nid, gd.tstep+1, action)
        return GraphDef(A=A_minus, S=S_minus, s_one_hot=True, s_dim=gd.s_dim, nid=nid_minus, tstep=gd.tstep+1)
    

# dict of all models so that we can load them by string from config files
MODELS: dict[str,ModelBase] = {
    'ModelALife2023': ModelALife2023,
    'ModelALife2024': ModelALife2024,
    'ModelALife2025': ModelALife2025}
