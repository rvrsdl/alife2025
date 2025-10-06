#%%
import numpy as np
import graph_tool.all as gt
import networkx as nx
import matplotlib.pyplot as plt
from dgca.model import GraphDef
#print(f'motifs.py name is {__name__}')

def generate_named_triads() -> dict[str, gt.Graph]:
    """
    Hardcoded version of generate_motifs(3, self_loops=False)
    Returns a dict of names to motifs (in simplest to most complex order)
    Names are from: [[@shellmanMetabolicNetworkMotifs2014]]
    But ordering is that used by graph-tool 
    (sorted according to in-degree sequence, out-degree-sequence, 
    and number of edges (in this order).)
    NB dict order guaranteed in Python 3.7+: 
    https://mail.python.org/pipermail/python-dev/2017-December/151283.html
    """
    out = dict()
    m0 = gt.Graph(3)
    m0.add_edge_list([(1,0),(1,2)])
    out['V-Out'] = m0
    m1 = gt.Graph(3)
    m1.add_edge_list([(0,1),(2,1)])
    out['V-In'] = m1
    m2 = gt.Graph(3)
    m2.add_edge_list([(0,1),(1,2)])
    out['3-Chain'] = m2
    m3 = gt.Graph(3)
    m3.add_edge_list([(0,1),(0,2),(2,1)])
    out['Feed Forward'] = m3
    m4 = gt.Graph(3)
    m4.add_edge_list([(0,1),(1,0),(1,2)])
    out['Mutual Out'] = m4
    m5 = gt.Graph(3)
    m5.add_edge_list([(0,1),(1,0),(2,1)])
    out['Mutual In'] = m5
    m6 = gt.Graph(3)
    m6.add_edge_list([(0,1),(1,2),(2,0)])
    out['3-Loop'] = m6
    m7 = gt.Graph(3)
    m7.add_edge_list([(0,1),(1,0),(0,2),(1,2)])
    out['Regulating Mutual'] = m7
    m8 = gt.Graph(3)
    m8.add_edge_list([(0,1),(1,0),(2,0),(2,1)])
    out['Regulated Mutual'] = m8
    m9 = gt.Graph(3)
    m9.add_edge_list([(0,1),(1,0),(1,2),(2,1)])
    out['Mutual V'] = m9
    m10 = gt.Graph(3)
    m10.add_edge_list([(0,1),(1,0),(1,2),(2,0)])
    out['Mutual and 3-Chain'] = m10
    m11 = gt.Graph(3)
    m11.add_edge_list([(0,1),(1,0),(0,2),(2,0),(1,2)])
    out['Semi-Clique'] = m11
    m12 = gt.Graph(3)
    m12.add_edge_list([(0,1),(1,0),(0,2),(2,0),(1,2),(2,1)])
    out['Clique'] = m12
    return out

def generate_named_triads_nx() -> dict[str, gt.Graph]:
    out = dict()
    out['V-Out'] = nx.DiGraph([(1,0),(1,2)])
    out['V-In'] = nx.DiGraph([(0,1),(2,1)])
    out['3-Chain'] = nx.DiGraph([(0,1),(1,2)])
    out['Feed Forward'] = nx.DiGraph([(0,1),(0,2),(2,1)])
    out['Mutual Out'] = nx.DiGraph([(0,1),(1,0),(1,2)])
    out['Mutual In'] = nx.DiGraph([(0,1),(1,0),(2,1)])
    out['3-Loop'] = nx.DiGraph([(0,1),(1,2),(2,0)])
    out['Regulating Mutual'] = nx.DiGraph([(0,1),(1,0),(0,2),(1,2)])
    out['Regulated Mutual'] = nx.DiGraph([(0,1),(1,0),(2,0),(2,1)])
    out['Mutual V'] = nx.DiGraph([(0,1),(1,0),(1,2),(2,1)])
    out['Mutual and 3-Chain'] = nx.DiGraph([(0,1),(1,0),(1,2),(2,0)])
    out['Semi-Clique'] = nx.DiGraph([(0,1),(1,0),(0,2),(2,0),(1,2)])
    out['Clique'] = nx.DiGraph([(0,1),(1,0),(0,2),(2,0),(1,2),(2,1)])
    return out

milo_ordering = ['V-Out','V-In','3-Chain','Mutual In','Mutual Out','Mutual V',
                 'Feed Forward','3-Loop','Regulated Mutual','Regulating Mutual',
                 'Mutual and 3-Chain','Semi-Clique','Clique']
t = generate_named_triads_nx()
tn = list(t.keys())
gt_to_milo = [tn.index(x) for x in milo_ordering]

class MotifSignificance:
    """
    Just a wrapper callable around gt.motif_significance, 
    but calling for the motif analysis we want.
    Also converts my GraphDef to a gt.graph
    Just for convenience!
    """

    def __init__(self, n_shuffles: int = 500, 
                 p: list[float] = [0.9, 0.8, 0.7]):
        """
        Set up the standard list of motifs we want analysis for.
        (Could allow this to be parameterised).
        """
        self.k = 3
        self.triads = generate_named_triads()
        self.n_shuffles = n_shuffles
        self.p = p

    def __call__(self, g: GraphDef | gt.Graph):
        if type(g)==GraphDef:
            g = g.to_gt()
        gt.remove_self_loops(g)
        gt.motif_significance(g, )
        (motifs, 
        zscores13, 
        gcount13, 
        avgcount13, 
        stdcount13) = gt.motif_significance(g, k=self.k, motif_list=self.triads, 
                                        self_loops=False, n_shuffles=self.n_shuffles,
                                        full_output=True, p=self.p)
        return (zscores13, gcount13, avgcount13, stdcount13)


def get_natural_tsp(name: str, recalc: bool = False) -> np.ndarray:
    lookup = {
        # Translate my short names to the names used in the gt catalogue
        "ecoli": (
            "ecoli_transcription/v1.1",
            18.193266239490832,
            np.array([-0.613, -0.377, -0.313, 0.620, -0.010, -0.015, -0.001, -0.001, -0.000, 0.000, 0.000, 0.000, 0.000])
        ),
        "yeast": (
            "yeast_transcription",
            24.983090564010947,
            np.array([-0.561, -0.453, -0.418, 0.537, -0.008, 0.121, -0.001, 0.040, -0.000, 0.000, 0.040, 0.000, 0.000])
        ),
        "celegans": (
            "celegansneural",
            55.00486133710431,
            np.array([-0.341, -0.364, -0.230, 0.001, 0.145, 0.100, -0.151, 0.552, 0.367, 0.179, 0.079, 0.316, 0.259])
        ),
        "cintestinalis": (
            "cintestinalis",
            56.78274753598695,
            np.array([-0.323, -0.289, -0.242, 0.040, 0.038, 0.068, -0.092, 0.378, 0.313, 0.062, 0.154, 0.350, 0.589])
        )
    }
    if recalc:
        graph = gt.collection.ns[lookup[name][0]]
        gt.remove_self_loops(graph)
        m13 = list(generate_named_triads().values())
        #p= [0.9,0.8,0.7]
        p=1.0 # Do comprehensive search to get canonical values
        res = gt.motif_significance(graph, k=3, n_shuffles=500, p=p, motif_list=m13, full_output=True)
        znorm = np.linalg.norm(res[1])
        tsp = res[1] / znorm
    else:
        print('Returning hard-coded (precalculated) values')
        # Canonical values (gt order)
        znorm = lookup[name][1]
        tsp = lookup[name][2]
    return znorm, tsp

# %%
# Need to do this for the below to work - not sure when
# plt.switch_backend("GTK3Cairo")
def ticklabels_graphs(ax: plt.Axes, to_plot: list[gt.Graph], 
                      xy: str, vpos: gt.VertexPropertyMap | None = None, 
                      **kwargs) -> None:
    """
    Set the X and/or Y tick labels to graphs.
    Good for plotting motif counts etc.
    """
    xl = ax.get_xlim()
    yl = ax.get_ylim()
    xrange = abs(xl[1] - xl[0])
    yrange = abs(yl[1] - yl[0])
    for i,g in enumerate(to_plot):
        if 'x' in xy:
            #left, bottom, width, height
            xlab_ax = ax.inset_axes([i*(1/xrange), -1/xrange, 1/(xrange+1), 1/(xrange+1)])
            xlab_ax.set_axis_off()
            gt.graph_draw(g, pos=vpos, mplfig=xlab_ax, **kwargs)
        if 'y' in xy:
            ylab_ax = ax.inset_axes([-1/xrange, i*(1/xrange), 1/xrange, 1/xrange])
            ylab_ax.set_axis_off()
            gt.graph_draw(g, pos=vpos, mplfig=ylab_ax, **kwargs)
    if 'x' in xy:
        ax.set_xticklabels([]) # remove original xtick_labels
    if 'y' in xy:
        ax.set_yticklabels([]) # remove original xtick_labels

def xticklabels_13motifs(ax, fit_view: bool = True, ink_scale: float = 1.5, **kwargs) -> None:
    """
    Wrapper around the above seting lots of the params for us.
    Set gt_order=True to get these back in the order 
    that gt_motif_significance outputs them!
    NB Now in gt order anyway!
    """
    m13 = list(generate_named_triads().values())
    # if gt_order:
    #     m13 = gt_order_motifs(3, motifs=m13)
    pmap = m13[0].new_vertex_property("vector<double>")
    pmap.set_2d_array(np.array([[0,1,2],[1,0,1]]))
    #plt.switch_backend("GTK3Cairo")
    ticklabels_graphs(ax, m13, 'x',vpos=pmap, fit_view=fit_view, ink_scale=ink_scale, **kwargs)

def motif_sort(order: str):
    """
    Returns the motif names in the order used by different publications:
    - graph-tool
    - milo @miloSuperfamiliesEvolvedDesigned2004, @shellmanMetabolicNetworkMotifs2014
    - eom @eomExploringLocalStructural2006
    """
    if order in ('graph-tool','gt'):
        out = ['V-Out', 'V-In', '3-Chain', 'Feed Forward', 
               'Mutual Out', 'Mutual In', '3-Loop', 'Regulating Mutual', 
               'Regulated Mutual', 'Mutual V', 'Mutual and 3-Chain', 
               'Semi-Clique', 'Clique']
    elif order in ('milo','shellman'):
        out = ['V-Out', 'V-In', '3-Chain', 'Mutual In', 'Mutual Out',
                'Mutual V', 'Feed Forward','3-Loop', 'Regulated Mutual',
                'Regulating Mutual', 'Mutual and 3-Chain', 
               'Semi-Clique', 'Clique']
    elif order in ('eom'):
        out = ['V-Out', '3-Chain', 'Mutual Out', 'V-In', 'Feed Forward',
               'Regulating Mutual','Mutual In', 'Mutual V', '3-Loop', 
               'Mutual and 3-Chain', 'Regulated Mutual',
               'Semi-Clique', 'Clique'] 
    else:
        raise ValueError('Unrecosgnised value for order param')
    return out

def plot13motifs(order: str='graph-tool', nrows: int = 2):
    """
    For the paper I did:
    f = plot13motifs(order='milo',nrows=1)
    f.savefig('13TriadsMiloOrder2.pdf')
    """
    m13dict = generate_named_triads()
    pmap = m13dict['V-Out'].new_vertex_property("vector<double>")
    pmap.set_2d_array(np.array([[0,1,2],[0,1,0]]))
    plt.switch_backend("GTK3Cairo")
    ncols = -(13//-nrows)
    fig, axs = plt.subplots(nrows=nrows, ncols=ncols, figsize=(ncols*2,nrows*2), constrained_layout=True)
    axs = axs.flatten()
    for i, k in enumerate(motif_sort(order)): #g, a in zip(m13dict.keys(), axs):
        gt.graph_draw(m13dict[k], pos=pmap, mplfig=axs[i])
        title_y = 1 #1 if i<7 else -0.2
        if len(k)<=12:
            triad_name= k
        else:
            triad_name = k.replace(' ','\n',1)
        axs[i].set_title(f'{i+1}: {triad_name}', y=title_y, fontsize=22)
        axs[i].set_xticks([])
        axs[i].set_yticks([])
        axs[i].set_axis_off()
    for j in range(i+1,len(axs)):
        axs[j].remove()
    #fig.suptitle('The 13 Triads')
    print(f'Triads shown in {order} order')
    #plt.show(block=True)
    return fig

# %%
def plot13motifs2(nrows=3, order='milo'):
    """
    Eventually used this which worked
    """
    m13 = generate_named_triads_nx()
    pos = {0: [0,1], 1: [1,0.3], 2: [2,1]}

    ncols = -(13//-nrows)
    fig, axs = plt.subplots(nrows=nrows, ncols=ncols, figsize=(ncols*2,nrows*2), constrained_layout=False)
    axs = axs.flatten()
    for i,k in enumerate(motif_sort(order)):
        
        nx.draw_networkx(m13[k], pos, ax=axs[i], width=3, with_labels=False, arrowstyle='-|>',     # Classic arrow style
        arrowsize=20)
        if len(k)<=12:
            triad_name= k
        else:
            triad_name = k.replace(' ','\n',1)
        axs[i].set_title(f'{i+1}: {triad_name}', fontsize=18)
        axs[i].set_axis_off()
    for j in range(i+1,len(axs)):
            axs[j].remove()
    fig.tight_layout()
    fig.savefig('TriadsMiloOrder.pdf')
