"""
This module contains various utility functions for measuring and plotting hypercycles,
including outputting TiKz plots.
"""
#%%
from typing import Callable
import textwrap
import networkx as nx
from itertools import combinations, product
import numpy as np
import graph_tool.all as gt
import network2tikz as n2t
import matplotlib.pyplot as plt
from tqdm import tqdm
from functools import partial
from dgca.model import GraphDef, run_dgca, ModelALife2025, Archive
from dgca.plotting import draw_graph
from dgca.motifs import generate_named_triads


HAS_PYGRAPHVIZ = True
try: 
    import pygraphviz # type: ignore
except:
    HAS_PYGRAPHVIZ = False

#%%
def draw_multigraph_nx(G: nx.MultiDiGraph, node_labels: dict[int,str] | None = None) -> None:
    """
    Draws a NetworkX MultiDiGraph.
    This stops parallel edges overlapping by giving each one a bigger curve.
    https://stackoverflow.com/questions/15053686/networkx-overlapping-edges-when-visualizing-multigraph

    Args:
        G: [nx.MultiDiGraph](https://networkx.org/documentation/stable/reference/classes/multidigraph.html)
        node_labels: A dictionary of node ids to labels.
    """
    pos = nx.spring_layout(G)
    nx.draw_networkx_nodes(G, pos, node_color = 'r', node_size = 100, alpha = 1)
    if not (node_labels is None):
        nx.draw_networkx_labels(G, pos, node_labels)
    single_egdes = [e for e in G.edges if e[2]==0]
    nx.draw_networkx_edges(G, pos, edgelist=single_egdes, node_size=100,connectionstyle='arc3,rad=0.1')
    ax = plt.gca()
    for e in G.edges:
        if e[2]>0:
            ax.annotate("",
                        xy=pos[e[0]], xycoords='data',
                        xytext=pos[e[1]], textcoords='data',
                        arrowprops=dict(arrowstyle="<-", color="0.5",
                                        shrinkA=5, shrinkB=5,
                                        patchA=None, patchB=None,
                                        connectionstyle="arc3,rad=rrr".replace('rrr',str(0.1*e[2]+0.1)
                                        ),
                                        ),
                        )
    plt.axis('off')
    plt.show()

def make_transition_graph(archive: Archive, 
                          inner_graph_as_node: bool = False,
                          inner_graph_nx: bool = True, 
                          only_attractors: bool = False,
                          empty_graph_selfloop: bool = False) -> nx.MultiDiGraph:
    """
    Creates the overall transition graph.

    Args:
        archive: An `src.dgca.Archive` object containing the record of a run.
        inner_graph_as_node: 
            *True*: Each node is itself an nx.DiGraph, with an attribute "id"
            Use this option for plotting compound graph with NetworkX using `plot_transition_graph_nx`
            (then all the inner node positions can be calculated at the same time as the outer nodes)
            
            *False* (default): Each node is the id number and has an attribute "inner" which contains an nx.DiGraph
            showing the system at that point.
            Use this option for plotting compound graph with TikZ using `plot_transition_graph_tikz`

            
    Returns:
        The overall transition graph as a [nx.MultiDiGraph](https://networkx.org/documentation/stable/reference/classes/multidigraph.html)
    """
    G = nx.MultiDiGraph()
    if inner_graph_nx:
        gdict = {id: g.to_nx() for id,g in archive.graphs.items()}
    else:
        gdict = archive.graphs
    size_dict = {id: g.num_nodes() for id,g in archive.graphs.items()}
    gnar = sorted(zip(archive.time_ids, archive.ids))
    gnar_t = [n[0] for n in gnar]
    gnar_h = [n[1] for n in gnar]
    for h in gnar_h:
        if inner_graph_as_node:
            G.add_node(gdict[h], id=h)
        else:
            G.add_node(h, inner=gdict[h])
    # Work out the edges
    edges = []
    prev_t, prev_h = gnar[0][0], gnar[0][1]
    for t,h in gnar[1:]:
        if t[0]==prev_t[0] and t[1]==prev_t[1]+1: # next step on same level
            #G.add_edge(gdict[prev_h], gdict[h])
            edges.append((prev_h,h))
        elif t[-1]==0: # first step on new level
            origin_idx = gnar_t.index(t[0][:-1])
            #G.add_edge(gdict[gnar_h[origin_idx]], gdict[h])
            edges.append((gnar_h[origin_idx], h))
        if empty_graph_selfloop and ((h,h) not in edges) and size_dict[h]==0: 
                # Zero node graph always goes to iteslf 
                # (technically true but don't necessarily want to show this)
                edges.append((h,h))
        prev_t, prev_h = t, h
    if inner_graph_as_node:
        G.add_edges_from([(gdict[u],gdict[v]) for u,v in edges])
    else:
        G.add_edges_from(edges)
    if only_attractors:
        cyc = nx.simple_cycles(G)
        cyc = set().union(*cyc) # all node ids which are part of an attractor cycle
        G.remove_nodes_from(set(G.nodes)-cyc)
    return G


def plot_transition_graph_nx(G, outer_shape='o',scalefactor=0.1, max_inner_nodes=128) -> None:
    """
    Plot the transition graph using NetworkX.

    N.B. `plot_transition_graph_tikz` has more functionality and is the one I am generally using.

    Args:
        G: The transition graph as an nx.Digraph as produced by `make_transition_graph`
        outer_shape: The shape of each graph state node (default 'o')
        scalefactor: How much the inner graphs should be scaled down by (default 0.1)
        max_inner_nodes: The maimum size of a graph state that will be plotted.
    """
    inner_graphs = list(G.nodes) # will this work?
    #Gpos = nx.spring_layout(G)
    Gpos = nx.circular_layout(G, scale=20)
    nx.draw_networkx_edges(G, pos=Gpos, node_size=5000, node_shape=outer_shape,connectionstyle='arc3,rad=0.1', width=5)
    nx.draw_networkx_nodes(G, pos=Gpos, node_color='b', node_size=5000, alpha=0.5, node_shape=outer_shape)
    ax = plt.gca()
    # for e in G.edges:
    #     ax.annotate("",
    #                 xy=Gpos[e[0]], xycoords='data',
    #                 xytext=Gpos[e[1]], textcoords='data',
    #                 arrowprops=dict(arrowstyle="<-",
    #                                 shrinkA=5, shrinkB=5,
    #                                 patchA=None, patchB=None,
    #                                 connectionstyle="arc3,rad=rrr".replace('rrr',str(0.1*e[2]+0.1)
    #                                 ),
    #                                 ),
    #                 )
    for m in inner_graphs:
        if len(m.nodes)>max_inner_nodes:
            continue
            #TODO: write something in the outer node   
        mpos = nx.spring_layout(m)
        for node in m.nodes():
            mpos[node] = mpos[node]*scalefactor + Gpos[m]
        nx.draw(m, pos=mpos, node_size=20, connectionstyle='arc3,rad=0.1')
    plt.show()


def plot_transition_graph_tikz(G, outer_spacing='auto',
                               inner_node_size=0.75,
                               outer_node_size=6,
                               max_inner_nodes=128,
                               outer_shape='circle',
                               outer_labels = False,
                               inner_layout = 'sfdp',
                               outer_layout = 'circ',
                               filename: str = 'transition.tex'):
    """
    Plot the transition graph using TiKz

    Args:
        G: The transition graph as an nx.Digraph as produced by `make_transition_graph`
        inner_node_size: The size of nodes within a graph state
        outer_node_size: The size of the outer graph state node.
            This actually specifies the clip box diagonal for the inner graph picture.
        max_inner_nodes: The maimum size of a graph state that will be plotted.
        outer_shape: The Shape of each graph state node
        outer_labels: Whether to use letter labels on the outer nodes.
        inner_layout: The layout engine to use for the inner nodes. You must 
            have pygraphviz installed to use anything other than `fr` 
            (Fruchterman-Reingold) or `random`.
        outer_layout: The layout engine to use for the outer node layout.
            Currently can only be one of `circ` ([Circular](https://networkx.org/documentation/stable/reference/generated/networkx.drawing.layout.circular_layout.html)) or `kk` ([Kamada-Kawai](https://networkx.org/documentation/stable/reference/generated/networkx.drawing.layout.kamada_kawai_layout.html))
    
    """
    # Could be handy for superimposing cycles: https://tex.stackexchange.com/questions/531761/draw-curve-over-nodes-in-a-tikz-network
    # eg: \draw [cyan, line width=2pt, double, ->] plot[smooth, tension=1] coordinates {(A.south) (Q.east) (R.north) (A.west)};
    
    #Hpos = nx.spring_layout(H)
    #Hpos = nx.nx_pydot.pydot_layout(H)
    if outer_spacing=='auto':
        if len(G.nodes())<=5:
            outer_spacing = 10
        else:
            outer_spacing = 10 + len(G.nodes())-5
        print(f'Using outer_spacing={outer_spacing}')
    if outer_layout=='circ':
        Gpos = nx.circular_layout(G) #  scale=outer_spacing
    elif outer_layout=='kk':
        Gpos = nx.kamada_kawai_layout(G) # , scale=outer_spacing
    else:
        # might be an graphviz layout
        Gpos = nx.nx_agraph.graphviz_layout(G,prog=outer_layout)
    in_degree = dict(G.in_degree())
    out_degree = dict(G.out_degree())
    cyc = nx.simple_cycles(G)
    cyc = set().union(*cyc) # all node ids which are part of an attractor cycle
    if outer_shape=='rectangle':
        minsz = outer_node_size
    elif outer_shape=='circle':
        minsz = (2*outer_node_size**2)**0.5
    else:
        raise ValueError('outer_shape must be circle or rectangle')
    tikz_str = """
    \\documentclass{standalone}
    \\usepackage{tikz-network}
    \\usepackage{amssymb}
    \\begin{document}

    \\begin{tikzpicture}[remember picture,
    startgraph/.style={<SHAPE>,draw=green,fill=green!20,thick,minimum size=<MINSZ>},
    endgraph/.style={<SHAPE>,draw=gray,fill=gray!20,thick,minimum size=<MINSZ>},
    transient/.style={<SHAPE>,draw=yellow,fill=yellow!20,thick,minimum size=<MINSZ>},
    attractor/.style={<SHAPE>,draw=red,fill=red!20,thick,minimum size=<MINSZ>},
    nullgraph/.style={<SHAPE>,draw=gray,fill=gray!20,thick,inner sep=5pt},
    biggraph/.style={<SHAPE>,draw=cyan,fill=cyan!20,thick,minimum size=<MINSZ>}
    ]
    """.replace("<SHAPE>", outer_shape).replace("<MINSZ>",f'{minsz:.2f}cm')
    tikz_str = textwrap.dedent(tikz_str)
    #inner sep=10pt
    #inner/.style={circle,draw=blue!50,fill=blue!20,thick,inner sep=3pt},
    for id,info in G.nodes(data=True):
        if in_degree[id]==0:
            style = 'startgraph'
        # elif out_degree[id]==0:
        #     # we obviously stopped early here (either too big, too many steps etc.)
        #     # CHANGED: now doing dotted arrow out
        #     style = 'endgraph'
        else:
            style = 'transient'
        if id in cyc:
            style = 'attractor'
        # else:
        #     if only_attractors:
        #         # also remove edges
        #         continue
        num_inner_nodes = len(info['inner'].nodes)
        if num_inner_nodes > max_inner_nodes:
            inner_str = f"\\Huge {num_inner_nodes} nodes"
            #style = 'biggraph'
        elif num_inner_nodes == 0:
            inner_str = "\\Huge $\\varnothing$"
            style = 'nullgraph'
        else:
            inner_str = _inner_tikz(info['inner'], node_size=inner_node_size, 
                                   layout=inner_layout, 
                                   clip=(outer_node_size,outer_node_size))
        label_str = f',label=right:\\Huge {id}' if outer_labels else ''
        node_str = (f"\\node[{style}{label_str}] ({id}) at ({round(Gpos[id][0]*outer_spacing,3)},{round(Gpos[id][1]*outer_spacing,3)})"+"{\n" # 
                    + inner_str
                    + "};\n")
        tikz_str += node_str
        if out_degree[id]==0 and num_inner_nodes>0:
            # we obviously stopped early here (either too big, too many steps etc.)
            # draw a dotted arrow out (to a phantom node) to indicate that more is omitted.
            phantom_node = f"\\node[below=1.5cm of {id}] ({id}z) {{}};\n"
            out_edge = f"\\Edge[Direct,lw=3pt,style={{dashed}}]({id})({id}z)\n"
            tikz_str = tikz_str + phantom_node + out_edge
    parallel_edge_count = dict()
    for u,v,c in G.edges: #c is count (>0 if parallel edge)
        # Loop through once to count parallel edges
        parallel_edge_count[(u,v)] = parallel_edge_count.setdefault((u,v), 0) + 1
    for k,c in parallel_edge_count.items():
        u,v =  k
        # if only_attractors and ((u not in cyc) or (v not in cyc)):
        #     continue
        label_str = f'label={c},fontscale=5,' if c>1 else ''
        selfloop_str = 'bend=15,loopsize=1.5cm,loopshape=25' if u==v else 'bend=-20'
        edge_str = f"\\Edge[{label_str}Direct,lw=3pt,{selfloop_str}]({u})({v})\n"
        tikz_str += edge_str
    tikz_str += "\\end{tikzpicture}\n\\end{document}"
    if filename is None:
        return tikz_str
    else:
        with open(filename,'w') as file:
            file.write(tikz_str)


def _inner_tikz(J: nx.Graph, node_size: float = 0.5, layout: str = 'sfdp', clip: tuple[int,int] = (6,6)):
    """
    Helper function called by `plot_transition_graph_tikz` to generate the TiKz code 
    for inner graphs.
    """
    if len(J.nodes) == 0:
        return '' # Return some symbol (or text) for empty graph
    #cmap = plt.get_cmap('viridis', J.graph['s_dim'])
    #node_colours = [np.floor(np.array(cmap(v)[:3])*255).astype(int).tolist() for k,v in J.nodes('state')]
    # ^ network2tikz doesn't deal with RGB colours
    cmap = {0: 'red', 1: 'green', 2:'blue'} #TODO: could make these more subtle! And what if nstates isn't 3
    node_colours = [cmap[v] for k,v in J.nodes('state')]
    if layout not in ('fr','random'):
        if HAS_PYGRAPHVIZ:
            layout = nx.nx_agraph.graphviz_layout(J,prog=layout)
        else:
            raise ValueError('You must have pygraphviz installed to use this layout')
    n2t.plot(J,'temptikz.tex',layout=layout,
         standalone=False,
         edge_curved=0.1,
         vertex_size=node_size,
         vertex_color=node_colours,
         canvas=clip) # size in cm of the clipbox (6cm is the default - could make smaller)
    with open('temptikz.tex','r') as file:
        tikz_str = file.read()
    return tikz_str


def detect_cycles(G: nx.MultiDiGraph,
                  directed: bool = True) -> tuple[dict[int,set], nx.Graph]:
    """
    Finds cycles in the transition graph and generates the linked-cycle
    graph.
    
    Args:
        G: The transition graph as generated by `make_transition_graph`.

    Returns:
        1. A dict cycle id -> node ids
        2. A higher-level linked-cycle graph (undirected nx.Graph)
    """
    cyc = nx.simple_cycles(G)
    cyc_dict = {i: set(x) for i,x in enumerate(cyc)} # cyc_num -> {graph_state_id}
    # construct a higher-level graph showing which cycles intersect
    higher_level_nodes = list(cyc_dict.keys())
    if directed:
        higher_level_edges = []
        #print('Calculating higher-level edges...')
        for u in higher_level_nodes:
            succ = {x for xs in map(G.successors, cyc_dict[u]) for x in xs} # flatten nested list
            for v in higher_level_nodes:
                if v!=u and cyc_dict[v].intersection(succ):
                    higher_level_edges.append((u,v))
        H = nx.DiGraph()
    else:
        # for undirected edges
        higher_level_edges = [(x,y) for x,y in list(combinations(higher_level_nodes,2)) if cyc_dict[x].intersection(cyc_dict[y])]
        H = nx.Graph()
    for h in higher_level_nodes:
        H.add_node(h, members=list(cyc_dict[h]))
    #H.add_nodes_from(higher_level_nodes)
    H.add_edges_from(higher_level_edges)
    return cyc_dict, H

def invert_cyc_dict(in_dict: dict[int, set[int]]) -> dict[int, set[int]]:
    """
    Inverts the cycle dict so rather than being a map of
    cyc_id -> {graph_ids on this cycle}
    it is:
    graph_id -> {cyc_ids for the cycles this graph is part of}
    """
    out_dict = dict()
    for k, vs in in_dict.items():
        for v in vs:
            out_dict[v] = out_dict.get(v, set()) | {k}
    return out_dict

def detect_cycle_groups(H: nx.Graph | nx.DiGraph) -> tuple[list[set],list[set]]:
    if type(H)==nx.Graph:
        return (list(nx.connected_components(H)),)
    elif type(H)==nx.DiGraph:
        return (list(nx.strongly_connected_components(H)),
                list(nx.weakly_connected_components(H)))
    

#%%
if __name__=='__main__':
    #seed = GraphDef(np.array([[1,1,0],[0,0,1],[1,0,0]]), np.array([[0,0,1],[0,1,0],[1,0,0]]), s_one_hot=True)
    seed = GraphDef(np.array([[0]]), np.array([[0,0,1]]), s_one_hot=True)
    model = ModelALife2025(s_dim=seed.s_dim, action_hidden_layers=[], state_hidden_layers=[], splits_hidden_layers=[])
    archive = run_dgca(model, seed, max_nodes=128, max_steps=32, max_items=32, component_recursive=True, verbose=True)
    #archive.time_ids
    print(list(zip(archive.time_ids, [g.num_nodes() for g in archive.graphs])))
    print(get_features(archive))
    #plot_transition_graph_nx(make_transition_graph(archive, inner_graph_as_node=True),outer_shape='o')
    G = make_transition_graph(archive, inner_graph_as_node=False, only_attractors=False)
    plot_transition_graph_tikz(G,outer_spacing='auto',
                               outer_node_size=5,
                               inner_node_size=0.5,
                               max_inner_nodes=32,
                            outer_shape='circle',
                            outer_layout='circ', ##kk good for complex multi-cycles. circ good for simple
                            inner_layout='neato',
                            filename='test.tex')
# ROUGH WORKING --------------------------------------------
if False:
    G = nx.DiGraph()
    G.add_nodes_from(['A0','A1','A2','A3','A4','A5','A6',
                    'C0','C1','C2','C3','C4','C5','C6',
                    'B0','B1'])
    G.add_edges_from([('A0','A1'),('A1','A2'),('A2','A3'),
                    ('A3','A4'),('A4','A5'),('A5','A6'),
                    ('A6','A0'),('A6','C0'),('C0','C1'),
                    ('C1','C2'),('C2','C3'),('C3','C4'),
                    ('C4','C5'),('C5','C6'),('C6','A0'),
                    ('C6','B0'),('B0','B1'),('B1','B0'),
                    ('B1','C4')])
    nx.draw(G,with_labels=True,pos=nx.spring_layout(G),connectionstyle='arc3,rad = 0.1')

    # %%
    cyc = nx.simple_cycles(G)
    cyc_dict = {i:set(x) for i,x in enumerate(cyc)}
    # construct a higher-level graph showing which cycles intersect
    higher_level_nodes = list(cyc_dict.keys())
    higher_level_edges = [(x,y) for x,y in list(combinations(higher_level_nodes,2)) if cyc_dict[x].intersection(cyc_dict[y])]
    h = nx.Graph()
    h.add_nodes_from(higher_level_nodes)
    h.add_edges_from(higher_level_edges)
    nx.draw(h, with_labels=True)

    #%%
    for g,t in zip(archive.graphs, archive.time_ids):
        draw_graph(g)
        print(t)

    # %%
    G = nx.MultiDiGraph()
    #G = gt.Graph()
    gnar = sorted(zip(archive.time_ids,archive.hashes))
    gnar_t = [n[0] for n in gnar]
    gnar_h = [n[1] for n in gnar]
    G.add_nodes_from(gnar_h)

    prev_t, prev_h = gnar[0][0], gnar[0][1]
    for t,h in gnar[1:]:
        if t[0]==prev_t[0] and t[1]==prev_t[1]+1: # next step on same level
            G.add_edge(prev_h, h)
        elif t[-1]==0: # first step on new level
            origin_idx = gnar_t.index(t[0][:-1])
            G.add_edge(gnar_h[origin_idx], h)
        prev_t, prev_h = t, h

    #nx.draw(G, with_labels=False, connectionstyle='arc3, rad = 0.1')
    sdict = {h:g.num_nodes() for h,g in zip(archive.hashes,archive.graphs)}
    draw_multigraph_nx(G, node_labels=sdict)
    # %%
    gdict = {h:g for h,g in zip(archive.hashes,archive.graphs)}
    ndict = {h:n for h,n in zip(archive.hashes, archive.notes)}
