#%%
import numpy as np
import graph_tool.all as gt
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import networkx as nx
from networkx.drawing.nx_agraph import graphviz_layout
import network2tikz as n2t
#print(f'plotting.py name is {__name__}')

from dgca.model import GraphDef, Archive, states_1d

def get_state_colours(S: np.ndarray, one_hot: bool, cmap_name: str = 'tab10') -> np.ndarray:
    """
    Get consistent colours for each state

    Args:
        S: The n*s state array
        one_hot: bool indicating whether the states should be treated as one-hot.

    Returns:
        N*4 RGBA colour array
    """
    states, max_val = states_1d(S, one_hot)
    cmap = plt.get_cmap(cmap_name) #'viridis'
    state_colours = cmap(states/max_val)
    return state_colours

def draw_graph(gd: GraphDef, 
               pos: gt.VertexPropertyMap | None = None,
               cmap: str = 'tab10',
               colours: np.ndarray | None = None,
               save_to_file: str | None = None,
               node_labels: bool = False):
    """
    Draws a single `src.dgca.GraphDef` object using the graph-tool library.

    Args:
        gd: The `src.dgca.GraphDef` to be plotted
        pos: (Optional) starting node positions for calculating layout.
            Useful to pass in positions of previously plotted graph so that
            nodes don't move too much on each timestep.
    """
    g = gd.to_gt()
    # Deal with node colours
    state_colours = get_state_colours(gd.S, gd.s_one_hot, cmap)
    g.vp['plot_colour'] =  g.new_vertex_property('vector<double>', state_colours)
    g.vp['pos'] = gt.sfdp_layout(g,pos=pos)
    nid_strs = None
    if (gd.nid is not None) and node_labels:
        nid_strs = g.new_vertex_property('string',[str(a) for a in gd.nid])
    gt.graph_draw(g, pos=g.vp.pos, 
                  vertex_fill_color=g.vp.plot_colour, 
                  vertex_text=nid_strs, vertex_text_position=0, vertex_text_rotation=0.0,
                  output=save_to_file)
    if colours is not None:
        # Draw another one with the specified colours
        g.vp['plot_colour'] =  g.new_vertex_property('vector<double>', colours)
        if save_to_file is None:
            second_filename = None
        else:
            second_filename = save_to_file[:-4]+'_clr'+save_to_file[-4:]
        gt.graph_draw(g, pos=g.vp.pos, vertex_fill_color=g.vp.plot_colour, output=second_filename)
    # Should we return the positions used?
    #return g.vp['pos'] # Doesn't work because it is an "orphaned property map"

def draw_graph_nx(gd: GraphDef,
                  pos: dict[tuple, tuple] | None = None,
                  cmap: str = 'tab10',
                  node_labels: str = 'no'):
    g = gd.to_nx(with_nid=True)
    state_colours = get_state_colours(gd.S, gd.s_one_hot, cmap)
    if pos is None:
        pos = graphviz_layout(g, prog='sfdp') # This is what graph-tool uses by default and generally seems best
    else:
        # The above doesn't let us pass in initial positions so we have to use spring
        pos = nx.spring_layout(g, pos=pos)
        #pos = nx.kamada_kawai_layout(g,pos=pos) # This is a good starting layout but leads to some congestion
        pos = nx.arf_layout(g,pos=pos) # This spreads it out a bit
    # Draw
    nx.draw_networkx_nodes(g, pos, node_color=state_colours)
    nx.draw_networkx_edges(g, pos, connectionstyle="arc3,rad=0.1")
    if node_labels=='nid':
        nx.draw_networkx_labels(g, pos)
    elif node_labels=='state':
        nx.draw_networkx_labels(g, pos, 
                                labels={k:v for k,v in zip(gd.nid, gd.S.astype(int).tolist())})
    elif node_labels == 'state1':
        nx.draw_networkx_labels(g, pos, 
                                labels={k:v for k,v in zip(gd.nid, states_1d(gd.S, one_hot=True)[0].tolist())})
    #nx.draw(g, pos, with_labels=True, node_color=state_colours, edge_color='gray')
    plt.show()
    return pos

def draw_graph_tikz(gd: GraphDef,
                filename: str,
                pos: dict[tuple, tuple] | None = None,
                node_labels: str = 'no',
                node_colour: str | np.ndarray = 'state',
                cmap: str = 'tab10',
                # options for drawing as ESN
                edge_wgt: np.ndarray | None = None,
                wgt_labels: bool = False
                ):
    G = gd.to_nx(with_nid=False, edge_wgt=edge_wgt)
    if pos is None:
        pos = nx.kamada_kawai_layout(G, weight=None, ) # This is a good starting layout but leads to some congestion
        pos = nx.arf_layout(G,pos=pos) # This spreads it out a bit
    style = {'edge_width': 1,
             'edge_color': 'black',
             'node_size': 0.5,
             'node_color': node_colour,# single colour for all nodes eg "white"
             'node_label_position': 'left',
             'node_label_distance': 2,
             'edge_curved': 0.1
             }
    if node_colour=='state':
        state_colours = get_state_colours(gd.S, gd.s_one_hot, cmap)
        rgb_colours = np.floor(state_colours[:,:3]*256).astype(int)
        style['node_color'] = [tuple(a) for a in rgb_colours.tolist()]
    if node_labels=='nid':
        style['node_label'] = [str(n) for n in G.nodes()]
    elif node_labels=='state':
        style['node_label'] = [str(a) for a in gd.S.astype(int).tolist()]
    elif node_labels == 'state1':
        style['node_label'] = [str(a[1]['state']) for a in G.nodes(data=True)]
    if edge_wgt is not None:
        raw_wgts = [d['weight'] for u,v,d in G.edges(data=True)]
        wgt_scale_factor = 2.0 / np.max(np.abs(raw_wgts))
        style['edge_width'] = {(u, v): abs(float(d['weight']))*wgt_scale_factor for u, v, d in G.edges(data=True)}
        style['edge_color'] = {(u,v): 'black' if d['weight']>0 else 'red' for u, v, d in G.edges(data=True)}
        if wgt_labels:
            style['edge_label'] = [f'{a:0.2f}' for a in raw_wgts]
            style['edge_label_color'] = style['edge_color']
            style['edge_label_position'] = 'left'
            style['edge_label_distance'] = 0.6
    n2t.plot(G,filename=filename,
        layout=pos, 
        canvas=(6,6), # defaults to this anyway
        **style
        )
    


def plot_space_time(ar: Archive,
                    show_components: bool = False,
                    cmap: str = 'tab10',
                    arrows: bool = True,
                    density_line: bool = False) -> None:
    """
    Plots the uneven space-time diagram. 
    
    Args:
        ar: A `src.dgca.Archive` object (output by `src.dgca.run_dgca`)
        show_components: A bool indicating whether to plot vertical red lines 
            highlighting component divisions.
    """
    state_vecs = [states_1d(ar.graphs[k].S, ar.graphs[k].s_one_hot)[0] for k in ar.ids]
    max_state_val = states_1d(ar.graphs[0].S, ar.graphs[0].s_one_hot)[1]
    if show_components:
        conn_comps = [ar.graphs[k].get_components()[0] for k in ar.ids]
        # now reorder so that connected component nodes are always together
        sortix = _conn_comps_sortix(conn_comps)
        conn_comps = [elm[srt] for elm,srt in zip(conn_comps,sortix)]
        state_vecs = [elm[srt] for elm,srt in zip(state_vecs,sortix)]
        stacked = list(_stack_uneven_multi(state_vecs, conn_comps).values())
        separators = np.cumsum([x.shape[1] for x in stacked])
        separators = separators[:-1]-0.5
        stacked = np.hstack(stacked)
    else:
        stacked = _stack_uneven(list_of_vecs=state_vecs, fill=-99)
        separators = None
    stacked[stacked==-99] = np.nan
    if density_line:
        fig = plt.figure()
        gs = gridspec.GridSpec(1,2, figure=fig, width_ratios=[5, 1])
        ax = fig.add_subplot(gs[0])
        ax2 = fig.add_subplot(gs[1], sharey=ax)
        dens = [ar.graphs[k].density() for k in ar.ids]
        ax2.plot(dens, range(len(dens)), marker='x')
        ax2.invert_yaxis()
    else:
        fig, ax = plt.subplots()
    ax.imshow(stacked, vmin=0, vmax=max_state_val, cmap=cmap)
    if separators is not None:
        ys=[-0.5,stacked.shape[0]-0.5]
        for x in separators:
            plt.plot([x,x], ys, 'r')
    trans_len, attr_len = ar.get_trans_attr_len()
    if arrows:
        # Get the transformation for the axis (for data y) and for axes (for x)
        trans = ax.transData.transform
        inv_trans = ax.transAxes.inverted().transform
        trans_start = 0
        trans_end = len(ar.ids) - 1
        if (attr_len > 0):
            attr_start = ar.ids.index(ar.ids[-1])
            attr_end = len(ar.ids) - 1
            trans_end = attr_start - 0.5
            # Convert y values to axes fraction (0–1)
            y0_axes = inv_trans(trans((0, attr_end)))[1]
            y1_axes = inv_trans(trans((0, attr_start)))[1]
            # Plot arrow using ax.annotate in axes coordinates
            arr1 =ax.annotate(
                '', 
                xy=(1.02, y1_axes),  # just outside the right border
                xytext=(1.02, y0_axes),
                xycoords=('axes fraction', 'axes fraction'),
                arrowprops=dict(arrowstyle='->', lw=2, connectionstyle="bar,fraction=0.1",color='black'),
                clip_on=False
            )
            ax.annotate(f'Attr. ({attr_len})', (1.1, .5), xycoords=arr1, ha='left', va='center',rotation=90,clip_on=False)
        if trans_end > trans_start:
             # Convert y values to axes fraction (0–1)
            y0_axes = inv_trans(trans((0, trans_start)))[1]
            y1_axes = inv_trans(trans((0, trans_end)))[1]
            # Plot arrow using ax.annotate in axes coordinates
            arr2 = ax.annotate(
                '', 
                xy=(1.05, y1_axes),  # just outside the right border
                xytext=(1.05, y0_axes),
                xycoords=('axes fraction', 'axes fraction'),
                arrowprops=dict(arrowstyle='->', lw=2, color='black'),
                clip_on=False
            )
            ax.annotate(f'Trans. ({trans_len})', (1.1, .5), xycoords=arr2, ha='left', va='center',rotation=90,clip_on=False)
    # Generate title with info
    title = '%s; Transient: %d; Attractor: %d' % (ar.behaviour, trans_len, attr_len)
    #    self.get_behaviour_class(), *self.get_trans_attr_len())
    ax.set_title(title)
    ax.set_ylabel('Timesteps')
    ax.set_xlabel('Nodes')

########################################
# Helper functions for plot_space_time #
########################################

def _conn_comps_sortix(conn_comps: list[np.ndarray]) -> list[np.ndarray]:
        """
        Returns sort indices for a list of connected component marker arrays.
        Since graphs can only break up and not rejoin, the last entry will
        be the most broken up. So we should begin by sorting that, then 
        go back up the list sorting earlier arrays, but biasing the sort 
        towards what we already have (by adding prev_sortix/1000 to the 
        flag arrays)
        """
        out = []
        sz = conn_comps[-1].shape[0]
        zz = np.array(range(sz))
        for cc in reversed(conn_comps):
            cc_plus = _add_uneven_vec(cc, zz/1000, fill=0.99)
            sortix = np.argsort(cc_plus)
            out.append(sortix)
            zz = np.zeros(shape=cc.shape[0])
            zz[sortix] = np.array(range(cc.shape[0]))
        return list(reversed(out))

def _add_uneven_vec(vec1: np.ndarray, vec2: np.ndarray, fill: float) -> np.ndarray:
    """
    Add vectors of unven length. The returned vector will be the
    length of vec1, with excess elements of vec2 dropped. If vec1
    is longer, then vec2 will be made up to the correct length by 
    filling with the fill value before addition.
    """
    len1 = vec1.shape[0]
    len2 = vec2.shape[0]
    if len1 == len2:
        # same size so no need to do anything special
        return np.add(vec1, vec2)
    elif len1 < len2:
        # drop extra entries of vec2
        return np.add(vec1, vec2[:len1])
    else:
        # fill vec2 ith fill value
        vec2_fill = np.concatenate((vec2,np.ones(shape=(len1-len2,))*fill))
        return np.add(vec1, vec2_fill)

def _stack_uneven(list_of_vecs: list[np.ndarray], fill: float = np.nan):
    """
    Stacks an list of vectors of unequal length, padding the shorter ones 
    with nans at the right so they are the same size as the biggest.
    For uneven state time diagrams.
    """
    maxlen = max([len(v) for v in list_of_vecs])
    return np.vstack([np.concatenate([v, np.ones((maxlen-len(v),))*fill]) for v in list_of_vecs])

def _stack_uneven_multi(
        vecs: list[np.ndarray],
        grps: list[np.ndarray],
        fill=np.nan) -> dict[int, np.ndarray]:
    grp_nums = np.unique(np.hstack(grps))
    separate = dict()
    for g in grp_nums:
        temp = []
        for vr,gr in zip(vecs, grps):
            temp.append(vr[gr==g])
        separate[g] = _stack_uneven(temp,fill=fill)
    return separate


def add_headers(
    fig,
    *,
    row_headers=None,
    col_headers=None,
    row_pad=1,
    col_pad=5,
    rotate_row_headers=True,
    ylabel=None,
    xlabel=None,
    **text_kwargs
):
    """
    Adds headers to the rows and columns of a matplotlib figure with subplots.
    https://stackoverflow.com/questions/25812255/row-and-column-headers-in-matplotlibs-subplots
    Based on https://stackoverflow.com/a/25814386
    
    Example usage:

    font_kwargs = dict(fontfamily="monospace", fontweight="bold", fontsize="large")
    add_headers(fig, col_headers=col_headers, row_headers=row_headers, **font_kwargs)
    """
    axes = fig.get_axes()

    for ax in axes:
        sbs = ax.get_subplotspec()

        # Putting headers on cols
        if (col_headers is not None) and sbs.is_first_row():
            ax.annotate(
                col_headers[sbs.colspan.start],
                xy=(0.5, 1),
                xytext=(0, col_pad),
                xycoords="axes fraction",
                textcoords="offset points",
                ha="center",
                va="baseline",
                **text_kwargs,
            )

        # Putting headers on rows
        if (row_headers is not None) and sbs.is_first_col():
            ax.annotate(
                row_headers[sbs.rowspan.start],
                xy=(0, 0.5),
                xytext=(-ax.yaxis.labelpad - row_pad, 0),
                xycoords=ax.yaxis.label,
                textcoords="offset points",
                ha="right",
                va="center",
                rotation=rotate_row_headers * 90,
                **text_kwargs,
            )
            if ylabel is not None:
                ax.set_ylabel(ylabel)#, rotation=0, labelpad=ax.yaxis.labelpad + row_pad)

        if sbs.is_last_row() and (xlabel is not None):
            ax.set_xlabel(xlabel)# , labelpad=ax.xaxis.labelpad + col_pad)
# %%
if __name__=='__main__':
    # Some tests
    from dgca import run_dgca, ModelALife2023
    model = ModelALife2023(s_dim=3)
    seed = GraphDef(np.array([[0,1,0],[0,0,1],[1,0,1]]), np.array([[0,0,1],[0,0,1],[1,0,0]]), s_one_hot=True)
    archive = run_dgca(model, seed, max_nodes=256, max_steps=256)
    plot_space_time(archive)
    # Plot last non-empty graph
    draw_graph(archive.graphs[np.where(np.array(archive.get_sizes())>0)[0][-1]])
# %%
