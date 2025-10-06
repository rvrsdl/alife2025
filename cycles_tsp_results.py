"""
Various ad-hoc plotting code for the results.
N.B. this was run interactively, not as a script.
"""
#%%
import os
import tomllib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from dgca.model import MODELS, ModelBase, GraphDef, run_dgca
from dgca.motifs import generate_named_triads, generate_named_triads_nx, get_natural_tsp, gt_to_milo
from dgca.simplesearch import Genome, load_results, non_dominated_fronts
from dgca.cycles import make_transition_graph, detect_cycles, plot_transition_graph_tikz, plot_transition_graph_nx
from dgca.plotting import draw_graph
import networkx as nx
from cycles_tsp_experiment import cycles_tsp_diff
import graph_tool.all as gt

MAX_GENS = 30
# %%
# Define results files to use
results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
experiments = {'SOO': {'timestamp': '20250410_221736'},
               'MOO': {'timestamp': '20250410_230003'}
}
experiments['SOO']['jsonl_fn'] = os.path.join(results_dir, 'cycles_tsp_' + experiments['SOO']['timestamp'] + '.jsonl')
experiments['SOO']['config_fn'] = os.path.join(results_dir, 'cycles_tsp_' + experiments['SOO']['timestamp'] + '.toml')
experiments['MOO']['jsonl_fn'] = os.path.join(results_dir, 'cycles_tsp_' + experiments['MOO']['timestamp'] + '.jsonl')
experiments['MOO']['config_fn'] = os.path.join(results_dir, 'cycles_tsp_' + experiments['MOO']['timestamp'] + '.toml')
#%%
# Load results data

for k,v in experiments.items():
    scores, genomes = load_results(v['jsonl_fn'])
    scores = np.array(scores) # shape: (generation, individual, feature)
    print(f'{len(genomes)} generations done. Limiting to {MAX_GENS}')
    scores = scores[:MAX_GENS]
    genomes = genomes[:MAX_GENS]
    v['scores'] = scores
    v['genomes'] = genomes
    df_list = []
    best_gen, best_i = np.unravel_index(np.argmax(scores[:,:,2]), scores[:,:,2].shape)
    for gen in range(scores.shape[0]):
        if gen==0:
            retained = np.array([False]*scores.shape[1])
        else:
            retained = np.isin(genomes[gen], genomes[gen-1])
        is_best = np.zeros_like(scores[gen,:,2])
        if gen==best_gen:
            is_best[best_i] = 1
        group_df = pd.DataFrame({
            'generation': gen + 1, 
            'scores': scores[gen,:,2],
            'retained': retained,
            'best': is_best
        })
        df_list.append(group_df)
    df = pd.concat(df_list, ignore_index=True)
    v['df'] = df

#%% ------------------------------------------------------------------------------------------------------
# FIGURES 3 & 4

# Swarm plot showing MSP MAD for individuals in each generateion

do = 'MOO'
plt.figure(figsize=(8, 5))
sns.set_style("whitegrid")

stripplot = sns.stripplot(data=experiments[do]['df'],
                          x='generation', y='scores', 
                          #hue='retained', # colour individuals retained from prev generation differently
                          jitter=True, alpha=0.6, size=4)
# Also plot line showing best per generation
best_line = np.max(experiments[do]['scores'][:,:,2],axis=1)
best_line[best_line<0] = np.nan
plt.plot(best_line) 
# Also plot highlight best individual
# Also highlight best individual
scores = experiments[do]['scores']
best_gen, best_i = np.unravel_index(np.argmax(scores[:,:,2]), scores[:,:,2].shape)
plt.plot(best_gen,scores[best_gen,best_i,2],color='tab:orange',marker='*',markersize=15)
plt.ylim([0,0.45])
plt.ylabel('MSP Mean Absolute Difference')
plt.xlabel('Generation')
plt.title('MSP Mean Absolute Difference for Individuals in Each Generation')
#plt.show()
plt.savefig(f'{do}_generations.pdf')
#%% ------------------------------------------------------------------------------------------------------
# NOT USED

# Plot correlation between MSP MAD and num_cycles, avg_cycle_len
# (not used in ALife paper)

scores = experiments['SOO']['scores']
fig, axs = plt.subplots(ncols=2, nrows=3, figsize=(10,15), layout='tight')
axs = axs.ravel()
# Choose 6 generations evenly spaced throughout the run.
plot_gens = np.ceil(np.linspace(5,scores.shape[0]-1,6)).astype(int).tolist()
for idx, gen in enumerate(plot_gens):
    xdat = scores[gen,:,0] # num_cycles
    ydat = scores[gen,:,2] # tsp diff
    xdat = xdat[ydat>0]
    ydat = ydat[ydat>0]
    axs[idx].scatter(xdat, ydat)
    axs[idx].set_ylim([0,0.37])
    axs[idx].set_xlim([0,350])
    axs[idx].set_title(f'Generation {gen}')
    axs[idx].set_xlabel('Number of cycles')
    axs[idx].set_ylabel('MSP difference')
    axs[idx].grid(True)
fig.show()

# Same for cycle length vs tsp_diff
fig, axs = plt.subplots(ncols=2, nrows=3, figsize=(10,15), layout='tight')
axs = axs.ravel()
for idx, gen in enumerate(plot_gens):
    xdat = scores[gen,:,1] # cycle_length
    ydat = scores[gen,:,2] # tsp diff
    xdat = xdat[ydat>0]
    ydat = ydat[ydat>0]
    if len(xdat)<2:
        continue
    axs[idx].scatter(xdat, ydat)
    # Calculate the line of best fit (linear regression)
    # slope, intercept, r_value, p_value, std_err = stats.linregress(xdat, ydat)
    # line_x = np.array([min(xdat), max(xdat)])
    # line_y = slope * line_x + intercept
    # axs[idx].plot(line_x, line_y, color='red', linewidth=2, 
    #      label=f'Line of Best Fit: y = {slope:.2f}x + {intercept:.2f}')
    # # Add the R-squared value to the plot
    # axs[idx].text(0.05, 0.95, f'R² = {r_value**2:.3f}', transform=plt.gca().transAxes, 
    #      fontsize=12, verticalalignment='top')
    axs[idx].set_ylim([0,0.37])
    axs[idx].set_xlim([0,100])
    axs[idx].set_title(f'Generation {gen}')
    axs[idx].set_xlabel('Avg Cycle Length')
    axs[idx].set_ylabel('MSP difference')
    axs[idx].grid(True)
fig.show()

#%% ------------------------------------------------------------------------------------------------------
# FIGURE 5
# Find the best individual for MSP MAD and run that genome again (to generate transition graph etc)
do = 'MOO'
scores = experiments[do]['scores']
genomes = experiments[do]['genomes']
best_gen, best_i = np.unravel_index(np.argmax(scores[:,:,2]), scores[:,:,2].shape)
print(f'Best gen: {best_gen+1}, individual: {best_i}')
best_genome_b64 = genomes[best_gen][best_i]

with open(experiments[do]['config_fn'], "rb") as f:
    CFG = tomllib.load(f)
# Initialise seed graph, model and genome
SEED_GRAPH = GraphDef(A=np.array(CFG['seed_graph']['A']), 
                S=np.array(CFG['seed_graph']['S']), 
                s_dim=CFG['seed_graph']['nstates'])
MODEL: ModelBase = MODELS[CFG['model']['type']](s_dim=SEED_GRAPH.s_dim, **CFG['model']['params'])
base_genome = Genome.from_model(MODEL, 
                cross_rate=CFG['ga']['cross_rate'], 
                mut_rate=CFG['ga']['mut_rate'], 
                cross_how=CFG['ga']['cross_how'])
genome = base_genome.decode(best_genome_b64, dtype = np.float64)
MODEL.set_params(genome.data, flat=True)

# Now run the same function we use in the GA, but return all the internal info
info = cycles_tsp_diff(genome.data, return_all=True, verbose=2,
                       model=MODEL, seed_graph=SEED_GRAPH,
                       graph_min_size=CFG['conditions']['graphs']['size']['min'],
                       graph_max_size=CFG['conditions']['graphs']['size']['max'],
                       graph_min_density=CFG['conditions']['graphs']['density']['min'],
                       graph_max_density=CFG['conditions']['graphs']['density']['max'],
                       check_n_tsps=CFG['conditions']['graphs']['check_tsps'],
                       motif_shuffles=CFG['motif_significance']['n_shuffles'],
                       motif_p=CFG['motif_significance']['p'],
                       triads=list(generate_named_triads().values())
                       )
print(info)
# %%
# Create the graph-state transition graph for this individual
G = make_transition_graph(info['archive'], 
                                    only_attractors=True, # only keep graph-states which are part of attractor cycles.
                                    inner_graph_nx=True)
G = nx.DiGraph(G)
# Find graph-states on cycles
cyc_dict, H = detect_cycles(G)
on_cycle = set().union(*cyc_dict.values())
# Colour the dividing nodes blue.
node_colors = []
border_colors = []
border_thickness = []
for node in G.nodes():
    if G.out_degree(node) > 1:
        # Make dividing nodes green
        node_colors.append('#D5E8D4')
        border_colors.append('#82B366')
        border_thickness.append(1)
    elif node in on_cycle:
        # Make nodes on cycle blue
        node_colors.append('#DAE8FC')
        border_colors.append('#6C8EBF')
        border_thickness.append(1)
    elif len(set(G.predecessors(node)).intersection(on_cycle))>0:
        # Make nodes just off cycle yellow
        node_colors.append('yellow')
        border_colors.append('yellow')
        border_thickness.append(1)
    else:
        # Make other nodes red
        node_colors.append('red')
        border_colors.append('red')
        border_thickness.append(1)
    if node in info['tsp_graph_ids']:
        border_colors[-1]= '#de1d7d'
        border_thickness[-1] = 2.5
    elif node == 0:
        border_colors[-1]= '#0011ad'
        border_thickness[-1] = 2.5
    
inner_sizes = {n: d['inner'].number_of_nodes() for n,d in G.nodes(data=True)}
# Make node diameters proportional to square root of num nodes (so area is directly proportional to num nodes)
plot_sizes = [(d['inner'].number_of_nodes()**0.5)*250 for n,d in G.nodes(data=True)]

# Draw the graph
pos = nx.kamada_kawai_layout(G) # This is a good starting layout but leads to some congestion
pos = nx.arf_layout(G,pos=pos) # This spreads it out a bit

plt.figure(figsize=(12, 12))
nx.draw(G, pos, 
        with_labels=True, 
        node_color=node_colors,
        edgecolors = border_colors,
        linewidths = border_thickness,
        node_size=plot_sizes,
        font_size = 14,
        connectionstyle="arc3,rad=0.1",
        arrows=True,
        arrowsize=14,
        arrowstyle="->",
        width=1.5)
# highlight the nodes for which we will be showing the MSP with a red outline
nx.draw_networkx_nodes(G, pos,
                       nodelist=info['tsp_graph_ids'],
                       node_color=[node_colors[i] for i in info['tsp_graph_ids']],
                       edgecolors='#de1d7d',
                       linewidths=2.5,
                       node_size=[plot_sizes[i] for i in info['tsp_graph_ids']])
plt.show()
# Actually I ended up using the tikz version below so that I could manually shift some nodes to make things clearer.

#%%
# TikZ version of the same transition graph
from network2tikz import plot

# Use some custom colours for normal and dividing graph-states
node_colors = []
for node in G.nodes():
    if G.out_degree(node) > 1:
        node_colors.append('ColourDivide')
    elif node in on_cycle:
        node_colors.append('ColourNormal')

# circle areas again proportional to num nodes in each graph-state
node_sizes = [(d['inner'].number_of_nodes()**0.5)*0.08 for n,d in G.nodes(data=True)]
plot(G,filename='MOO_best_transition.tex',layout=pos, 
     node_color=node_colors, 
     node_size=node_sizes,
     edge_width=1,
     canvas=(14,14),
     node_label=[str(n) for n in G.nodes()],
     node_label_position=['left' if k<0.35 else 'center' for k in node_sizes ],
     node_label_distance=2,
     edge_curved=0.1)

#Then paste in this at the top of the tex file to define our colours:
# \usepackage{xcolor}
# \definecolor{ColourNormal}{HTML}{DAE8FC}
# \definecolor{ColourDivide}{HTML}{D5E8D4}

# %%
# Draw the actual graph-states we have chosen to analyse
gid0, gid1 = info['tsp_graph_ids']
draw_graph(info['archive'].graphs[gid0],
           save_to_file=f'best_{experiments['MOO']['timestamp']}_g{gid0}.pdf')
draw_graph(info['archive'].graphs[gid1],
           save_to_file=f'best_{experiments['MOO']['timestamp']}_g{gid1}.pdf')

# %%
# Plot the Motif Significance Profile for graph-states
fig, ax = plt.subplots(1,1, figsize=(9,3.6))
x = range(1,14)
latex_orange = '#FF8000'
latex_purple = '#91004B'
ax.plot(x, info['tsps'][0][gt_to_milo],marker='o',color=latex_orange,label=f'Graph-state {info['tsp_graph_ids'][0]}')
ax.plot(x, info['tsps'][1][gt_to_milo], marker='s',color=latex_purple, label=f'Graph-state {info['tsp_graph_ids'][1]}')
ax.set_xticks(x)
ax.set_xlabel('Triad ID')
ax.set_ylabel('Normalised Z-Score')
ax.set_title('Motif Significance Profiles of Largest Graph-States')
ax.legend()
ax.grid(True)

# Underneath the x-axis ticks, plot mini graphs showing what each triad is.
m13 = list(generate_named_triads_nx().values())
m13 = [m13[ix] for ix in gt_to_milo]
pos = {0: [0,1], 1: [1,0.3], 2: [2,1]}

xl = ax.get_xlim()
xrange = abs(xl[1] - xl[0])
insets = []
for i,g in enumerate(m13):
    #left, bottom, width, height
    xlab_ax = ax.inset_axes([i+0.5, -0.95, 0.9, 0.17], transform=ax.transData)
    xlab_ax.set_axis_off()
    nx.draw_networkx(g, pos, ax=xlab_ax, node_size=50, with_labels=False)
    insets.append(xlab_ax)
fig.subplots_adjust(bottom=0.22)

fig.savefig('MSP_MAD_individual.pdf',bbox_extra_artists=insets)
#fig.show()

#%% ------------------------------------------------------------------------------------------------------
# TARGET MSPs (EXPERIMENT 3)

# Load the results
experiment = 'cycles_tsp_20250413_154117'
results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
jsonl_fn = os.path.join(results_dir, experiment + '.jsonl')
config_fn = os.path.join(results_dir, experiment + '.toml')
scores, genomes = load_results(jsonl_fn)
scores = np.array(scores)
scores.shape
scores = scores[:MAX_GENS]
genomes = genomes[:MAX_GENS]
# %%
# Line plot showing the best individual in each gen based on average score
best_indiv_scores = []
scores[scores==np.inf] = np.nan
scores_nonan = np.nan_to_num(scores,nan=1)
for gen in range(scores.shape[0]):
    besti = np.nanargmin(np.nanmean(scores_nonan[gen, :,-2:], axis=1))
    best_indiv_scores.append(scores[gen,besti,-2:])
best_indiv_scores = np.vstack(best_indiv_scores)
plt.plot(best_indiv_scores[:,0])
plt.plot(best_indiv_scores[:,1])
#%% ------------------------------------------------------------------------------------------------------
# FIGURE 6a
# Swarm plot showing MSP MAD for individuals in each generation
df_list = []
for i in range(scores.shape[0]):
    if i==0:
        retained = np.array([False]*scores.shape[1])
    else:
        retained = np.isin(genomes[i], genomes[i-1])
    group_df = pd.DataFrame({
        'Generation': i + 1, 
        'tsp_mad1': scores[i,:,-2],
        'tsp_mad2': scores[i,:,-1],
        'retained': retained
    })
    df_list.append(group_df)
df = pd.concat(df_list, ignore_index=True)

fig, axs = plt.subplots(2,1, figsize=(7,6), layout='tight')
sns.set_style("whitegrid")

stripplot = sns.stripplot(data=df, ax=axs[0],
                          x='Generation', y='tsp_mad1', 
                          #hue='retained', # colour individuals retained from prev generation differently
                          jitter=True, alpha=0.6, size=4)
axs[0].plot(best_indiv_scores[:,0])
axs[0].set_ylim([0,0.4])
#axs[0].set_xlim([0.5,scores.shape[0]+0.5])
axs[0].set_title('E.Coli GRN MSP MAD')
axs[0].set_ylabel('MSP MAD')
stripplot = sns.stripplot(data=df, ax=axs[1],
                          x='Generation', y='tsp_mad2', 
                          #hue='retained', # colour individuals retained from prev generation differently
                          jitter=True, alpha=0.6, size=4)
axs[1].plot(best_indiv_scores[:,1])
axs[1].set_ylim([0,0.4])
axs[1].set_xlim(axs[0].get_xlim())
#axs[].set_xlim([0.5,scores.shape[0]+0.5])
axs[1].set_title('C.Elegans NN MSP MAD')
axs[1].set_ylabel('MSP MAD')
fig.savefig('MSP_targets_results.pdf')
fig.show()
#%% ------------------------------------------------------------------------------------------------------
# NOT USED
# Show the two MSP objectives on a scatter plot 
# - each generation in a different colour, surrounded by a convex hull
from scipy.spatial import ConvexHull
scores2 = np.nan_to_num(scores,nan=0.300,posinf=0.300, neginf=0.300)
scores2 = scores
fig, ax = plt.subplots(1,1, figsize=(8,8), layout='tight')
colors = ['tab:blue','tab:orange','tab:green','tab:red','tab:purple']
markers = ['o','x','+']
sizes = [60,40,20,10]
sizes=[40,35,30,25]
for ix, gen in enumerate([29,14,9]):
    ax.scatter(x=scores2[gen,:,-2], y=scores2[gen,:,-1], c=colors[ix], s=sizes[ix],marker=markers[ix],label=f'Generation {gen+1}')
    points = scores2[gen,:,-2:]
    points = points[~np.any(np.isnan(points),axis=1),:]
    hull = ConvexHull(points)
    hull_points = points[hull.vertices]
    ax.fill(hull_points[:, 0], hull_points[:, 1], color=colors[ix], alpha=0.2)
ax.legend()
ax.set_xlabel('E.Coli GRN MSP MAD')
ax.set_ylabel('C.Elegans NN MSP MAD')
ax.set_title('Scores for the two MSP objectives for selected generations')
fig.savefig('MSP_scatter.pdf')

#%% ------------------------------------------------------------------------------------------------------
# FIGURE 6B
# Pareto fronts for the the MSP objectives for selected generations
fig, ax = plt.subplots(1,1, figsize=(4,4), layout='tight')
for gen in [4,9,14,29]:
    #ax.scatter(x=scores2[gen,:,-2], y=scores2[gen,:,-1])
    _, ndf = non_dominated_fronts(scores2[gen,:,-2:])
    pareto_points = scores2[gen,ndf[0],-2:] # points in first non-dominated front (ie. pareto)
    pareto_points = pareto_points[~np.any(np.isnan(pareto_points),axis=1),:] # remove points with nan in either dimension
    pareto_points = pareto_points[np.argsort(pareto_points[:,0]),:] # sort points by x value for plotting line
    #pareto_points = np.vstack(([pareto_points[0,0],99], pareto_points, [99,pareto_points[-1,1]]))
    k = ax.plot(pareto_points[:,0],pareto_points[:,1],marker='x',label=f'Generation {gen+1}')
    ax.annotate(f'Generation {gen+1}', xy=np.mean(pareto_points,axis=0)+0.002, xycoords='data', fontsize=12, color=k[-1].get_color())
ax.set_xlabel('E.Coli GRN MSP MAD')
ax.set_ylabel('C.Elegans NN MSP MAD')
ax.set_title('Pareto Fronts for two MSP MAD Objectives')
fig.savefig('pareto_msp_mad.pdf')
# %%
# Find the best individual over whole run
tsp2_avg = np.nanmean(scores_nonan[:,:,-2:], axis=2)
best_gen, best_i = np.unravel_index(np.argmin(tsp2_avg), tsp2_avg.shape)
best_scores = scores[best_gen, best_i, -2:]
best_genome_b64 = genomes[best_gen][best_i]
print(f'Best gen: {best_gen}, individual: {best_i}')
# %% Load the genome for that individual and run it.
with open(config_fn, "rb") as f:
    CFG = tomllib.load(f)
# Initialise seed graph, model and genome
SEED_GRAPH = GraphDef(A=np.array(CFG['seed_graph']['A']), 
                S=np.array(CFG['seed_graph']['S']), 
                s_dim=CFG['seed_graph']['nstates'])
MODEL: ModelBase = MODELS[CFG['model']['type']](s_dim=SEED_GRAPH.s_dim, **CFG['model']['params'])
base_genome = Genome.from_model(MODEL, 
                cross_rate=CFG['ga']['cross_rate'], 
                mut_rate=CFG['ga']['mut_rate'], 
                cross_how=CFG['ga']['cross_how'])
genome = base_genome.decode(best_genome_b64, dtype = np.float64)
MODEL.set_params(genome.data, flat=True)

# Now run the same function we use in the GA, but return all the internal info
info = cycles_tsp_diff(genome.data, return_all=True, verbose=2,
                       model=MODEL, seed_graph=SEED_GRAPH,
                       graph_min_size=CFG['conditions']['graphs']['size']['min'],
                       graph_max_size=CFG['conditions']['graphs']['size']['max'],
                       graph_min_density=CFG['conditions']['graphs']['density']['min'],
                       graph_max_density=CFG['conditions']['graphs']['density']['max'],
                       check_n_tsps=CFG['conditions']['graphs']['check_tsps'],
                       motif_shuffles=CFG['motif_significance']['n_shuffles'],
                       motif_p=CFG['motif_significance']['p'],
                       target_tsps=list(CFG['target_tsps'].values()),
                       do_own_tsp_diff=False,
                       triads=list(generate_named_triads().values())
                       )
print(info)
#%% ------------------------------------------------------------------------------------------------------
# FIGURE 7
# Plot the two MSPs of the selected graph-states generated by the best individual, vs the two target MSPs
_, ecoli_tsp = get_natural_tsp('ecoli')
_, celegans_tsp = get_natural_tsp('celegans')
x =list(range(1,14))
fig, axs = plt.subplots(2,1,figsize=(6,6), layout='tight')


axs[0].plot(x, ecoli_tsp[gt_to_milo],'b-o', label='E.Coli GRN MSP')
axs[0].plot(x, info['tsps'][1][gt_to_milo],'r--x', label='Best Individual')
axs[0].set_xticks(x)
axs[0].set_xlabel('Triad ID')
axs[0].set_ylabel('Normalised Z-Score')
axs[0].legend()
axs[0].set_title(f'Best Individual vs E.Coli GRN (MSP MAD: {info['target_min_tsp_diff'][0]:.2f})')

axs[1].plot(x, celegans_tsp[gt_to_milo],'b-o', label='C.Elegans NN MSP')
axs[1].plot(x, info['tsps'][0][gt_to_milo],'r--x', label='Best Individual')
axs[1].set_xticks(x)
axs[1].set_xlabel('Triad ID')
axs[1].set_ylabel('Normalised Z-Score')
axs[1].legend()
axs[1].set_title(f'Best Individual vs C.Elegans (MSP MAD: {info['target_min_tsp_diff'][1]:.2f})')
fig.savefig('Best_individual_MSPs_vs_targets.pdf')

