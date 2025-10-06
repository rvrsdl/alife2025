"""
Usage:
If using pixi package/virtual env manager:

`pixi run python cycles_tsp_experiment.py --config ./configs/cycles_tsp.toml`
"""


#%%
import argparse
import tomllib
import os
import shutil
from datetime import datetime
#from functools import partial
import numpy as np
from joblib import cpu_count
import graph_tool.all as gt
from dgca.model import GraphDef, run_dgca, MODELS, ModelBase
from dgca.motifs import generate_named_triads
from dgca.cycles import make_transition_graph, detect_cycles, invert_cyc_dict
from dgca.util import VecFloat, VecInt, MatFloat, timeout
from dgca.simplesearch import Genome, NSGA2, load_results

def find_max_mae_pair[N:int](arrays: list[VecFloat[N]]) -> tuple[tuple[int,int], np.floating]:
    n = len(arrays)
    max_mae = -1
    max_pair = None
    # Only need to check unique pairs (i,j) where i < j
    for i in range(n):
        for j in range(i+1, n):
            # Calculate mean absolute error between arrays[i] and arrays[j]
            mae = np.mean(np.abs(arrays[i] - arrays[j]))
            if mae > max_mae:
                max_mae = mae
                max_pair = (i, j)
    return max_pair, max_mae

def find_min_mae_vs_targets[N:int,F:int,T:int](found: MatFloat[F,N], 
                               targets: MatFloat[T,N],
                               multi_match: bool) -> tuple[VecInt[T], VecFloat[T]]:
    """
    Given a list of F found vectors and T target vectors
    (all of the smae length: N), this returns the T indices
    of the most closely matching found vector to each target.
    It also returns the actual MAEs of these closest matches.
    If multi_match=True, a found vector can be used as the best match 
    for more than one target.
    If multi_match=False, a found vector can be used as the best match
    for only one target. This means that if T>F, you will get T-F NaNs
    in the outputs.
    """
    dists: MatFloat[F,T] = np.vstack([[np.mean(np.abs(f - t)) for t in targets] for f in found])
    if multi_match:
        return np.argmin(dists, axis=0), np.min(dists, axis=0)
    else: # Each found vector can only be used once
        #Initialise outputs
        out_idx, out_mae = np.empty((len(targets),)), np.empty((len(targets),))
        out_idx[:] = np.nan
        out_mae[:] = np.nan
        num_targets = dists.shape[1]
        for _ in range(num_targets):
            if np.all(dists==np.inf):
                break
            # Find best overall match
            r,c = np.unravel_index(np.argmin(dists), dists.shape)
            out_idx[c] = r
            out_mae[c] = np.min(dists)
            dists[r,:] = np.inf # so that this found vector doesn't get used again
        return out_idx, out_mae

@timeout(60)
def cycles_tsp_diff(params: np.ndarray,
                    model: ModelBase,
                    seed_graph: GraphDef,
                    verbose: int,
                    graph_min_size: int,
                    graph_max_size: int,
                    graph_min_density: float,
                    graph_max_density: float,
                    check_n_tsps: int,
                    motif_shuffles: int,
                    motif_p: list[float],
                    triads: list[gt.Graph],
                    target_tsps: list[np.array] | None = None,
                    do_own_tsp_diff: bool = True,
                    return_all: bool = False) -> np.ndarray:
    """
    For parallelisation it is better if we only pass a numpy array to
    the parallel function. SO this function contains quite a lot of
    hard coded stuff like the seed graph, model hyperparams, target TSPs etc.
    It would be nicer if this was from a config file, but then we would have
    to pass lots more params!
    """
    #calc_target_mae = target_tsps is not None
    model.set_params(params, flat=True)
    if verbose>1: 
        print('Running DGCA')
    archive = run_dgca(model=model,
             graph=seed_graph,
             max_nodes=300,
             max_steps=300,
             max_items=256,
             component_recursive=True)
    if verbose>1: 
        print('Analysing cycles')
    trans_graph = make_transition_graph(archive, inner_graph_nx=False)
    cyc_dict, cyc_graph = detect_cycles(trans_graph, directed=True)
    num_cycles = len(cyc_dict)
    if num_cycles > 0:
        mean_cycle_length = np.mean([len(c) for c in cyc_dict.values()])
    else:
        mean_cycle_length = 0 #TODO: this will be bad if we are trying to minimise cycle length. But nan seems to mess up non-dominated front.
    # Only keep the graphs on cycles
    graph_ids_on_cycles = list({vi for v in cyc_dict.values() for vi in v})
    # Make sure they meet the conditions of size and density
    ok_graph_ids = []
    ok_graph_sizes = []
    for gid in graph_ids_on_cycles:
        size = archive.graphs[gid].num_nodes()
        density = archive.graphs[gid].density()
        if (size >= graph_min_size) and \
            (size <= graph_max_size) and \
            (density >= graph_min_density) and \
            (density <= graph_max_density):
            ok_graph_ids.append(gid)
            ok_graph_sizes.append(size)
    # Get the two largest graphs on different cycles
    ok_graph_ids = [x for _, x in sorted(zip(ok_graph_sizes, ok_graph_ids), reverse=True, key=lambda pair: pair[0])] # Sort by graph size
    inv_cyc_dict = invert_cyc_dict(cyc_dict) # So we can look up which cycle(s) each graph is on
    used_cycles = set()
    check_tsp_graph_ids = []
    for gid in ok_graph_ids:
        if len(check_tsp_graph_ids) == check_n_tsps:
            break
        this_graph_cycles = inv_cyc_dict[gid]
        if len(this_graph_cycles.intersection(used_cycles))==0:
            check_tsp_graph_ids.append(gid)
            used_cycles |= this_graph_cycles
    assert len(check_tsp_graph_ids) == len(set(check_tsp_graph_ids)), "Something wrong"
    # Now check the TSPs
    tsps = []
    if ((do_own_tsp_diff and len(check_tsp_graph_ids)>1)
        or target_tsps is not None): 
        for gid in check_tsp_graph_ids:
            g = archive.graphs[gid]
            if verbose>0: 
                print(f'Process {os.getpid()}: Evaluating TSP of {gid} (size: {g.num_nodes()})')
            gtg = g.to_gt()
            gt.remove_self_loops(gtg) # in place
            motifs, zscores = gt.motif_significance(gtg, k=3, n_shuffles=motif_shuffles, p=motif_p, motif_list=triads)
            tsp = np.array(zscores) / np.linalg.norm(zscores)
            tsps.append(tsp)
            if verbose>0: 
                print(f'Process {os.getpid()}: Done {gid}')
    if do_own_tsp_diff:
        if len(tsps) > 1: # Nothing to compare if we only have one!
            # Find max distance between them
            _, own_max_tsp_diff = find_max_mae_pair(tsps)
        else:
            own_max_tsp_diff = -1
    else:
        own_max_tsp_diff = np.nan
    if target_tsps is not None:
        if len(tsps) > 0:
            # Find distance vs targets
            best_idx, target_tsp_min_diff = find_min_mae_vs_targets(found=np.vstack(tsps), targets=target_tsps, multi_match=False)
            target_tsp_min_diff = target_tsp_min_diff.tolist()
        else: 
            target_tsp_min_diff = [np.inf] * len(target_tsps)
    else:
        target_tsp_min_diff = []
    if return_all:
        return {'num_cycles': num_cycles,
         'mean_cycle_length': mean_cycle_length,
         'own_max_tsp_diff': own_max_tsp_diff,
         'target_min_tsp_diff': target_tsp_min_diff,
         'tsp_graph_ids': check_tsp_graph_ids,
         'tsps': tsps,
         'archive': archive
         }
    else:
        return (num_cycles, mean_cycle_length, own_max_tsp_diff, *target_tsp_min_diff)

FEATURE_NAMES = ['num_cycles','mean_cycle_length','max_tsp_mae']


@timeout(60)
def cycles_tsp_targets(params: np.ndarray,
                    model: ModelBase,
                    seed_graph: GraphDef,
                    verbose: int,
                    graph_min_size: int,
                    graph_max_size: int,
                    graph_min_density: float,
                    graph_max_density: float,
                    check_n_tsps: int,
                    motif_shuffles: int,
                    motif_p: list[float],
                    triads: list[gt.Graph],
                    target_tsps: list[np.array],
                    return_all: bool = False) -> np.ndarray:
    """
    Largely the same as the one above except this one is trying to 
    minimise MAE against supplied target_tsps
    """
    model.set_params(params, flat=True)
    if verbose>1: 
        print('Running DGCA')
    archive = run_dgca(model=model,
             graph=seed_graph,
             max_nodes=300,
             max_steps=300,
             max_items=256,
             component_recursive=True)
    if verbose>1: 
        print('Analysing cycles')
    trans_graph = make_transition_graph(archive, inner_graph_nx=False)
    cyc_dict, cyc_graph = detect_cycles(trans_graph, directed=True)
    num_cycles = len(cyc_dict)
    if num_cycles > 0:
        mean_cycle_length = np.mean([len(c) for c in cyc_dict.values()])
    else:
        mean_cycle_length = 0 #TODO: this will be bad if we are trying to minimise cycle length. But nan seems to mess up non-dominated front.
    # Only keep the graphs on cycles
    graph_ids_on_cycles = list({vi for v in cyc_dict.values() for vi in v})
    # Make sure they meet the conditions of size and density
    ok_graph_ids = []
    ok_graph_sizes = []
    for gid in graph_ids_on_cycles:
        size = archive.graphs[gid].num_nodes()
        density = archive.graphs[gid].density()
        if (size >= graph_min_size) and \
            (size <= graph_max_size) and \
            (density >= graph_min_density) and \
            (density <= graph_max_density):
            ok_graph_ids.append(gid)
            ok_graph_sizes.append(size)
    # Get the two largest graphs on different cycles
    ok_graph_ids = [x for _, x in sorted(zip(ok_graph_sizes, ok_graph_ids), reverse=True, key=lambda pair: pair[0])] # Sort by graph size
    inv_cyc_dict = invert_cyc_dict(cyc_dict) # So we can look up which cycle(s) each graph is on
    used_cycles = set()
    check_tsp_graph_ids = []
    for gid in ok_graph_ids:
        if len(check_tsp_graph_ids) == check_n_tsps:
            break
        this_graph_cycles = inv_cyc_dict[gid]
        if len(this_graph_cycles.intersection(used_cycles))==0:
            check_tsp_graph_ids.append(gid)
            used_cycles |= this_graph_cycles
    assert len(check_tsp_graph_ids) == len(set(check_tsp_graph_ids)), "Something wrong"
    # Now check the TSPs
    tsps = []
    for gid in check_tsp_graph_ids:
        g = archive.graphs[gid]
        if verbose>0: 
            print(f'Process {os.getpid()}: Evaluating TSP of {gid} (size: {g.num_nodes()})')
        gtg = g.to_gt()
        gt.remove_self_loops(gtg) # in place
        motifs, zscores = gt.motif_significance(gtg, k=3, n_shuffles=motif_shuffles, p=motif_p, motif_list=triads)
        tsp = np.array(zscores) / np.linalg.norm(zscores)
        tsps.append(tsp)
        if verbose>0: 
            print(f'Process {os.getpid()}: Done {gid}')
    # Now look at distance vs targets
    best_idx, best_maes = find_min_mae_vs_targets(found=np.vstack(tsps), targets=target_tsps, multi_match=False)
    if return_all:
        return {'num_cycles': num_cycles,
         'mean_cycle_length': mean_cycle_length,
         'best_maes': best_maes,
         'tsp_graph_ids': check_tsp_graph_ids,
         'tsps': tsps,
         'archive': archive
         }
    else:
        return (num_cycles, mean_cycle_length, *best_maes.tolist())
    
#%%
if __name__=="__main__":
    parser = argparse.ArgumentParser(
        description="Run the MOO experiment for matching TSPs and having few cycles."
    )
    parser.add_argument(
        "--config",
        type=str, 
        required=False, 
        default=None,
        help="Config file in .toml format"
    )
    parser.add_argument(
        "--resume",
        type=str,
        required=False,
        default=None,
        help="Name of existing study to resume"
    )
    parser.add_argument(
        "--gens",
        type=int,
        required=False,
        default=None,
        help="Override generations to run"
    )
    args = parser.parse_args()

    if args.config is not None:
        assert args.resume is None, "You can only supply one of --resume or --config"
        resume = False
        with open(args.config, "rb") as f:
            CFG = tomllib.load(f)
    else:
        assert args.resume is not None, "You must supply one of --resume or --config"
        resume = True

    #%%
    # Set up results filenames
    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
    if resume:
        results_fn_stem = args.resume
    else:
        results_fn_stem = CFG['general']['results_fn'].replace('<TIME>',datetime.now().strftime('%Y%m%d_%H%M%S'))
    jsonl_fn = os.path.join(results_dir, results_fn_stem + '.jsonl') # JSON Lines format
    config_copy_fn = os.path.join(results_dir, results_fn_stem + '.toml')
    if resume:
        with open(config_copy_fn, "rb") as f:
            CFG = tomllib.load(f)
    else:
        # Save a copy of the config we are using with timestamp
        shutil.copyfile(args.config, config_copy_fn)

    # VERBOSE = CFG['general']['verbose']
    # GRAPH_MIN_SIZE = CFG['conditions']['graphs']['size']['min']
    # GRAPH_MAX_SIZE = CFG['conditions']['graphs']['size']['max']
    # GRAPH_MIN_DENISTY = CFG['conditions']['graphs']['density']['min']
    # GRAPH_MAX_DENISTY = CFG['conditions']['graphs']['density']['max']
    # CHECK_N_TSPS = CFG['conditions']['graphs']['check_tsps']
    # MOTIF_SHUFFLES = CFG['motif_significance']['n_shuffles']
    # MOTIF_P = CFG['motif_significance']['p']
    # TRIADS = list(generate_named_triads().values())

    VERBOSE = CFG['general']['verbose']
    ALL_HYPERPARAMS = {'graph_min_size': CFG['conditions']['graphs']['size']['min'],
                       'graph_max_size': CFG['conditions']['graphs']['size']['max'],
                       'graph_min_density': CFG['conditions']['graphs']['density']['min'],
                       'graph_max_density': CFG['conditions']['graphs']['density']['max'],
                       'check_n_tsps': CFG['conditions']['graphs']['check_tsps'],
                       'motif_shuffles': CFG['motif_significance']['n_shuffles'],
                       'motif_p': CFG['motif_significance']['p'],
                       'triads': list(generate_named_triads().values())
                       }

    # Initialise seed graph, model and genome
    SEED_GRAPH = GraphDef(A=np.array(CFG['seed_graph']['A']), 
                    S=np.array(CFG['seed_graph']['S']), 
                    s_dim=CFG['seed_graph']['nstates'])
    MODEL = MODELS[CFG['model']['type']](s_dim=SEED_GRAPH.s_dim, **CFG['model']['params'])
    base_genome = Genome.from_model(MODEL, 
                        cross_rate=CFG['ga']['cross_rate'], 
                        mut_rate=CFG['ga']['mut_rate'], 
                        cross_how=CFG['ga']['cross_how'])
    
    target_tsps = None
    if 'target_tsps' in CFG:
        target_tsps = np.array(list(CFG['target_tsps'].values()))
        FEATURE_NAMES.extend(list(CFG['target_tsps'].keys()))
    do_own_tsp_diff = 'max_tsp_mae' in CFG['search']['features']
    
    # Work out which features we want to minimise/maximise
    feature_multiplier = [0]*len(FEATURE_NAMES)
    for i, fn in enumerate(FEATURE_NAMES):
        if fn in CFG['search']['features']:
            if CFG['search']['features'][fn]=='minimise':
                feature_multiplier[i] = 1 # because defualt is to minimise
                print('We will minimise ' + fn)
            elif CFG['search']['features'][fn]=='maximise':
                feature_multiplier[i] = -1 # we will minimise the negative of this feature, ie. maximise it.
                print('We will maximise ' + fn)
            else: 
                raise ValueError('Config feature value must be one of "minimise" or "maximise".')
        else:
            print('We will ignore ' + fn) # multiply by zero


    def safe_run_one(param):
        """
        This sets all the hyperparams using the values read from config
        (so it is like doing functools.partial)
        But it also wraps it in try-catch to deal with any timeout or other errors.
        """
        try:
            return cycles_tsp_diff(param, model=MODEL, seed_graph=SEED_GRAPH, verbose=VERBOSE, 
                                   do_own_tsp_diff=do_own_tsp_diff, target_tsps=target_tsps,
                                   **ALL_HYPERPARAMS)
        except TimeoutError as _:
            if VERBOSE>0: 
                print(f'Process {os.getpid()} timed out')
            return (np.nan, np.nan, np.nan) 
        # except: 
        #     if VERBOSE>0: print(f'Process {os.getpid()} other error') # Could be dangerous if this silently errors!
        #     return (np.nan, np.nan, np.nan) 


    if 'parallel' in CFG['ga']:
        do_parallel = CFG['ga']['parallel']>1
        njobs = CFG['ga']['parallel']
    else:
        do_parallel = True
        njobs = int(min(cpu_count()-1, CFG['ga']['pop_size']/2))

    # Initialise the GA
    nsga = NSGA2(popsize=CFG['ga']['pop_size'], 
                 base_genome=base_genome, 
                 run_one=safe_run_one, 
                 parallel=do_parallel,
                 njobs = njobs, 
                 filename=jsonl_fn,
                 feature_multiplier=feature_multiplier,
                 tournament_size=CFG['ga']['tournament_size'],
                 tournament_replace=CFG['ga']['tournament_replace'])
    if resume:
        scores, genomes = load_results(jsonl_fn)
        done_generations = len(genomes)
        gens_to_run = CFG['ga']['num_generations'] - done_generations
        current_genome_strs = genomes[-1]
        current_genomes = [base_genome.decode(s, np.float64) for s in current_genome_strs]
        nsga.pop_init = current_genomes
        nsga.init_scores = np.array(scores[-1])
        nsga.record_init_pop = False
        print('Restarting with final generation of genomes from previous run.')
    else:
        gens_to_run = CFG['ga']['num_generations']
    assert gens_to_run > 0, 'All generations have already been run'

    # Run it!
    print('Results will be written to: ' + jsonl_fn)
    print(f'Running {gens_to_run} generations')
    out = nsga.run(generations=gens_to_run)

