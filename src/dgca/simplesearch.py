#%%
from __future__ import annotations
from typing import Callable
from tqdm import tqdm
import numpy as np
import base64
#import csv
import json
from json import JSONDecoder, JSONDecodeError
import re
#from datetime import datetime
#import matplotlib.pyplot as plt
from joblib import Parallel, delayed #, cpu_count
from dgca.model import ModelBase, flatten_params, unflatten_params
from dgca.util import MatFloat, VecFloat, VecInt

#%%

class Genome:
    """
    Stores all the MLP weights as a one-dimensional numpy array.
    Implements crossover and mutation. 
    In order to do columnwise crossover it needs to know the shape
    of all the original layers in the MLP(s).
    """

    def __init__(self,
                 data: np.ndarray, 
                 shape_like: list | np.ndarray,
                 cross_rate: float,
                 cross_how: str,
                 mut_rate: float):
        self.data = data
        self.shape_like = shape_like
        self.cross_rate = cross_rate
        self.cross_how = cross_how
        self.mut_rate = mut_rate

    @staticmethod
    def from_model(model: ModelBase,
                   cross_rate: float,
                   cross_how: str,
                   mut_rate: float) -> Genome:
        return Genome(data=model.get_params(flat=True),
                      shape_like=model.get_params(flat=False),
                      cross_rate=cross_rate,
                      cross_how=cross_how,
                      mut_rate=mut_rate)

    def new(self, data: np.ndarray) -> Genome:
        """
        Creates a new Genome with the provided data 
        and everything else the same
        """
        return Genome(data=data, 
                      shape_like=self.shape_like,
                      cross_rate=self.cross_rate,
                      cross_how=self.cross_how,
                      mut_rate=self.mut_rate)
    
    def new_random(self) -> Genome:
        """
        Creates a new Genome with random data and everything else the same.
        """
        return Genome(data=np.random.uniform(low=-1.0, high=1.0, size=self.data.shape), 
                      shape_like=self.shape_like,
                      cross_rate=self.cross_rate,
                      cross_how=self.cross_how,
                      mut_rate=self.mut_rate)

    def _recursive_crossover(self,
                             dat1: list[np.ndarray] | np.ndarray,
                             dat2: list[np.ndarray] | np.ndarray) -> list[np.ndarray] | np.ndarray:
        assert type(dat1) is type(dat2), "Non-matching data types"
        if isinstance(dat1, list):
            return [self._recursive_crossover(a,b) for a,b in zip(dat1, dat2)]
        elif isinstance(dat1, np.ndarray):
            assert dat1.shape==dat2.shape, "Non-matching data shapes"
            dat = dat1.copy()
            if self.cross_how == 'all':
                mask = np.random.rand(*dat.shape) < self.cross_rate
                dat[mask] = dat2[mask]
            elif self.cross_how == 'rows':
                mask = np.random.rand(dat.shape[0]) < self.cross_rate
                dat[mask,:] = dat2[mask,:]
            elif self.cross_how == 'cols':
                mask = np.random.rand(dat.shape[1]) < self.cross_rate
                dat[:,mask] = dat2[:,mask]
            return dat
        else:
            raise ValueError("Unknown data type")
        
    def crossover(self, other: Genome) -> Genome:
        """
        Unflatten the data of this and other genome into list of arrays
        so that we can do column-wise crossover.
        Then flatten again.
        """
        self_unflat = unflatten_params(self.data, like=self.shape_like)
        other_unflat = unflatten_params(other.data, like=other.shape_like)
        cross_unflat = self._recursive_crossover(self_unflat, other_unflat)
        return Genome(data=flatten_params(cross_unflat), 
                      shape_like=self.shape_like,
                      cross_rate=self.cross_rate,
                      cross_how=self.cross_how,
                      mut_rate=self.mut_rate)

    def mutate(self) -> Genome:
        mask = np.random.rand(*self.data.shape) < self.mut_rate
        dat = self.data.copy()
        rand_dat = np.random.uniform(low=-1.0, high=1.0, size=self.data.shape)
        dat[mask] = rand_dat[mask]
        return Genome(data=dat, 
                      shape_like=self.shape_like,
                      cross_rate=self.cross_rate,
                      cross_how=self.cross_how,
                      mut_rate=self.mut_rate)

    def encode(self) -> str:
        return base64.b64encode(flatten_params(self.data)).decode('utf-8')
    
    def decode(self, b64: str, dtype=None) -> Genome:
        if dtype is None:
            dtype = self.data.dtype
        params = np.frombuffer(base64.b64decode(b64), dtype=dtype)
        unflatten_params(params, like=self.data) # This is just to check the shape is right - will give an assertion error if not.
        return self.new(params)


# All of these functions could be methods of NGSA2.
# Maybe better for code organisation.
# Leave tournament_selection as a funtion becuase we may use if for
# other things.
def non_dominated_fronts[N:int,M:int](raw_scores: MatFloat[N,M]) -> tuple[VecInt[N], list[VecInt]]:
    """
    Takes an array with dimensions: pop_size * features
    And returns an array of front numbers (pop_size,).
    Front 0 is the Pareto front, front 1 is the next pareto 
    front after those solutions have been removed etc.

    Test code:
    raw_scores = np.random.uniform(size=(50,2))
    front_nums, fronts = non_dominated_fronts(raw_scores)
    plt.scatter(*raw_scores.T, c=front_nums)
    plt.colorbar()
    for i, txt in enumerate(front_nums):
        plt.annotate(txt, (raw_scores[i,0], raw_scores[i,1]))
    """
    # Raw scores has dimensions: popoulation * features
    npop = raw_scores.shape[0]
    # Replace Nan with Inf so that they always lose
    scores = np.nan_to_num(raw_scores, nan=np.inf)
    # Calculate domination matrix
    domination = np.zeros((npop, npop), dtype=np.bool)
    front_nums = np.zeros((npop,), dtype=np.int_)
    eliminated = np.zeros((npop,), dtype=np.bool)
    for i in range(npop):
        # Compare current solution with al other solutions
        domination[i,:] = np.all(scores[i,:] <= scores, axis=1) & \
                            np.any(scores[i,:] < scores, axis=1)
    ff = 0
    fronts = []
    while not np.all(eliminated):
        domination_count = domination.sum(axis=0)
        current_front = (domination_count==0) & np.logical_not(eliminated)
        front_nums[current_front] = ff
        fronts.append(np.where(current_front)[0])
        # Remove current front - they don't dominate anyone anymore
        eliminated = eliminated | current_front
        domination[eliminated,:] = False
        ff += 1
    return front_nums, fronts

def crowding_single_front[N:int,M:int](front_scores: MatFloat[N,M]) -> VecFloat[N]:
    """
    # Test code:
    fs = np.array([[1,5],[1.2,4.5],[4,2],[2,3],[5,1],[3,2.5],[3.5,2.4]])
    cd =crowding_distance(fs)
    cd[cd==np.inf]=5
    plt.scatter(fs[:,0],fs[:,1],c=cd)
    """
    ll = front_scores.shape[0]
    dist = np.zeros(shape=(ll,))
    for m in range(front_scores.shape[1]):
        ix = np.argsort(front_scores[:,m])
        dist[ix[0]] = np.inf
        dist[ix[-1]] = np.inf
        for r in range(1,ll-1):
            dist[ix[r]] += front_scores[ix[r+1],m] - front_scores[ix[r-1],m]
    return dist

def scores_argsort[N:int,M:int](scores: MatFloat[N,M]) -> VecInt[N]:
    """
    Sorts population scores first based on non-dominated front number,
    then on crowding distance within fronts.

    `scores` has size: (popsize,features)
    If you don't want to use all features you can pass `use`:
    a tuple of which features to use. eg:
    `use=(0,2)` means only use the first and third column of scores
    to sort.

    Test code:
    raw_scores = np.random.uniform(size=(20,2))
    front_nums, fronts = non_dominated_fronts(raw_scores)
    sortix = scores_argsort(raw_scores)
    plt.scatter(*raw_scores.T, c=front_nums)
    plt.colorbar()
    for i, a in enumerate(sortix):
        plt.annotate(i, (raw_scores[a,0], raw_scores[a,1]))
    """
    _, fronts = non_dominated_fronts(scores)
    sortix = []
    for front in fronts:
        dist = crowding_single_front(scores[front,:])
        front_sortix = np.argsort(dist)[::-1] # reverse because larger distance is good
        sortix.extend(front[front_sortix].tolist())
    return sortix

def tournament_selection[T](population: list[T],
                         fitness_scores: list[float],
                         k: int, select: int,
                         high_good: bool = False,
                         replacement: bool = True) -> list[T]:
    """
    This is based on the pseudocode in [[@goldbergMessyGeneticAlgorithms1989]].
    It guarantees that each individual will participate in exactly k tournaments.
    Advantage: there's no risk of losing the best individuals simply because they
    weren't selected for any tournament.
    Disadvantage: The very best individual will participate in and win k tournaments.

    I've now allowed this same function to do it with replacement, by doing a new
    permuation each time. Slightly inefficient but cleaner code.
    """
    selected = []
    rng = np.random.default_rng()
    perm = rng.permutation(len(population))
    a, b = 0, k
    for s in range(select):
        if (b > len(perm)) or replacement:
            # We have gone right through this permutation - generate a new one
            perm = rng.permutation(len(population))
            a, b = 0, k
        participant_indices = perm[a:b]
        if high_good:
            best = max(participant_indices, key=lambda i: fitness_scores[i])
        else:
            best = min(participant_indices, key=lambda i: fitness_scores[i])
        selected.append(population[best])
        a = b
        b = a + k
    return selected

NOT_WHITESPACE = re.compile(r'\S')

def decode_stacked(document, idx=0, decoder=JSONDecoder()):
    while True:
        match = NOT_WHITESPACE.search(document, idx)
        if not match:
            return
        idx = match.start()
        
        try:
            obj, idx = decoder.raw_decode(document, idx)
        except JSONDecodeError:
            # do something sensible if there's some error
            raise
        yield obj

def load_results(jsonl_fn: str) -> tuple[list[list[float]], list[list[Genome]]]:
    scores = []
    genomes = []
    with open(jsonl_fn, 'r') as f:
        for idx, obj in enumerate(decode_stacked(f.read())):
            gen_scores = []
            gen_genomes = []
            if (idx > 0) and obj['generation']==0:
                # Means we restarted so initial generation will be a repeat.
                continue
            for ii in obj['population']:
                gen_scores.append(ii['scores'])
                gen_genomes.append(ii['genome'])
            scores.append(gen_scores)
            genomes.append(gen_genomes)
    return scores, genomes

class NSGA2[M:int]:
    """
    An implementation of the Non-dominated Sorting Genetic Algorithm
    introduced in: 
    K. Deb, A. Pratap, S. Agarwal, and T. Meyarivan. A fast and elitist multiobjective genetic algorithm: nsga-II. Trans. Evol. Comp, 6(2):182–197, April 2002. URL: http://dx.doi.org/10.1109/4235.996017, doi:10.1109/4235.996017.

    Note that the run_one function takes in the Genome.data (ie. the DGCA MLP params)
    rather than the Genome object. This is because I think it lowers the parallel
    overhead to pass just a numpy array rather than a custom object.
    So the run_one function should map from np.ndarray to a vector of M features.
    The feature_multiplier can be used to scale or invert the features.
    The default is to minimise all features, so if you want one maximised, set
    the relevant entry in feature_multiplier to -1.
    """ 

    def __init__(self,
                 popsize: int,
                 base_genome: Genome,
                 run_one: Callable[[np.ndarray], VecFloat[M]],
                 parallel: bool,
                 filename: str,
                 feature_multiplier: VecFloat[M] | None = None,
                 tournament_size: int = 2,
                 tournament_replace: bool = True,
                 njobs: int = -1,
                 record_init_pop: bool = True):
        self.popsize = popsize
        self.base_genome = base_genome
        self.pop_init = [self.base_genome.new_random() for _ in range(self.popsize)]
        self.run_one = run_one
        self.parallel = parallel
        self.filename = filename
        self.feature_multiplier = feature_multiplier
        self.tournament_size = tournament_size
        self.tournament_replace = tournament_replace
        self.njobs = njobs
        self.record_init_pop = record_init_pop
        self.init_scores = None
    
    def run(self, generations: int) -> None:
        pop1 = self.pop_init
        if self.init_scores is None:
            pop1_scores = self.eval_pop(pop1)
        else:
            # For if we are restarting and know the initial population scores.
            pop1_scores = self.init_scores
        # Now that we know the shape of scores (number of features)
        # we can initialise feature_multiplier to ones if it was not set.
        if self.feature_multiplier is None:
            self.feature_multiplier = np.ones(shape=(pop1_scores.shape[1],))
        # Sort population and scores
        sortix = scores_argsort(pop1_scores * self.feature_multiplier)
        pop1 = [pop1[i] for i in sortix]
        pop1_scores = pop1_scores[sortix,:]
        if self.record_init_pop: 
            self.record(pop1, pop1_scores, 0)
        selected_parents = tournament_selection(pop1, 
                                                np.arange(self.popsize), # because pop is sorted so fitness=sort order 
                                                k=self.tournament_size, 
                                                select=self.popsize,
                                                replacement=self.tournament_replace) 
        pop2 = self.make_children(selected_parents)
        pop2_scores = self.eval_pop(pop2)
        pbar = tqdm(range(1,generations),position=0, leave=True)
        out = []
        for g in pbar:
            combi_pop = pop1 + pop2
            combi_scores = np.vstack([pop1_scores, pop2_scores])
            sortix = scores_argsort(combi_scores * self.feature_multiplier)
            pop1 = [combi_pop[i] for i in sortix][:self.popsize]
            pop1_scores = combi_scores[sortix,:][:self.popsize,:]
            self.record(pop1, pop1_scores, g)
            pbar.set_postfix({'best': pop1_scores[0]})
            out.append((pop1, pop1_scores))
            selected_parents = tournament_selection(pop1, 
                                                    np.arange(self.popsize), 
                                                    k=self.tournament_size, 
                                                    select=self.popsize,
                                                    replacement=self.tournament_replace)
            pop2 = self.make_children(selected_parents)
            pop2_scores = self.eval_pop(pop2)
        return out
    
    def eval_pop(self, pop: list[Genome]) -> np.ndarray:
        if self.parallel:
            # n_jobs=-1 means use all CPUs
            #n_jobs = min(cpu_count()-1, self.popsize/2) # adding because on servers with 128 CPUS something seems to be going wrong.
            with Parallel(n_jobs=self.njobs,
                        batch_size='auto', 
                        pre_dispatch=int(1.5*self.njobs),
                        backend='loky'
                        ) as parallel: 
                scores = parallel(delayed(self.run_one)(i.data) for i in pop) 
                # NB we are passing the Genome.data rather than the Genome object itself
                # because I think it might be quicker (esp with loky backend) just to pass a
                # numpy array to the parallel processes...
        else:
            scores = [self.run_one(i.data) for i in pop]
        return np.array(list(scores))

    def make_children(self, parents: list[Genome]) -> list[Genome]:
        return [a.crossover(b).mutate() for a,b in zip(parents, np.roll(parents,1))]

    def record(self, pop: list[Genome], 
               scores: np.ndarray,
               generation: int) -> None:
        """
        Each generation will be one line in a json-lines file.
        """
        # Convert the numpy arrays and genome strings into a list of dictionaries
        result = []
        for arr, genome in zip(scores, pop):
            result.append({
                "scores": arr.tolist(),
                "genome": genome.encode()
            })
        to_write = {'generation': generation, 'population': result}
        json_str = json.dumps(to_write, indent=2)
        with open(self.filename, 'a') as f:
            f.write(json_str + "\n")
            f.flush()


