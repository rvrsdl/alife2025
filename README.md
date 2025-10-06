# DGCA Model of Cell Division and Differentiation
The code in this repo relates to the paper: 

**Riversdale Waldegrave, Susan Stepney, Martin Trefzer.
"A Model of Cell Division and Differentiation with Developmental Graph Cellular Automata."
ALife 2025, Kyoto, Japan, October 2025, MIT Press 2025 (in press).**
- I will post a link to the paper once it has been published.

This work was also shown as a poster presentation at the ALife 2025 conference (see attached PDF)

## Contents
`src/dgca`

## Installation
- I used the package manager `pixi` (https://pixi.sh/). If you also use this then after cloning the repo you should just be able to do `pixi install`.
- Other package managers should also be able to cope with the `pyproject.toml` file.
- Note that the `graph-tool` library can only be installed with `conda` / `pixi` and *cannot* be installed with `pip` (see here for explanation: https://graph-tool.skewed.de/installation.html)

## Usage
- The entry point for the experiments run in the paper is `cycles_tsp_experiment.py`
- A config file must be provided for the various different experimental setups. These are in the `configs` folder.
- If using `pixi` then to run an experiment do:

    ```pixi run python cycles_tsp_experiment.py --config ./configs/cycles_tsp.toml```

- (If you are using a conda then just activate the environment and do `python cycles_tsp_experiment.py --config ./configs/cycles_tsp.toml`)

## See also
Previous work on DGCA.

The DGCA model was introduced in:

- R. Waldegrave, S. Stepney, and M. A. Trefzer, ‘Developmental Graph Cellular Automata’, presented at the ALIFE 2023: Ghost in the Machine: Proceedings of the 2023 Artificial Life Conference, MIT Press, Jul. 2023. doi: 10.1162/isal_a_00658. [Paper](https://direct.mit.edu/isal/proceedings/isal/35/55/116871), [Code](https://github.com/rvrsdl/alife2023_dgca)

- R. Waldegrave, S. Stepney, and M. A. Trefzer, ‘Exploring the Rich Behaviour of Developmental Graph Cellular Automata’, presented at the ALIFE 2023: Ghost in the Machine: Proceedings of the 2023 Artificial Life Conference, MIT Press, Jul. 2023. doi: 10.1162/isal_a_00666. [Paper](https://direct.mit.edu/isal/proceedings/isal/35/61/116896), [Code](https://github.com/rvrsdl/alife2023_dgca)

An improved version of DGCA, and experiments to evolve growth rules to develop networks with particular motif distributions (built on in the present work):

- R. Waldegrave, S. Stepney, and M. A. Trefzer, ‘Creating Network Motifs with Developmental Graph Cellular Automata’, presented at the ALIFE 2024: Proceedings of the 2024 Artificial Life Conference, MIT Press, Jul. 2024. doi: 10.1162/isal_a_00734. [Paper](https://direct.mit.edu/isal/proceedings/isal2024/36/19/123478), [Code](https://github.com/rvrsdl/dgca_motifs)
