from multiprocessing import Pool

from llvm import parse_angr_file, Binary
from logging import getLogger
from model import PalmTree as Model
from pathlib import Path, PosixPath
from random import choice, shuffle, sample
from subprocess import PIPE, run
from itertools import groupby

import gc
import numpy as np
import sys


# shutting up all logs from angr
getLogger("cle.loader").setLevel(1000)
getLogger("angr.analyses.cfg.indirect_jump_resolvers.amd64_elf_got").setLevel(1000)
getLogger("angr.analyses.cfg.cfg_fast").setLevel(1000)
getLogger("cle.backends.externs").setLevel(1000)
getLogger("angr.storage.memory_mixins.default_filler_mixin").setLevel(1000)
getLogger("angr.engines.vex.claripy.irop").setLevel(1000)
getLogger("angr.analyses.propagator.engine_vex.SimEnginePropagatorVEX").setLevel(1000)
getLogger("angr.analyses.propagator.engine_vex").setLevel(1000)
getLogger("cle.backends.tls").setLevel(1000)

# group sizes
BIN_GROUP_SIZE = 50
FUN_GROUP_SIZE = 40
FUN_PER_GROUP = 10
POOL_SIZE = 10

# FUNCTION BLACKLIST
FUN_BLACKLIST = ['_dl_relocate_static_pie', 'untrapsig']


# model path
model_path = Path(__file__).parent / "palmtree" / "model" / "transformer.ep19"


def choose_functions(pool_f) -> list[str]:
    extra = 0
    chosen = []
    for p in pool_f[::-1]:
        sampled_size = min(FUN_PER_GROUP+extra, len(p))
        sampled = sample(p, sampled_size)
        chosen.extend([f.name.split('.')[0] for f in sampled])
        extra += FUN_PER_GROUP - len(sampled)

    return chosen


def generate_function_pool(bin: Binary, all_possibles):
    # extract data from file per each binary
    functions = sorted([f for f in bin.functions if f.name not in FUN_BLACKLIST and '.cold' not in f.name], key=lambda x: len(x.get_blocks_embeddings()))

    # building the pool of lists from which to chose
    very_small = list(filter(lambda x: 0 < len(x.get_blocks_embeddings()) < 7 and x.name in all_possibles, functions))
    small = list(filter(lambda x: 7 <= len(x.get_blocks_embeddings()) < 25 and x.name in all_possibles, functions))
    medium = list(filter(lambda x: 25 <= len(x.get_blocks_embeddings()) < 75 and x.name in all_possibles, functions))
    medium_large = list(filter(lambda x: 75 <= len(x.get_blocks_embeddings()) < 150 and x.name in all_possibles, functions))
    large = list(filter(lambda x: 150 <= len(x.get_blocks_embeddings()) and x.name in all_possibles, functions))
    
    return [very_small, small, medium, medium_large, large]


def processing_subgroup(args: tuple[list[PosixPath], Model]):
    subgroup, embedding_model = args
    all_possibles = []
    for bin in subgroup:
        readelf = run(['readelf', '--wide', '-s', bin],
                    stdout=PIPE,
                    universal_newlines=True
        )
        useful = [l.split(' ')[-1] for l in readelf.stdout.split('\n') if "FUN" in l and "UND" not in l]
        all_possibles.extend(useful)
    
    all_possibles = sorted(all_possibles)
    all_possibles = [list(group) for _, group in groupby(all_possibles)]
    all_possibles = [g[0] for g in all_possibles if len(g) == FUN_GROUP_SIZE]
    
    chosen = []
    print(f"Starting on {subgroup[0].name}")
    for bin in subgroup:
        print(f"Processing {bin.name}", flush=True)
        b = parse_angr_file(bin.as_posix(), embedding_model)
        print(f"Done processing {bin.name}", flush=True)

        if chosen == []:
            pool_f = generate_function_pool(b, all_possibles)
            print(f"Pool of functions: {[len(p) for p in pool_f]}, {bin.name}")
            chosen = choose_functions(pool_f)
            del pool_f

        # Save the binary to .npy file
        functions = [f for f in b.functions if f.name in chosen]
        
        del b
        gc.collect()
        
        print(f"Writing {len(functions)} on file from {bin.name}", flush=True)
        for f in functions:
            with open(f"dataset/{bin.name}_{f.name}.npy", "wb") as file:
                np.savez_compressed(
                    file, 
                    name=f.name, 
                    origin=bin.name, 
                    graph_repr=f.graph_repr,
                    attributes=f.get_blocks_embeddings()
                )



if __name__ == '__main__':
    # get all the binaries and shuffle them
    bin_dir = Path(sys.argv[1])
    bin_paths: list[PosixPath] = [bin for bin in Path(bin_dir).iterdir() if bin.is_file()]
    shuffle(bin_paths)

    # choose the binaries
    chosen: list[str] = []
    groups: list[list[PosixPath]] = []
    while len(groups) < BIN_GROUP_SIZE:
        bin = choice(bin_paths)
        name = '.'.join(bin.name.split(".")[:-3])

        # if name is already chosen, skip
        if name in chosen:
            continue

        # build the subgroup
        subgroup = []
        sublist = [b for b in bin_paths if name == '.'.join(b.name.split(".")[:-3])]
        subgroup = sample(sublist, FUN_GROUP_SIZE)

        chosen.append(name)
        groups.append(subgroup)


    # Load word embedding model
    embedding_model = Model("Palm Tree")
    embedding_model.load(model_path)
    
    # process the groups in parallel
    print(f"Processing groups...")
    inputs = ((g, embedding_model) for g in groups)
    with Pool(POOL_SIZE) as pool:
        res = list(pool.imap_unordered(processing_subgroup, iterable=inputs, chunksize=1))
    
    print("Done")
