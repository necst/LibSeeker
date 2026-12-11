from multiprocessing import Pool

from llvm import parse_angr_file
from logging import getLogger
from model import PalmTree as Model
from pathlib import Path, PosixPath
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
POOL_SIZE = 10

# FUNCTION BLACKLIST
FUN_BLACKLIST = ['_dl_relocate_static_pie', 'untrapsig']


# model path
model_path = Path(__file__).parent / "palmtree" / "model" / "transformer.ep19"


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
    chosen = [g[0] for g in all_possibles if len(g) == len(subgroup)]
    
    print(f"Starting on {subgroup[0].name}")
    for bin in subgroup:
        print(f"Processing {bin.name}", flush=True)
        b = parse_angr_file(bin.as_posix(), embedding_model)
        print(f"Done processing {bin.name}", flush=True)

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
    bin_paths: list[PosixPath] = sorted([bin for bin in Path(bin_dir).iterdir() if bin.is_file()])

    groups: list[list[PosixPath]] = [list(g) for _, g in groupby(bin_paths, lambda x: x.name.split(".")[0])]

    # Load word embedding model
    embedding_model = Model("Palm Tree")
    embedding_model.load(model_path)
    
    # process the groups in parallel
    print(f"Processing groups...")
    inputs = ((g, embedding_model) for g in groups)
    with Pool(POOL_SIZE, maxtasksperchild=1) as pool:
        res = list(pool.imap_unordered(processing_subgroup, iterable=inputs, chunksize=1))
    
    print("Done")
