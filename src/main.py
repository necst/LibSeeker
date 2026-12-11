#!/usr/bin/env python3
import os
import sys

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import time
import signal
import argparse
import multiprocessing as mp
from pathlib import Path
from llvm import parse_angr_file

# ── Shared read-only state (populated in parent, never written post-fork) ──────
SHARED_LIB: dict = {}

# ── Worker-local state (written only inside a worker, never in parent) ─────────
# These globals are intentionally UNSET in the parent process.
# They are initialised inside each spawned/forked worker by init_tf_and_models.
# Keeping them unset in the parent means the pages they would occupy are not
# mapped at all before fork(), so there is nothing to COW-dirty.
_WORKER_ASM_MODEL   = None
_WORKER_GRAPH_MODEL = None
_WORKER_ARGS        = None   # ← args injected once via pool initializer (avoids
                             #   per-task pickle overhead for the large args object)

class TimeoutException(Exception):
    pass

def _timeout_handler(signum, frame):
    raise TimeoutException("Timeout occurred while processing the binary")


def init_tf_and_models(asm_model_path: str, graph_model_path: str, args=None):
    """
    Loads TF and both models inside each worker process.

    Called by both the spawn pool (Phase 1) and the fork pool (Phase 2).
    For the fork pool, `args` is passed so workers do not need it pickled
    per-task; it is stored in a worker-local global instead.

    IMPORTANT: this function writes only to module-level names that are
    *local to this worker's address space*.  It never touches SHARED_LIB.
    """
    global _WORKER_ASM_MODEL, _WORKER_GRAPH_MODEL, _WORKER_ARGS
    import tensorflow as tf
    import numpy as np
    from model import PalmTree
    from struct2vec import GraphNetwork

    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(1)

    def _instantiate_gnn(weights_path: str):
        import warnings
        warnings.filterwarnings(
            action="ignore",
            category=UserWarning,
            message=".*Skipping variable loading for optimizer.*",
        )
        gnn = GraphNetwork(512)
        gnn.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001))
        dummy_adj  = tf.constant(np.zeros((1, 1),   dtype=np.float32))
        dummy_feat = tf.constant(np.zeros((1, 128), dtype=np.float32))
        gnn(dummy_adj, dummy_feat)
        gnn.load_weights(weights_path)
        return gnn

    _WORKER_ASM_MODEL   = PalmTree("Palm Tree")
    _WORKER_ASM_MODEL.load(asm_model_path)
    _WORKER_GRAPH_MODEL = _instantiate_gnn(graph_model_path)

    if args is not None:
        _WORKER_ARGS = args


# ── Phase 1: Library Parsing Worker ───────────────────────────────────────────

def process_lib_file(task: tuple):
    """Runs inside a *spawned* worker.  Returns pure data (no shared state)."""
    lib_path, file_name, file_path_str = task
    try:
        # _WORKER_ASM_MODEL / _WORKER_GRAPH_MODEL are worker-local — safe to use.
        b = parse_angr_file(file_path_str, _WORKER_ASM_MODEL, _WORKER_GRAPH_MODEL)
        return (lib_path, file_name, b, None)
    except Exception as e:
        return (lib_path, file_name, None, str(e))


# ── Phase 2: Binary Analysis Worker ───────────────────────────────────────────

def process_bin(bin_path: Path):
    """
    Runs inside a *forked* worker.

    Key COW properties:
    - SHARED_LIB is only *read* — kernel pages stay shared.
    - _WORKER_ASM_MODEL / _WORKER_GRAPH_MODEL are written by the initializer
      before this function is called; those pages are already worker-private.
    - _WORKER_ARGS is set once by the initializer; not written here.
    - No new module-level globals are assigned.
    """
    args = _WORKER_ARGS  # local alias — no global write

    if args is None:
        raise RuntimeError("Worker initializer did not set _WORKER_ARGS")
	
    print(bin_path.name)
    output_path = Path(args.output.format(name=bin_path.name))
    if output_path.exists():
        return

    from match import match_functions, match_functions_noCU  # lazy import — still fine post-fork

    signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(3600 * 4)

    SPACES = " " * 5
    log_buffer = []

    def log(text: str = "", end: str = "\n"):
        log_buffer.append(text + end)

    try:
        binary = parse_angr_file(
            bin_path.as_posix(), _WORKER_ASM_MODEL, _WORKER_GRAPH_MODEL
        )
        if not binary:
            return

        log("Libraries:")

        # SHARED_LIB is read-only here — COW pages remain shared with parent.
        for library_dir, comp_units in SHARED_LIB.items():
            start_library = time.monotonic()
            lib_width = 110 if args.verbosity > 1 else 50
            log(f"\t{library_dir:<{lib_width}}", end=" ... ")

            match = match_functions_noCU(binary, comp_units)

            total_lib_funcs = sum(cu.get_num_functions() for cu in comp_units)
            score        = match.get_score() if match is not None else 0.0
            matched_f    = match.get_num_matched_functions() if match is not None else 0
            elapsed_time = time.strftime(
                "%H:%M:%S", time.gmtime(time.monotonic() - start_library)
            )
            stats = (
                f"[{score:.2f}] [{matched_f:>4}/{total_lib_funcs:>4}] [{elapsed_time}]"
            )

            if score >= args.threshold:
                w_flag = SPACES if matched_f >= args.min_functions_cu else "[W] "
                log(f"{'YES':>3} {w_flag}{stats}")
            else:
                log(f"{'NO':>3}{SPACES}{stats}")

            if args.verbosity > 0 and match is not None:
                for fp in match.matched_functions:
                    sim = fp.features.similarity
                    if sim > 0.0:
                        name_width = 90 if args.verbosity > 1 else 50
                        log(f"\t\t{str(fp):<{name_width}} ...     [{sim:.2f}]")

        log(f"\n\nDONE PROCESSING\n\n")

    except TimeoutException as e:
        print(f"\n[!] Timeout processing '{bin_path.name}': {e}")
    finally:
        signal.alarm(0)
        import tensorflow as tf
        tf.keras.backend.clear_session()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            f.writelines(log_buffer)
        log_buffer.clear()


# ── CLI ────────────────────────────────────────────────────────────────────────

def get_args() -> argparse.Namespace:
    base_dir    = Path(__file__).parent
    LIBRARIES_DIR = base_dir / "libraries"
    ASM_MODEL   = base_dir / "palmtree" / "model" / "transformer.ep19"
    GRAPH_MODEL = base_dir / "struct2vec" / "model1" / "model1.weights.h5"

    parser = argparse.ArgumentParser(
        prog="main",
        usage="\t%(prog)s [OPTIONS] FILE_OR_DIR\n\t%(prog)s [--help]",
        description=(
            "Identify which libraries have been statically linked into a binary."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        add_help=False,
        allow_abbrev=False,
        exit_on_error=True,
    )

    parser.add_argument("binaries",           type=str)
    parser.add_argument("-L", "--libraries-dir", type=str, default=LIBRARIES_DIR)
    parser.add_argument("-am", "--asm_model",    type=str, default=ASM_MODEL)
    parser.add_argument("-gm", "--graph_model",  type=str, default=GRAPH_MODEL)
    parser.add_argument("-t",  "--threshold",    type=float, default=0.9)
    parser.add_argument("-C",  "--min-cu",        type=int,   default=1)
    parser.add_argument("-c",  "--min-functions-cu", type=int, default=10)
    parser.add_argument(
        "-o", "--output",
        type=str, default=None,
        help="output file path template, e.g. 'results/{name}.txt'",
    )
    parser.add_argument("-v", "--verbosity", type=int, default=1, choices=[0, 1, 2])
    parser.add_argument("-h", "--help", action="help")

    return parser.parse_args()


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = get_args()

    NUM_SPAWN_WORKERS = 32
    NUM_FORK_WORKERS  = 4

    # ── Phase 1: spawn pool ────────────────────────────────────────────────────
    # Workers are spawned (no inherited state), compute embeddings, and return
    # pure Python data via IPC.  The parent accumulates results into SHARED_LIB.
    # TF is NEVER imported in the parent — there are zero background C++ threads.
    print("[*] Phase 1: Processing Libraries (Spawn Context)...")

    lib_tasks = [
        (lib_dir.as_posix(), f.name, f.as_posix())
        for lib_dir in Path(args.libraries_dir).iterdir()
        if lib_dir.is_dir()
        for f in lib_dir.iterdir()
    ]

    ctx_spawn = mp.get_context("spawn")
    idx = 0
    with ctx_spawn.Pool(
        processes=NUM_SPAWN_WORKERS,
        initializer=init_tf_and_models,
        initargs=(args.asm_model, args.graph_model),  # args NOT passed — not needed
        maxtasksperchild=50,
    ) as pool:
        for lib_name, file_name, b, err in pool.imap_unordered(
            process_lib_file, lib_tasks
        ):
            if b is not None:
                SHARED_LIB.setdefault(lib_name, []).append(b)
            if idx % 100 == 0:
                print(f"\tProcessed {idx}/{len(lib_tasks)} cu files...")
            idx += 1

    print(f"[+] Phase 1 Complete. Loaded {len(SHARED_LIB)} library families.")

    # ── Freeze GC before fork ──────────────────────────────────────────────────
    # gc.collect()  — move all live objects into generation 2 first so freeze()
    #                 actually covers everything we care about.
    # gc.freeze()   — moves gen-0/1/2 into a permanent "frozen" generation that
    #                 the GC never scans.  Prevents the GC from dirtying
    #                 reference-count pages in forked workers.
    import gc
    gc.collect()   # ← was missing; ensures no garbage is interleaved with data
    gc.freeze()

    # ── Phase 2: fork pool ─────────────────────────────────────────────────────
    # The parent has NEVER imported TF or angr → zero background threads → safe
    # to fork().  SHARED_LIB pages are read-only from this point forward;
    # the Linux kernel shares them across all workers at zero memory cost.
    #
    # `args` is passed via the pool initializer (once per worker) rather than
    # being pickled into every task tuple.
    print("[*] Phase 2: Processing Target Binaries (Zero-Copy Fork Context)...")

    target_path = Path(args.binaries)
    binaries    = [target_path] if target_path.is_file() else list(target_path.iterdir())
    tasks       = [b for b in binaries if b.is_file()]

    print(f"[*] Found {len(tasks)} binaries to process. Starting workers...")

    ctx_fork = mp.get_context("fork")
    with ctx_fork.Pool(
        processes=NUM_FORK_WORKERS,
        initializer=init_tf_and_models,
        # Pass `args` once per worker via initializer — never per task.
        initargs=(args.asm_model, args.graph_model, args),
        maxtasksperchild=20,
    ) as pool:
        iterator   = pool.imap_unordered(process_bin, tasks, chunksize=1)
        completed  = 0
        total      = len(tasks)

        while completed < total:
            try:
                iterator.next(timeout=3600 * 4)
                completed += 1
                print(f"[+] Progress: {completed}/{total} binaries processed.", flush=True)

            except TimeoutError:
                completed += 1
                print("[-] WARNING: worker timed out (> 4 h), skipping.", flush=True)

            except StopIteration:
                break

            except Exception as e:
                completed += 1
                print(f"[-] ERROR: worker crashed: {e}", flush=True)

    print("[*] Phase 2 Complete.")
    print("[+] All execution finished successfully.")
