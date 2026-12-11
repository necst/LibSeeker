import os
import sys
from itertools import count
from logging import getLogger
import numpy as np

# =========================================================================
# STRICT COW ENFORCEMENT
# No top-level imports of `angr`, `tensorflow`, `networkx`, or custom ML models.
# They are lazily imported inside functions to prevent parent process thread leaks.
# =========================================================================

class Instruction:
    """Assembly instruction"""

    __slots__ = ("id", "asm", "byte_val")
    _instruction_id = count()

    def __init__(self, asm: str = "", byte_val: bytes = None):
        self.id = int(next(self._instruction_id))  # Instruction id

        asm = asm.replace(',', ' ')
        self.asm = sys.intern(' '.join(asm.split()))  # Normalize and intern the assembly string for memory efficiency

        self.byte_val = byte_val or None    # Instruction byte value

    def __repr__(self) -> str:
        return "<{}.{}; id={}, asm='{}'>".format(__name__, type(self).__name__, self.id, self.asm)

    def __str__(self) -> str:
        return self.asm


class Block:
    """LLVM basic block"""

    __slots__ = ("id", "addr", "name", "instructions", "embedding")
    _block_id = count()

    def __init__(self, addr, instructions: tuple[Instruction] = None):
        self.id = int(next(self._block_id))  # Basic block id
        self.name = f"block_{self.id:x}"  # Basic block name
        self.addr = addr  # Basic block address
        self.instructions = instructions or ()  # Basic block instructions
        self.embedding = ()  # Basic block embedding

    def __repr__(self) -> str:
        return "<{}.{}; id={}, name='{}'>".format(__name__, type(self).__name__, self.id, self.name)

    def __str__(self) -> str:
        return f"{self.name}:\n\t{'\n\t'.join(str(instruction).replace('\n', '\n\t') for instruction in self.instructions)}"
    
    def compute_embedding(self, embeddings):
        # mean pooling of emebedding of instructions
        assert len(embeddings) == len(self.instructions)

        self.embedding = np.mean(embeddings, axis=0, dtype=np.float32)


class Function:
    """LLVM function"""

    __slots__ = ("id", "name", "address", "size", "blocks", "graph", "embedding", "graph_repr")
    _function_id = count()

    def __init__(self, name: str = "", address: int = 0, size: int = 0, blocks: tuple[Block] = None, graph = None):
        self.id = int(next(self._function_id))    # Function id
        self.name = name.strip()                  # Function name
        self.address = address                    # Function address
        self.size = size                          # Function size

        self.blocks = tuple(sorted(blocks, key=lambda x: x.addr)) or ()  # Function basic blocks
        self.graph = graph

        assert(len(self.blocks) == len(self.graph.nodes))
        self.embedding = None
        self.graph_repr = None

    def __repr__(self) -> str:
        return f"<{__name__}.{type(self).__name__}; id={self.id}, name='{self.name}'>"

    def __str__(self) -> str:
        return f"@{self.name}:\n\t{'\n\n\t'.join(str(block).replace('\n', '\n\t') for block in self.blocks)}"
    
    def get_blocks_embeddings(self):
        return [block.embedding for block in self.blocks]

    def compute_embeddings(self, asm_model, graph_model=None):
        # LAZY IMPORTS
        import tensorflow as tf
        from networkx import to_numpy_array

        asm_strings = [instr.asm for block in self.blocks for instr in block.instructions]
        if not asm_strings:
            raise ValueError(f"Function {self.name} has no instructions to compute embeddings for.")

        embeddings = asm_model.get_embedding(asm_strings)

        idx = 0
        for block in self.blocks:
            assert len(block.instructions) > 0
            block.compute_embedding(embeddings=embeddings[idx:idx+len(block.instructions)])
            idx += len(block.instructions)

        del embeddings

        self.graph_repr = to_numpy_array(self.graph, dtype=np.uint8)

        if graph_model is not None:
            emb_tensor = tf.constant(self.get_blocks_embeddings(), dtype=tf.float32)
            adj_tensor = tf.cast(self.graph_repr, dtype=tf.float32)
            # Squeeze or convert to standard numpy format if necessary
            self.embedding = graph_model(adj_tensor, emb_tensor, training=False).numpy()

        # ---------------------------------------------------------
        # THE MEMORY NUKE: Sever all ties to complex objects.
        # Python's Garbage Collector will instantly reclaim the RAM 
        # taken by NetworkX, Block objects, and Instruction objects.
        # ---------------------------------------------------------
        self.graph = None
        self.blocks = ()


class Binary:
    """Binary module"""

    __slots__ = ("id", "name", "file_path", "functions")
    _id = count()

    def __init__(self, name: str = "", file_path: str = "", functions: tuple[Function] = None):
        self.id = int(next(self._id))                       # Binary module id

        self.name = name.strip()                            # Binary module name
        self.file_path = file_path.strip()                  # Binary module file path
        self.functions = functions or ()                    # Binary module functions

    def __repr__(self) -> str:
        return f"<{__name__}.{type(self).__name__}; id={self.id}, name='{self.name}'>"

    def __str__(self) -> str:
        return f"{self.name}:\n\t{'\n\n\n\t'.join(str(function).replace('\n', '\n\t') for function in self.functions)}"

    def get_num_functions(self) -> int:
        return len(self.functions)
    
    def compute_embeddings(self, asm_model, graph_model=None):
        for function in self.functions:
            function.compute_embeddings(asm_model=asm_model, graph_model=graph_model)


def parse_angr_file(file_path: str, asm_model=None, graph_model=None) -> Binary:
    # LAZY IMPORTS
    from angr import Project
    from networkx import relabel_nodes
    import logging

    # Set angr and all its core dependencies to only show CRITICAL errors
    loggers_to_silence = ["angr", "cle", "pyvex", "claripy", "ailment"]

    for logger_name in loggers_to_silence:
        logging.getLogger(logger_name).setLevel(logging.CRITICAL)
    logging.getLogger("pyvex.lifting.libvex").setLevel(logging.CRITICAL)

    # # shutting up all logs from angr internally to avoid triggering them at load-time
    # getLogger("cle.loader").setLevel(1000)
    # getLogger("angr.analyses.cfg.indirect_jump_resolvers.amd64_elf_got").setLevel(1000)
    # getLogger("angr.analyses.cfg.cfg_fast").setLevel(1000)
    # getLogger("cle.backends.externs").setLevel(1000)
    # getLogger("angr.storage.memory_mixins.default_filler_mixin").setLevel(1000)
    # getLogger("angr.engines.vex.claripy.irop").setLevel(1000)
    # getLogger("angr.analyses.propagator.engine_vex.SimEnginePropagatorVEX").setLevel(1000)
    # getLogger("angr.analyses.propagator.engine_vex").setLevel(1000)
    # getLogger("cle.backends.tls").setLevel(1000)
    # getLogger("pyvex.lifting.gym.x86_spotter").setLevel(1000)
    # getLogger("angr.analyses.cfg.indirect_jump_resolvers.jumptable").setLevel(1000)
    # getLogger("pyvex.lifting.libvex").setLevel(1000)

    _project = Project(
        file_path,
        load_options={
            "auto_load_libs": False,
            'main_opts': {'base_addr': 0x0}
        }
    )

    # extracting and normalizing the cfg obtained from angr
    try:
        _angr_cfg = _project.analyses.CFGFast(normalize=True)
    except AssertionError as e:
        print(f"Error while analyzing {file_path}: {e}")
        return None

    _angr_cfg.normalize()

    # Filter generator instead of list comprehension for slightly lower overhead before sorting
    valid_funcs = (
        f for f in _angr_cfg.functions.values() 
        if not f.is_plt and "sub" not in f.name and f.size != 0
    )
    functions = sorted(valid_funcs, key=lambda x: x.addr)

    # creating functions
    fs = []
    for f in functions:
        # extract basic blocks from addresses
        blocks = []        
        for n in sorted(f.blocks, key=lambda x: x.addr):
            # creating instructions
            instructions = tuple(Instruction(f"{i.mnemonic} {i.op_str}", i.bytes) for i in n.capstone.insns)
            if len(instructions) == 0:
                continue
            blocks.append(Block(n.addr, instructions))

        # generating the graph
        if not blocks:
            continue

        valid_block_addrs = {block.addr for block in blocks}
        map_graph = {b: b.addr for b in f.graph.nodes if b.addr in valid_block_addrs}

        f_graph = relabel_nodes(f.graph, map_graph, copy=False)
        unmapped = set(f_graph.nodes) - set(map_graph.values())
        f_graph.remove_nodes_from(unmapped)

        # Memory optimization: Pass blocks as a tuple
        fs.append(Function(f.name, f.addr, f.size, tuple(blocks), f_graph))

    b = Binary(name=os.path.basename(file_path), file_path=file_path, functions=tuple(fs))
    b.compute_embeddings(asm_model=asm_model, graph_model=graph_model)

    # ANGR MEMORY LEAK PREVENTION (CORRECTED): 
    # 1. Pop the CFG from the dict-like CFGManager
    # 2. Clear the functions mapping to break internal circular references
    _project.kb.functions.clear()
    del _angr_cfg
    del _project
    
    return b


if __name__ == "__main__":
    import model  # Local import just for testing

    asm_model = model.PalmTree("Palm Tree")
    asm_model.load("palmtree/model/transformer.ep19")

    binary = parse_angr_file(sys.argv[1], asm_model=asm_model)