import typing

import numpy as np
from scipy.optimize import linear_sum_assignment

import llvm
import model


# Matched functions ratio threshold
FUNCTIONS_RATIO_THRESHOLD = 0.6

# Similarity score threshold
SIMILARITY_THRESHOLD = 0.95


class FeatureVector(typing.NamedTuple):
    """Vector of features between two `llvm.Function` objects"""

    similarity: float

class FunctionPair(typing.NamedTuple):
    """Pair of `llvm.Function` objects with the corresponding `FeatureVector` object"""

    source_function: llvm.Function
    target_function: llvm.Function
    features: FeatureVector

    def __str__(self) -> str:
        return f"{self.source_function.name:<50} ---> {self.target_function.name:>50}"


class Match:
    """Match between two `llvm.Binary` objects"""

    def __init__(self, source_llvm: llvm.Binary = None, target_llvm: llvm.Binary = None, matched_functions: list[FunctionPair] = None):
        self.source_llvm = source_llvm  # Source Binary module
        self.target_llvm = target_llvm  # Target Binary module
        self.matched_functions = matched_functions or []  # Matched functions

    def __repr__(self) -> str:
        return "<{}.{}; source_llvm={!r}, target_llvm={!r}>".format(__name__, type(self).__name__, self.source_llvm, self.target_llvm)

    def __str__(self) -> str:
        return "{}\n\n{}\n\n{}\n\n{}".format(
            "Source file:\n\t{}".format(self.source_llvm.file_path),
            "Target file:\n\t{}".format(self.target_llvm.file_path),
            "Matched functions:\n\t{}".format("\n\t".join(str(function_pair) for function_pair in self.matched_functions)),
            "Match score:\n\t{:.2f}".format(self.get_score())
        )

    def get_num_matched_functions(self) -> int:
        return len(self.matched_functions)

    def get_similarity_tot(self) -> float:
        return round(float(sum(function_pair.features.similarity for function_pair in self.matched_functions)), 2)

    def get_score(self) -> float:
        successful_functions = list(filter(lambda x: x.features.similarity >= SIMILARITY_THRESHOLD, self.matched_functions))

        if len(successful_functions) == 0:
            score = 0
        elif len(successful_functions) / self.get_num_matched_functions() >= FUNCTIONS_RATIO_THRESHOLD:
            score = sum(function_pair.features.similarity for function_pair in successful_functions) / len(successful_functions)
        else:
            score = 0

        return round(float(score), 2)


def match_functions(source_bin: llvm.Binary, target_cu_list: list[llvm.Binary]) -> list[Match]:
    """Match functions between `llvm.Binary` objects to create `Match` objects"""

    matches = []
    source_funcs = source_bin.functions
    n_bin_functions = source_bin.get_num_functions()

    for target_cu in target_cu_list:
        cu_funcs = target_cu.functions
        cu_fun_size = target_cu.get_num_functions()
        if cu_fun_size == 0:
            continue

        # Get best function pair
        sim_matrix = model.compute_similarity_matrix(source_funcs, cu_funcs)

        if np.max(sim_matrix) < SIMILARITY_THRESHOLD:
            continue

        bin_idx, cu_idx = np.unravel_index(np.argmax(sim_matrix), sim_matrix.shape)

        if (sim_matrix[bin_idx][cu_idx] < SIMILARITY_THRESHOLD):
            # no match found since the max similarity is below the threshold
            continue

        start_min = max(0, bin_idx - cu_fun_size + 1)
        start_max = min(n_bin_functions - cu_fun_size, bin_idx)

        if start_min > start_max:
            continue

        best_sim_sum = -1.0
        best_start_idx = -1
        best_assignment = None

        # Track the best assignment in a single pass to save memory
        for start_idx in range(start_min, start_max + 1):
            sub_matrix = sim_matrix[start_idx : start_idx + cu_fun_size, :]
            row_ind, col_ind = linear_sum_assignment(sub_matrix, maximize=True)

            sim_sum = sub_matrix[row_ind, col_ind].sum()

            if sim_sum > best_sim_sum:
                best_sim_sum = sim_sum
                best_start_idx = start_idx
                best_assignment = (row_ind, col_ind)

        if best_sim_sum < (SIMILARITY_THRESHOLD - 0.1):
            continue

        # Reconstruct global indices efficiently
        global_row_indices = best_start_idx + best_assignment[0]
        global_col_indices = best_assignment[1]

        # Create function match pairs using optimal NumPy indexing
        matched_functions = [
            FunctionPair(
                source_funcs[r],
                cu_funcs[c],
                FeatureVector(sim_matrix[r, c]) # using [r, c] is faster than [r][c]
            )
            for r, c in zip(global_row_indices, global_col_indices)
        ]

        matches.append(Match(source_llvm=source_bin, target_llvm=target_cu, matched_functions=matched_functions))

    return matches

def match_functions_noCU(source_bin: llvm.Binary, comp_units: list[llvm.Binary]) -> Match | None:
    """Match source functions against the pooled set of all functions in a library, ignoring CU boundaries."""
    source_funcs = source_bin.functions
    if not source_funcs:
        return None

    all_target_funcs = []
    for cu in comp_units:
        all_target_funcs.extend(cu.functions)

    if not all_target_funcs:
        return None

    sim_matrix = model.compute_similarity_matrix(source_funcs, all_target_funcs)
    if np.max(sim_matrix) < SIMILARITY_THRESHOLD:
        return None

    row_ind, col_ind = linear_sum_assignment(sim_matrix, maximize=True)
    sims = sim_matrix[row_ind, col_ind]

    keep = sims >= SIMILARITY_THRESHOLD
    row_ind, col_ind, sims = row_ind[keep], col_ind[keep], sims[keep]
    if row_ind.size == 0:
        return None

    matched_functions = [
        FunctionPair(source_funcs[r], all_target_funcs[c], FeatureVector(sim))
        for r, c, sim in zip(row_ind, col_ind, sims)
    ]
    return Match(source_llvm=source_bin, target_llvm=None, matched_functions=matched_functions)


def match_functions_blob(source_bin: llvm.Binary, target_cu_list: list[llvm.Binary]) -> list[Match]:
    """Match functions between `llvm.Binary` objects to create `Match` objects"""

    matches = []
    n_bin_functions = source_bin.get_num_functions()

    for target_cu in target_cu_list:
        cu_fun_size = target_cu.get_num_functions()
        if cu_fun_size == 0:
            continue

        # Get best function pair
        matched_blob = []
        for blob in target_cu.blobs:
            blob_size = len(blob)
            sim_matrix = model.compute_similarity_matrix(source_bin.functions, blob)
            bin_idx, cu_idx = np.unravel_index(np.argmax(sim_matrix), sim_matrix.shape)

            if (sim_matrix[bin_idx][cu_idx] < SIMILARITY_THRESHOLD):
                # no match found since the max similarity is below the threshold
                # print(f"[*] No match found for {target_cu.name} in {source_bin.name} since the max similarity is below the threshold for at least one blob.")
                # print(f"\tIncriminated blob: {blob}")
                continue

            # extract all possible matching windows per blob
            matching_windows = [slice(bin_idx - i, bin_idx - i + blob_size) for i in range(blob_size)]
            matching_windows = list(filter(lambda x: x.start >= 0 and x.stop <= n_bin_functions, matching_windows))
            if len(matching_windows) == 0:
                continue

            # extract sub matrices for each matching window
            sub_matrices = [sim_matrix[matching_window, :] for matching_window in matching_windows]

            # Perform linear sum assignment on each sub matrix
            assignments = [linear_sum_assignment(sub_matrix, maximize=True) for sub_matrix in sub_matrices]

            # Sum assigned similarities
            similarities = [
                sub_matrix[rows, cols].sum()
                for sub_matrix, (rows, cols) in zip(sub_matrices, assignments)
            ]

            # Get best submatrix index
            best_idx = np.argmax(similarities)
            best_window = matching_windows[best_idx]
            best_assignment = assignments[best_idx]

            if similarities[best_idx] < (SIMILARITY_THRESHOLD - 0.1):
                # no match found since the best similarity is below the threshold
                # print(f"[*] No match found for {target_cu.name} in {source_bin.name} since the best similarity is below the threshold for at least one blob.")
                # print(f"\tIncriminated blob: {blob}")
                # print(f"\tBest similarity: {similarities[best_idx]}")
                continue

            # Reconstruct full indices from submatrix rows to global sim_matrix rows
            global_row_indices = np.arange(best_window.start, best_window.stop)[best_assignment[0]]
            global_col_indices = best_assignment[1]

            # Create function match pairs
            matched_indices = zip(global_row_indices, global_col_indices)
            matched_functions = [FunctionPair(source_bin.functions[i], target_cu.functions[j], FeatureVector(sim_matrix[i][j])) for i, j in matched_indices]
            matched_blob.append((similarities[best_idx], blob_size, matched_functions))
            break  # only one blob can match

        if len(matched_blob) <= 0 or \
            sum([s*b for s, b, _ in matched_blob])/sum([b for _, b, _ in matched_blob]) < SIMILARITY_THRESHOLD:
            # no match found since the weighted sum of similarities is below the threshold
            # print(f"[*] No match found for {target_cu.name} in {source_bin.name} since the weighted sum of similarities is below the threshold.")
            # print(f"\tWeighted sum of similarities: {sum([s*b for s, b, _ in matched_blob])}")
            # print(f"\tSum of blob sizes: {sum([b for _, b, _ in matched_blob])}")
            # for s, w, _ in matched_blob:
            #     print(f"\tIncriminated blob: {w} functions with similarity {s}")
            continue

        matched = []
        for _, _, functions in matched_blob:
            matched.extend(functions)
        matches.append(Match(source_llvm=source_bin, target_llvm=target_cu, matched_functions=matched))

    return matches
