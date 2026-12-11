from pathlib import Path
from re import findall, compile
from subprocess import PIPE, run
from sklearn.metrics import confusion_matrix, classification_report, precision_score, recall_score, accuracy_score, f1_score
from json import dump

import sys


re_cu_name = compile(r" [\w\d\-_\.]+\.o[S]?")
re_present = compile(r"'PRESENT'")
re_float = compile(r"\d\.\d+(?:e-\d+)?")
re_not_matched = compile(r"not matched")
re_objdump_f = compile(r"[a-f0-9]+ +<(\w+)>:")
re_function_name = compile(r"function (\w+)")

def ldd(bin: Path):
    libs = run(["ldd", f"{TRUTH}/{bin.name}"], stdout=PIPE, stderr=PIPE, text=True).stdout.splitlines()
    libs = [l.strip(' \t\n') for l in libs]
    libs = [l.split("=")[0].strip() for l in libs]
    libs = [l for l in libs if '0x' not in l]
    libs = [l.split('.')[0] for l in libs]
    libs = sorted(list(set(libs)))
    return libs


def create_report(head:str, y_true: list[int], y_pred: list[int]):
    # 1. Recreate the Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)

    # You can get your original tp, tn, fp, fn values easily
    # .ravel() flattens the matrix into [TN, FP, FN, TP]
    tn, fp, fn, tp = cm.ravel()

    # 2. Get All Other Metrics at Once
    # This is the most powerful function
    report = classification_report(y_true, 
                                y_pred, 
                                target_names=['PalmTree (0)', 'PalmTree (1)'])

    print(f"\n\n--- {head} ** Full Classification Report ---\n")
    print(f"TP: {tp}, FN: {fn}, FP: {fp}, TN: {tn}\n")
    # print(report)

    # 3. Get Overall Accuracy
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    accuracy = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    print(f"Precision: {round(precision,3)}, Recall: {round(recall,3)}, accuracy: {round(accuracy, 3)}, f1: {round(f1,3)}")
    with open(f"result/report_{head}.json", "w") as f:
        dump({
            "TP": int(tp),
            "FN": int(fn),
            "FP": int(fp),
            "TN": int(tn),
            "precision": float(precision),
            "recall": float(recall),
            "accuracy": float(accuracy),
            "f1": float(f1),
        }, f, indent=4)

    return precision, recall, accuracy, f1


def get_cu_size(cu: Path) -> int:
    readelf = run(['nm', '-C', cu],
                    stdout=PIPE,
                    universal_newlines=True
                )
    return len([l for l in readelf.stdout.splitlines() if " T " in l or " t " in l or " W " in l])


def get_bin_functions(bin: str) -> list[str]:
    objdump = run(['objdump', '-d', '-Mintel', bin], stdout=PIPE, universal_newlines=True).stdout.splitlines()
    f: list[str] = []
    for l in objdump:
        f.extend(findall(re_objdump_f, l))
    return [x.strip("_") for x in f]


if len(sys.argv) < 4:
    print(f"Usage: python {Path(__file__).name} <input_log_dir> <lib_dir> <ground_truth_dir> <output_dir>")
    exit(1)

input_dir = Path(sys.argv[1])
lib_dir = Path(sys.argv[2])
TRUTH=Path(sys.argv[3])

logs_dir: list[Path] = list((input_dir / "logs").iterdir())

logs: list[Path] = sorted(logs_dir, key=lambda x: x.name)

libs = sorted(lib_dir.iterdir(), key=lambda l: l.as_posix())
cus: list[Path] = []
for l in libs:
    cus.extend(sorted(l.iterdir()))
cus_sizes: list[tuple[Path, int]] = [(cu, get_cu_size(cu)) for cu in cus]
cus_sizes = list(filter(lambda x: x[1] > 0, cus_sizes))


idx = []
l = logs[0]
with open(l, 'r') as fp:    
    content = fp.read()

# parsing each block of match, compilation unit per compilation unit
lol = content.split("\n\n")[1:]
lol = [block.split("\n") for block in lol]
lol = [[line for line in block if line != ''] for block in lol]

# retrieving useful log info
names = []
for cu_log in lol:
    cu_name = findall(re_cu_name, cu_log[0])[0][1:]
    names.append(cu_name)

idx_cu = 0
idx_names = 0
both: list[tuple[Path, int]] = []

for cu, cu_size in cus_sizes:
    if cu.name in names:
        both.append((cu, cu_size))

extra = []
for n in names:
    if not any(c.name == n for c, _ in both):
        extra.append(n)

idx = 0
copy = names[:]
idx_copy = 0
for i, n in enumerate(names):
    if n in extra:
        copy = copy[:idx_copy] + copy[idx_copy+1:]
        continue

    if n != both[idx][0].name:
        copy = copy[:idx_copy] + copy[idx_copy+1:]
    else:
        idx += 1
        idx_copy += 1

ground_truth = {bin_name.name.split('.')[0]: ldd(bin_name) for bin_name in list(TRUTH.iterdir())}

names = copy
results: list[tuple[str, str, tuple[bool, float, float, int, float, list[str]]]] = []
num_p = 0
num_np = 0
for log in logs:

    if log.name.split('.')[0] not in ground_truth:
        # print(f"{log.name} not in ground truth")
        continue

    with open(log, 'r') as fp:    
        content = fp.read()

    # parsing each block of match, compilation unit per compilation unit
    lol = content.split("\n\n")[1:]
    if not 'zstdmt_compress.o' in lol[-1]:
        continue
    lol = [block.split("\n") for block in lol]
    lol = [[line for line in block if line != ''] for block in lol]

    lol1 = []
    idx = 0
    for block in lol:
        if names[idx] in block[0]:
            lol1.append(block)
            idx += 1
    lol = lol1

    # retrieving useful log info
    idx_cu = 0
    for cu_log, (cu_n, cu_s) in zip(lol, both):
        cu_name = findall(re_cu_name, cu_log[0])[0][1:]
        assert cu_n.name == cu_name, f"Mismatch: {cu_n.name} vs {cu_name} in {log.name}"

        f_name = findall(re_function_name, cu_log[1])[0].strip('_')
        is_present = any(findall(re_present, cu_log[1])) and cu_n.parent.name in ground_truth[log.name.split('.')[0]]
        best_pair_idx = 3 if is_present else 2

        palmtree_sim = float(findall(re_float, cu_log[2])[0]) if is_present else -1
        match_f_sim = float(findall(re_float, cu_log[best_pair_idx])[0])

        if match_f_sim > 0.9 and 'Compilation unit' in cu_log[-1]:
            is_matched = not any(findall(re_not_matched, cu_log[-1]))
            match_cu_sim = float(findall(re_float, cu_log[-1])[0]) if is_matched else -1
        else:
            match_cu_sim = -1

        results.append((log.name, cu_n, (is_present, palmtree_sim, match_f_sim, cu_s, match_cu_sim, cu_log)))
        idx_cu += 1

THRESHOLD = 0.9
CU_SIZE_THRESHOLD = list(range(1,21))

y_true = []
y_pred = []

### REPORT FOR PALMTREE MATCHING FUNCTION IF PRESENT/NOT PRESENT

# This loop prepares the data for sklearn
y_true_overall = []
y_pred_overall = []
for pattern in ["O0", "O2", "O3", "Os"]:
    y_true = []
    y_pred = []

    for key, k, (is_present, palmtree_sim, match_f_sim, cu_size, match_cu_sim, block) in results:
        if pattern not in key:
            continue
        y_true.append(1 if is_present else 0)
        y_pred.append(1 if palmtree_sim >= THRESHOLD else 0)

    # create_report(f"Palmtree - {pattern}", y_true, y_pred)
    y_true_overall.extend(y_true)
    y_pred_overall.extend(y_pred)

create_report("Palmtree overall", y_true_overall, y_pred_overall)

### REPORT FOR OUR HEURISTIC
y_true = []
y_pred = []

# This loop prepares the data for sklearn
for cu_size_thresh in CU_SIZE_THRESHOLD:
    y_true_overall = []
    y_pred_overall = []

    for pattern in ["O0", "O2", "O3", "Os"]:
        y_true = []
        y_pred = []
        for key, k, (is_present, palmtree_sim, match_f_sim, cu_size, match_cu_sim, block) in results:
                
            if pattern not in key:
                continue

            if match_f_sim >= 0.9 and cu_size >= cu_size_thresh:
                y_true.append(1 if is_present else 0)
                y_pred.append(1 if match_cu_sim >= THRESHOLD else 0)

        # create_report(f"Heuristic - {cu_size_thresh} - {pattern}", y_true, y_pred)
        y_true_overall.extend(y_true)
        y_pred_overall.extend(y_pred)

    create_report(f"Heuristic overall - {cu_size_thresh}", y_true_overall, y_pred_overall)
