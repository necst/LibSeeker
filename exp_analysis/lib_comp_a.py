from pathlib import Path
from re import search, compile
from subprocess import run, PIPE
from sklearn.metrics import confusion_matrix, classification_report, precision_score, recall_score, f1_score


import sys


def ldd(bin: Path, libs: list[str]):
    unique = list(set('.'.join(l.split('.')[:-1]) for l in libs))

    libs = run(["ldd", f"{TRUTH}/{bin.name}"], stdout=PIPE, stderr=PIPE, text=True).stdout.splitlines()
    libs = [l.strip(' \t\n') for l in libs]
    libs = [l.split("=")[0].strip() for l in libs]
    libs = [l for l in libs if '0x' not in l]
    libs = [l.split('.')[0] for l in libs]

    libs = sorted(list(set(l for l in libs if l in unique)))
    return libs


def create_report(head: str, y_true: list[int], y_pred: list[int]):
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
    print(report)

    # 3. Get Overall Accuracy
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    print(f"Precision: {round(precision,3)}, Recall: {round(recall,3)}, f1: {round(f1,3)}")

if len(sys.argv) < 4:
    print(f"Usage: python lib_comp_a.py <ground_truth_dir> <results_dir> <output_dir>")

TRUTH=Path(sys.argv[1])
INPUT= Path(sys.argv[2])
EVALUATE=Path(sys.argv[-1])

# pos_label = r"YES\ +(\[W\])*"
all_find = compile(r"/home/palm/exp3/libraries/lib.+")
not_debug = compile(r"_g")
pos_label = compile(r"YES\ {5}")

libs = [l.name for l in Path("/home/palm/exp3/libraries").iterdir()]
libs.sort()
ground_truth = {bin_name.name.split('.')[0]: ldd(bin_name, libs) for bin_name in list(TRUTH.iterdir())}
print(f"Ground truth size: {len(ground_truth)}")

EVALUATE.mkdir(exist_ok=True)

y_true_overall = []
y_pred_overall = []
for pattern in ["O0", "O2", "O3", "Os"]:
    y_true = []
    y_pred = []
    extra = 1

    for file in INPUT.glob("*" + pattern + "*"):
        bin_name = file.name.split(".")[0]
        file_name = '.'.join(file.name.split(".")[:-1])
        
        if bin_name not in ground_truth:
            extra -= 1
            continue

        with open(file, "r") as f:
            content = f.read()
            res = content.split('\n')[:-2]
        
        # skipping unfinished files due to time limit
        if len(res) == 0 or "DONE PREOCESSING" not in res[-1]:
            extra -= 1
            continue

        tot_lib = [l.strip(' \t\n') for l in res if search(all_find, l) is not None]
        tot_lib = [l for l in tot_lib if search(not_debug, l) is None]
        tot_lib += ["/home/palm/exp3/libraries/libc_nonshared.gcc13\t\t\tNO"]
        tot_lib.sort()

        y_true.extend([1 if any(l.endswith(x+'.gcc13') for x in ground_truth[bin_name]) else 0 for l in libs if l.endswith('.gcc13')])
        y_pred.extend([1 if search(pos_label, l) is not None else 0 for l in tot_lib if '.gcc13' in l])

        assert len(y_true) == len(y_pred), f"Length mismatch for {file.name}: {len(y_true)} vs {len(y_pred)}"

    create_report(pattern, y_true, y_pred)


    y_true_overall.extend(y_true)
    y_pred_overall.extend(y_pred)

create_report("Overall", y_true_overall, y_pred_overall)
                                                                                          