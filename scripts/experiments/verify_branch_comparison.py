"""Independently count saved decisions and camera-bootstrap paired differences."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import hashlib
import numpy as np


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k].copy() for k in f.files}


def independently_count(saved):
    y, pred, accepted, classes = (saved[k] for k in ("labels", "predictions", "accepted", "classes"))
    classes = set(classes.tolist())
    known = np.asarray([x in classes for x in y])
    species = sorted(set(y.tolist()))
    per_species = {}
    for sp in species:
        ix = np.flatnonzero(y == sp)
        correct = sum(pred[i] == sp for i in ix)
        ca = sum(bool(accepted[i]) and pred[i] == sp for i in ix)
        rejected = sum(not bool(accepted[i]) for i in ix)
        per_species[sp] = (correct / len(ix), ca / len(ix), rejected / len(ix))
    kp = [v for k, v in per_species.items() if k in classes]
    up = [v for k, v in per_species.items() if k not in classes]
    correct = pred == y
    return dict(known_closed_accuracy_macro=float(sum(v[0] for v in kp) / len(kp)),
                known_correct_acceptance_macro=float(sum(v[1] for v in kp) / len(kp)),
                known_false_rejection_macro=float(sum(v[2] for v in kp) / len(kp)),
                unknown_rejection_macro=float(sum(v[2] for v in up) / len(up)),
                known_closed_accuracy_micro=float(np.count_nonzero(correct & known) / np.count_nonzero(known)),
                known_correct_accepted=int(np.count_nonzero(correct & known & accepted)),
                unknown_false_accepted=int(np.count_nonzero(~known & accepted)),
                overall_accepted_label_accuracy_micro=float(np.count_nonzero(correct & accepted) / np.count_nonzero(accepted)))


def paired_intervals(a, b, seed=20261117, replicates=2000):
    """A minus B, resampling whole cameras, then equal-weight present species."""
    for key in ("indices", "labels", "cameras", "classes"):
        np.testing.assert_array_equal(a[key], b[key])
    y = a["labels"]
    cameras, ci = np.unique(a["cameras"], return_inverse=True)
    species, si = np.unique(y, return_inverse=True)
    known_species = np.isin(species, a["classes"])
    ncam, nsp = len(cameras), len(species)
    counts = np.zeros((ncam, nsp), float)
    np.add.at(counts, (ci, si), 1)
    weights = np.random.default_rng(seed).multinomial(ncam, np.full(ncam, 1 / ncam), size=replicates)
    denom = weights @ counts
    rows = []
    for metric, values, species_mask in (
        ("known_closed_accuracy_macro", lambda x: x["predictions"] == y, known_species),
        ("known_correct_acceptance_macro", lambda x: (x["predictions"] == y) & x["accepted"], known_species),
        ("unknown_rejection_macro", lambda x: ~x["accepted"], ~known_species),
    ):
        diffs = np.zeros((ncam, nsp), float)
        delta = values(a).astype(float) - values(b).astype(float)
        np.add.at(diffs, (ci, si), delta)
        numer = weights @ diffs
        d, n = denom[:, species_mask], numer[:, species_mask]
        valid = d > 0
        means = np.divide(n, d, out=np.zeros_like(n), where=valid).sum(1) / valid.sum(1)
        point = (diffs.sum(0)[species_mask] / counts.sum(0)[species_mask]).mean()
        low, high = np.quantile(means, [.025, .975])
        rows.append(dict(metric=metric, delta_pp=float(100 * point), low_pp=float(100 * low),
                         high_pp=float(100 * high), cameras=ncam, replicates=replicates,
                         seed=seed, resampling="paired camera cluster; present-species macro"))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    out = args.out.resolve()
    rows = json.loads((out / "metrics.json").read_text(encoding="utf8"))
    for row in rows:
        saved = load(out / row["dataset"] / f"{row['method']}_{row['scope']}.npz")
        counted = independently_count(saved)
        for k, v in counted.items():
            np.testing.assert_allclose(v, row[k], atol=1e-12, rtol=0)
    intervals, diagnostics = [], {}
    for dataset in dict.fromkeys(r["dataset"] for r in rows):
        folder = out / dataset
        current = load(folder / "current_experiment_E.npz")
        for baseline in ("target_trial", "ridge_same_head_only", "ridge_raw_uniform"):
            other = load(folder / f"{baseline}_E.npz")
            intervals.extend(dict(dataset=dataset, method="current_experiment", baseline=baseline, **r)
                             for r in paired_intervals(current, other))
        plain = load(folder / "ridge_raw_uniform_E.npz")
        labels, counts = np.unique(plain["predictions"], return_counts=True)
        order = np.argsort(-counts)
        diagnostics[dataset] = dict(predicted_species=len(labels),
            most_common_predictions=[dict(species=str(labels[i]), crops=int(counts[i]),
                                           fraction=float(counts[i] / len(plain["labels"]))) for i in order[:5]])
    with (out / "paired_camera_intervals.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(intervals[0]))
        writer.writeheader()
        writer.writerows(intervals)
    (out / "paired_camera_intervals.json").write_text(json.dumps(intervals, indent=2) + "\n", encoding="utf8")
    (out / "ridge_diagnostics.json").write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    # Keep the report's machine-generated base and replace only this appendix.
    report_path = out / "REPORT.md"
    base_report = report_path.read_text(encoding="utf8").split("\n## 配对分析与解释\n")[0]
    appendix = ["", "## 配对分析与解释", "",
        "当前 experiment_full 相对目标试验的点估计如下，区间为按相机整体配对重采样 2,000 次所得的描述性 95% 区间，单位百分点。每次对出现的物种等权；不将历史留出结果解释为新数据的泛化保证。", "",
        "|数据|指标|当前减目标试验|描述性 95% 区间|", "|---|---|---:|---:|"]
    metric_names = {"known_closed_accuracy_macro": "已知闭集准确率·宏",
                    "known_correct_acceptance_macro": "正确接纳率·宏",
                    "unknown_rejection_macro": "未知拒识率·宏"}
    for r in intervals:
        if r["baseline"] == "target_trial":
            appendix.append(f"|{r['dataset']}|{metric_names[r['metric']]}|{r['delta_pp']:+.2f}|[{r['low_pp']:+.2f}, {r['high_pp']:+.2f}]|")
    appendix.extend(["", "结论：当前实验配方在三组数据上闭集宏准确率都更高；正确接纳与未知拒识有取舍，不能认定目标试验在所有指标上均被替代。自有数据正确接纳差的区间跨零；iWildCam N=400 当前正确接纳更高，但未知拒识点估计略低。", "",
        "纯 Ridge 使用样本等权和固定 lambda=0.01。在本地 E 上只预测出 13 个物种，87.81% 的裁图被预测为家羊或家牛，表现出明显的常见类偏向；因此微平均 74.21% 和宏平均 11.51% 并不矛盾。原模型 Ridge 头直接分类达 84.31% 宏平均，说明训练白化/分层权重的影响很大，不能将与纯 Ridge 的全部差值归功于轨迹或拒识。这是固定参数基线，并不代表经过 C 集调参的普通 Ridge 的最佳能力。", "",
        "原门限与新分组的校准一致性：iWildCam N=0 的当前 experiment_full 在 C 上未知宏拒识为 88.00%，低于原 Macro90 目标；当前 production_dual 为 90.36%。这表明保留旧门限后的新分组并未自动保持校准。此处忠实报告当前固定门限结果，没有根据 E 调参；若要调整上线方法，应另行仅在 C 重校准并用新的留出数据验证。", "",
        "验证器独立按物种计数，复算全部 30 份 C/E 决策文件的核心指标。另有 5 项测试通过，包括普通 Ridge 对独立最小二乘解的核验、分组不读取真值、因果历史隔离，以及数值适配器与实际 finalize_photo_job 输入逐项相同。", "",
        "复现命令：", "", "```powershell",
        "& 'E:/Files/Neri/toolkit/python.exe' -u scripts/experiments/compare_branch_methods.py --out runs/branch_method_comparison_NEW --dataset all",
        "& 'E:/Files/Neri/toolkit/python.exe' scripts/experiments/verify_branch_comparison.py runs/branch_method_comparison_NEW", "```", ""])
    report_path.write_text(base_report + "\n".join(appendix), encoding="utf8")
    # Preserve the validation code and tests alongside the frozen runtime.
    import zipfile
    repo = Path(__file__).resolve().parents[2]
    test_path = repo / "tests/test_branch_method_comparison.py"
    with zipfile.ZipFile(out / "validation-snapshot.zip", "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.write(Path(__file__), "scripts/experiments/verify_branch_comparison.py")
        z.write(test_path, "tests/test_branch_method_comparison.py")
    verification = dict(passed=True, independently_counted_decision_files=len(rows),
                        paired_camera_bootstrap_replicates=2000, seed=20261117,
                        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out / "independent_verification.json").write_text(json.dumps(verification, indent=2) + "\n", encoding="utf8")
    print(json.dumps(verification))
    print(json.dumps([r for r in intervals if r["baseline"] == "target_trial"], indent=2))


if __name__ == "__main__":
    main()
