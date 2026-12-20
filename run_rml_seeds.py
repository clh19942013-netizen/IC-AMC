# -*- coding: utf-8 -*-
"""
run_rml_seeds.py
----------------
一次性、顺序跑完：先 rml2016 的随机种子 42 / 1 / 2，再 rml2018 的随机种子 42 / 1 / 2（共 6 组），适合晚上无人值守。
每组 = 用 train.py 训练一次 + 用 test.py 测试一次，每组单独一个目录。请把本文件放在 train.py / test.py / cfgs.yaml 所在目录。

    exp1_rml2016_s42   exp2_rml2016_s1   exp3_rml2016_s2
    exp4_rml2018_s42   exp5_rml2018_s1   exp6_rml2018_s2
（想改数据集或种子，直接改下面的 DATASETS / SEEDS；运行顺序 = 先按数据集、再按种子）

用法（本脚本不认识的参数会原样转发给 train.py）：
    python run_rml_seeds.py --root ./runs/seeds
    python run_rml_seeds.py --root ./runs/seeds --epochs 50           # 转发给 train.py，快速试跑
    python run_rml_seeds.py --root ./runs/seeds --only exp1,exp4      # 只跑其中几组（写目录名前缀）
    python run_rml_seeds.py --root ./runs/seeds --force               # 忽略已完成标记，全部重跑
    python run_rml_seeds.py --root ./runs/seeds --no_test             # 只训练，不跑 test.py
    # 数据路径默认读 cfgs.yaml；想临时换路径：
    python run_rml_seeds.py --root ./runs/seeds --path_rml2016 D:/RML2016.10a_dict.pkl --path_rml2018 D:/GOLD_XYZ_OSC.0001_1024.hdf5

关于随机种子（train.py 本身没有 --seed 参数，本脚本没有改动 train.py）：
  * 每组训练都由子进程先执行 random / numpy / torch(CPU+GPU) 的 seed(种子)，再运行 train.py，
    所以种子决定：网络初始化、每个 epoch 的样本打乱顺序、Dropout。
  * load_data.py 里训练/测试集的划分种子固定是 2022（_random_split），与这里的种子无关，
    因此 3 个种子用的是同一份划分，差别只来自训练本身的随机性（这也是做多种子重复实验时通常想要的）。
  * 仍然开着 cudnn.benchmark / 混合精度（train.py 里的设置），同一个种子重跑结果可能有微小差异，这是正常的。

每组的目录内容（train.py 在该目录下运行，所以它原本写在当前目录的文件都落在这里，互不覆盖）：
    output_<数据集>.txt                      train.py 的每轮日志
    IC-AMC-<数据集>-<时间>-<acc>.pkl  验证损失最低的权重（test.py 用它）
    train_process_<数据集>.csv               每个 epoch 的 loss / acc / lr
    results/                                 test.py 的输出（acc_vs_snr_*.csv、各种图和混淆矩阵）
    run_info.json / done.json                本脚本写的运行信息 / 训练完成标记

全部结束后在 <root> 下生成：
    run_status.json                  每组的状态
    summary.csv / summary.txt        每组的测试准确率 + 每个数据集 3 个种子的 均值±标准差（样本标准差 ddof=1）
    acc_vs_snr_mean_<数据集>.csv     每个 SNR 下 3 个种子的准确率、均值、标准差

特性：
  * 每组是独立子进程：某一组崩溃（如显存溢出）不影响后面的实验，显存也会彻底释放。
  * 控制台直接显示 train.py 的 tqdm 进度条和每轮汇总。
  * 已完成的组（目录里有 done.json）自动跳过；测试结果已存在也跳过，所以中断后重新执行同一条命令即可续跑。
    注意：训练中途被打断的那一组会从头重训（train.py 没有断点续训）。
  * Windows 下运行期间自动阻止系统休眠（屏幕仍可关闭）。
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

DATASETS = ["rml2016", "rml2018"]
SEEDS = [42, 1, 2]

EXPERIMENTS = []          # 每项 = (目录名, 数据集, 种子)；目录名以 exp 开头，--only 按前缀匹配
for _ds in DATASETS:
    for _sd in SEEDS:
        EXPERIMENTS.append((f"exp{len(EXPERIMENTS) + 1}_{_ds}_s{_sd}", _ds, _sd))


def _launch_child(argv):
    """python run_rml_seeds.py --_launch <seed> <脚本.py> [脚本的参数...]  （内部使用，不用手动调用）"""
    seed = int(argv[0])
    script = os.path.abspath(argv[1])
    rest = argv[2:]
    import random
    import runpy
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    sys.path.insert(0, os.path.dirname(script))
    sys.argv = [script] + rest
    print(f"[seed] random / numpy / torch 随机种子 = {seed}", flush=True)
    runpy.run_path(script, run_name="__main__")


def now():
    return time.strftime("%m-%d %H:%M:%S")


def keep_awake(on):
    """Windows：运行期间不让系统自动休眠。其它系统忽略。"""
    if os.name != "nt":
        return
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(
            ES_CONTINUOUS | ES_SYSTEM_REQUIRED if on else ES_CONTINUOUS)
    except Exception:
        pass


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def find_best_weights(out_dir, tag, since):
    """
    找 train.py 保存的“验证损失最低”的权重 IC-AMC-<tag>-<时间>-<acc>.pkl
    （名字里带 -train- 的是“训练集最优”权重，不用）。since 不为 None 时只认修改时间不早于它的文件，避免 --force 重跑时选到旧权重。
    """
    train_prefix = f"IC-AMC-{tag}-train-"
    files = [f for f in glob.glob(os.path.join(out_dir, f"IC-AMC-{tag}-*.pkl"))
             if not os.path.basename(f).startswith(train_prefix)]
    if since is not None:
        files = [f for f in files if os.path.getmtime(f) >= since - 5]
    files.sort(key=os.path.getmtime, reverse=True)
    return files[0] if files else None


def train_curve_info(out_dir, tag):
    """从 train_process_<tag>.csv 里取 验证损失最低的 epoch / 该 epoch 的验证准确率 / 实际训练轮数。读不到返回空字典。"""
    p = os.path.join(out_dir, f"train_process_{tag}.csv")
    if not os.path.exists(p):
        return {}
    try:
        import pandas as pd
        t = pd.read_csv(p)
        k = int(t["val_loss_all"].values.argmin())
        return {"epochs_run": int(len(t)), "best_epoch": int(t["epoch"].iloc[k]),
                "best_val_loss": float(t["val_loss_all"].iloc[k]), "best_val_acc": float(t["val_acc_all"].iloc[k])}
    except Exception as e:
        print(f"[警告] 读取 {p} 失败: {e!r}", flush=True)
        return {}


def run_train(name, ds, seed, out_dir, here, cfg, data_path, passthrough, env, force):
    """返回 (状态字符串, 权重路径或 None)。已完成的组直接跳过。"""
    done_flag = os.path.join(out_dir, "done.json")
    if not force and os.path.exists(done_flag):
        info = read_json(done_flag) or {}
        w = info.get("weights")
        w = os.path.join(out_dir, w) if w else None
        if w and os.path.exists(w):
            print(f"[{now()}] [跳过] {name} 训练已完成", flush=True)
            return "done (previous run)", w
        print(f"[{now()}] [{name}] done.json 在，但权重文件找不到，重新训练", flush=True)
    if os.path.exists(done_flag):                        # 重跑前先清掉旧标记，避免崩溃后被误判为“已完成”
        os.remove(done_flag)

    train_py = os.path.join(here, "train.py")
    cmd = [sys.executable, os.path.abspath(__file__), "--_launch", str(seed), train_py,
           *passthrough, "--dataset", ds, "--cfg", cfg]
    if data_path:
        cmd += ["--path", data_path]
    write_json(os.path.join(out_dir, "run_info.json"),
               {"name": name, "dataset": ds, "seed": seed, "cmd": cmd, "start": time.strftime("%Y-%m-%d %H:%M:%S")})
    print(f"[{now()}] 开始训练 {name}  (dataset={ds}, seed={seed})\n    {' '.join(cmd)}", flush=True)
    t0 = time.time()
    ret = subprocess.run(cmd, env=dict(env, PYTHONHASHSEED=str(seed)), cwd=out_dir).returncode
    hours = (time.time() - t0) / 3600
    weights = find_best_weights(out_dir, ds, t0) if ret == 0 else None
    if ret == 0 and weights:
        info = {"dataset": ds, "seed": seed, "weights": os.path.basename(weights), "hours": round(hours, 3),
                "finished": time.strftime("%Y-%m-%d %H:%M:%S"), **train_curve_info(out_dir, ds)}
        write_json(done_flag, info)
        return f"OK (returncode=0, {hours:.2f}h)", weights
    why = f"returncode={ret}" if ret != 0 else "训练正常退出但没找到验证最优权重 .pkl"
    msg = f"FAILED ({why}, {hours:.2f}h)"
    with open(os.path.join(out_dir, "train_log.txt"), "a", encoding="utf-8") as log:
        log.write(f"\n[run_rml_seeds] {name}: {msg}\n")
    return msg, None


def run_test(name, ds, out_dir, weights, here, cfg, data_path, cm_snr, env, force):
    """训练完成后跑 test.py。结果在 <out_dir>/results。返回状态字符串，以 FAILED 开头表示失败。"""
    res_dir = os.path.join(out_dir, "results")
    marker = os.path.join(res_dir, "test_done.json")
    if not force and os.path.exists(marker):
        print(f"[{now()}] [跳过] {name} 测试已有结果", flush=True)
        return "OK (已有结果)"
    cmd = [sys.executable, os.path.join(here, "test.py"), "--dataset", ds, "--cfg", cfg,
           "--weights", weights, "--out_dir", res_dir]
    if data_path:
        cmd += ["--path", data_path]
    if cm_snr is not None:
        cmd += ["--cm_snr", str(cm_snr)]
    print(f"[{now()}] 开始测试 {name}\n    {' '.join(cmd)}", flush=True)
    t0 = time.time()
    ret = subprocess.run(cmd, env=env, cwd=out_dir).returncode
    hours = (time.time() - t0) / 3600
    if ret == 0:
        os.makedirs(res_dir, exist_ok=True)
        write_json(marker, {"weights": os.path.basename(weights), "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
        return f"OK ({hours:.2f}h)"
    return f"FAILED (test.py returncode={ret}, {hours:.2f}h)"


def summarize(root, exps):
    """读取各组 results/acc_vs_snr_<数据集>.csv，生成 summary.csv / summary.txt / acc_vs_snr_mean_<数据集>.csv。"""
    import pandas as pd
    rows, per_snr = [], {}
    for name, ds, seed in exps:
        out_dir = os.path.join(root, name)
        p = os.path.join(out_dir, "results", f"acc_vs_snr_{ds}.csv")
        if not os.path.exists(p):
            continue
        t = pd.read_csv(p, encoding="utf-8-sig")
        n = t["num_samples"].astype(float)
        snr = t["snr"].astype(float)
        zero = t[(snr - 0.0).abs() < 1e-6]
        dinfo = read_json(os.path.join(out_dir, "done.json")) or {}
        rows.append({
            "name": name, "dataset": ds, "seed": seed,
            "epochs_run": dinfo.get("epochs_run"), "best_epoch": dinfo.get("best_epoch"),
            "best_val_acc": dinfo.get("best_val_acc"),
            "test_acc_overall": float((t["overall"] * n).sum() / n.sum()),      # 按各 SNR 样本数加权 = 整个测试集的准确率
            "test_acc_0dB": float(zero["overall"].iloc[0]) if len(zero) else None,
            "test_acc_maxSNR": float(t["overall"].iloc[-1]), "maxSNR": float(snr.iloc[-1]),
        })
        per_snr.setdefault(ds, {})[seed] = t.set_index("snr")["overall"]
    if not rows:
        print("[汇总] 没有找到任何测试结果，跳过", flush=True)
        return
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(root, "summary.csv"), index=False, encoding="utf-8-sig")

    def pct(x):
        return "   -  " if x is None or x != x else f"{100 * x:6.2f}"

    metrics = [("test_acc_overall", "整体"), ("test_acc_0dB", "0dB"), ("test_acc_maxSNR", "最高SNR")]
    lines = ["每组结果（准确率 %，测试集）", "-" * 78,
             f"{'实验':<22}{'种子':>5}{'轮数':>6}{'最优epoch':>10}{'验证acc':>9}{'整体':>8}{'0dB':>8}{'最高SNR':>9}"]
    for r in rows:
        lines.append(f"{r['name']:<22}{r['seed']:>5}{str(r['epochs_run'] or '-'):>6}{str(r['best_epoch'] if r['best_epoch'] is not None else '-'):>10}"
                     f"{pct(r['best_val_acc']):>9}{pct(r['test_acc_overall']):>8}{pct(r['test_acc_0dB']):>8}{pct(r['test_acc_maxSNR']):>9}")
    lines += ["", "每个数据集的 均值 ± 标准差（样本标准差 ddof=1，只有 1 个种子时不给标准差）", "-" * 78]
    for ds in DATASETS:
        sub = df[df["dataset"] == ds]
        if sub.empty:
            continue
        parts = []
        for col, label in metrics:
            v = sub[col].dropna()
            if v.empty:
                continue
            sd = f" ± {100 * v.std(ddof=1):.2f}" if len(v) > 1 else ""
            parts.append(f"{label} {100 * v.mean():.2f}{sd}")
        lines.append(f"{ds}  (种子 {', '.join(str(s) for s in sub['seed'])}):  " + "   ".join(parts))
    maxsnr = {ds: df[df["dataset"] == ds]["maxSNR"].iloc[0] for ds in df["dataset"].unique()}
    lines.append("（“最高SNR”列：" + "，".join(f"{ds} = {v:g} dB" for ds, v in maxsnr.items()) + "）")
    text = "\n".join(lines)
    with open(os.path.join(root, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print("\n" + text, flush=True)

    for ds, d in per_snr.items():          # 每个 SNR 下各种子的准确率 + 均值 / 标准差，可直接画曲线
        t = pd.DataFrame({f"seed{s}": v for s, v in d.items()})
        t.insert(0, "mean", t.mean(axis=1))
        t.insert(1, "std", t.drop(columns=["mean"]).std(axis=1, ddof=1) if t.shape[1] > 2 else float("nan"))
        t.to_csv(os.path.join(root, f"acc_vs_snr_mean_{ds}.csv"), encoding="utf-8-sig")
    print(f"[汇总] 已写入 {os.path.join(root, 'summary.txt')} / summary.csv / acc_vs_snr_mean_*.csv", flush=True)


def main():
    ap = argparse.ArgumentParser(description="先 rml2016 再 rml2018，各用随机种子 42 / 1 / 2 训练并测试；其余参数转发给 train.py")
    ap.add_argument("--root", type=str, default="./runs/seeds", help="所有实验输出的根目录")
    ap.add_argument("--only", type=str, default="", help="只跑指定的几组（逗号分隔，写目录名前缀，如 exp1,exp4）")
    ap.add_argument("--force", action="store_true", help="忽略已完成标记，全部重跑（训练和测试都重跑）")
    ap.add_argument("--no_test", action="store_true", help="只训练，不在训练后自动跑 test.py")
    ap.add_argument("--cfg", type=str, default="", help="配置文件，默认用本脚本同目录的 cfgs.yaml")
    ap.add_argument("--path_rml2016", type=str, default="", help="rml2016 数据文件（不写则用 cfgs.yaml 里的路径）")
    ap.add_argument("--path_rml2018", type=str, default="", help="rml2018 数据文件（不写则用 cfgs.yaml 里的路径）")
    ap.add_argument("--cm_snr", type=float, default=None, help="转给 test.py 的 --cm_snr（不写则用 test.py 默认值）")
    args, passthrough = ap.parse_known_args()

    here = os.path.dirname(os.path.abspath(__file__))
    cfg = os.path.abspath(args.cfg) if args.cfg else os.path.join(here, "cfgs.yaml")
    for need in (cfg, os.path.join(here, "train.py"), os.path.join(here, "test.py")):
        if not os.path.exists(need):
            sys.exit(f"找不到 {need}；请把本脚本放在 train.py / test.py / cfgs.yaml 所在目录")
    data_paths = {"rml2016": args.path_rml2016 or None, "rml2018": args.path_rml2018 or None}

    only = [s.strip() for s in args.only.split(",") if s.strip()]
    todo = [e for e in EXPERIMENTS if not only or any(e[0].startswith(o) for o in only)]
    if not todo:
        sys.exit(f"--only {args.only} 没有匹配到任何实验，可选: {[e[0] for e in EXPERIMENTS]}")

    root = os.path.abspath(args.root)          # 用绝对路径：子进程的工作目录是各组自己的目录，相对路径会错位
    os.makedirs(root, exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    status_path = os.path.join(root, "run_status.json")
    results = read_json(status_path) if os.path.exists(status_path) else None
    results = results if isinstance(results, dict) else {}       # 续跑时保留之前的记录

    keep_awake(True)
    t_all = time.time()
    try:
        for i, (name, ds, seed) in enumerate(todo, 1):
            print(f"\n[{now()}] ===== ({i}/{len(todo)}) {name} =====", flush=True)
            out_dir = os.path.join(root, name)
            os.makedirs(out_dir, exist_ok=True)
            status, weights = run_train(name, ds, seed, out_dir, here, cfg, data_paths[ds], passthrough, env, args.force)
            results[name] = status
            write_json(status_path, results)
            print(f"[{now()}] 训练结束 {name}: {status}", flush=True)
            if weights and not args.no_test:             # 训练成功 -> 接着测试；测试失败不影响后面的实验
                results[f"{name}::test"] = run_test(name, ds, out_dir, weights, here, cfg, data_paths[ds],
                                                    args.cm_snr, env, args.force)
                write_json(status_path, results)
                print(f"[{now()}] 测试结束 {name}: {results[f'{name}::test']}", flush=True)
    finally:
        keep_awake(False)

    print(f"\n[{now()}] 全部结束，总耗时 {(time.time() - t_all) / 3600:.2f}h。状态: {status_path}", flush=True)
    failed = [n for n, r in results.items() if str(r).startswith("FAILED")]
    if failed:
        print(f"注意：以下实验/步骤失败，请查看各自目录下的 output_<数据集>.txt 和控制台输出: {failed}", flush=True)
    try:                                                 # 即使有失败的组也汇总已完成的
        summarize(root, EXPERIMENTS)
    except Exception as e:
        print(f"[汇总] 失败（不影响已有结果）: {e!r}", flush=True)

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--_launch":
        _launch_child(sys.argv[2:])
    else:
        if len(sys.argv) == 1:      # 直接点运行按钮(没有命令行参数)时, 使用下面这组默认参数; 在控制台写了参数则以控制台为准
            sys.argv += ["--root", os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs"),
                         "--no_amp"]                     # 训练与验证都用 fp32
        main()

