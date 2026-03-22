#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量提交 VASP 过渡态(Dimer/单点TS) 计算脚本
- 仅依赖 Python 标准库
- 适用于 Linux + Slurm 环境
"""

import argparse
import csv
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple, Dict, Optional

# 完成判据关键词（可按需要补充）
DEFAULT_COMPLETE_KEYWORDS = [
    "General timing and accounting",
    "reached required accuracy",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="批量提交 VASP 过渡态(Dimer/单点TS) 计算任务",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # 必选/常用参数
    parser.add_argument(
        "--root",
        default=None,
        help="根目录，包含多个体系子目录(默认：脚本所在目录)",
    )
    # 只保留 dimer 模式，无需选择模式
    parser.add_argument("--partition", default=None,
                        help="Slurm 分区名(不设置则使用已有 run 脚本提交)")
    parser.add_argument("--time", default="24:00:00", help="Slurm 时间，如 24:00:00")
    parser.add_argument("--nodes", type=int, default=1, help="节点数")
    parser.add_argument("--ntasks", type=int, default=None, help="总任务数(可选)")
    parser.add_argument("--ntasks-per-node", type=int, default=None,
                        help="每节点任务数(可选)")
    parser.add_argument("--vasp-cmd", default="srun vasp_std",
                        help="VASP 启动命令，如 'srun vasp_std'")

    # 常用可选参数
    parser.add_argument(
        "--depth",
        type=int,
        default=-1,
        help="扫描 root 目录的递归深度(-1 表示不限制)",
    )
    parser.add_argument("--force", action="store_true",
                        help="忽略已提交标记文件，强制提交")
    parser.add_argument("--job-prefix", default="TS",
                        help="作业名前缀")
    parser.add_argument("--job-script-name", default="job.slurm",
                        help="生成的作业脚本文件名")
    parser.add_argument("--template", default=None,
                        help="自定义 Slurm 脚本模板文件路径")
    parser.add_argument("--pre-cmd", default=None,
                        help="作业脚本中 vasp 命令前插入的环境初始化命令(可多行，用 \\n)")
    parser.add_argument("--pre-cmd-file", default=None,
                        help="包含预处理命令的文件路径")
    parser.add_argument("--max-submit", type=int, default=None,
                        help="本次最多提交多少个任务")
    parser.add_argument("--no-squeue", action="store_true",
                        help="不使用 squeue 检查队列重复作业名")
    parser.add_argument("--kpoints-template", default=None,
                        help="dimer 缺少 KPOINTS 时使用的模板(可选)")
    parser.add_argument("--potcar-template", default=None,
                        help="dimer 缺少 POTCAR 时使用的模板(可选)")
    parser.add_argument("--log-file", default="submit_log.csv",
                        help="提交日志文件(CSV)")
    return parser.parse_args()


def read_text_safe(path: Path) -> str:
    """安全读取文本文件，读不到则返回空串。"""
    try:
        return path.read_text(errors="ignore")
    except Exception:
        return ""


def scan_dirs(root: Path, depth: int) -> List[Path]:
    """扫描 root 目录，按深度收集所有候选目录。"""
    results = []
    unlimited = depth < 0
    # 使用 BFS 限定深度，避免扫描过深
    queue = [(root, 0)]
    while queue:
        cur, d = queue.pop(0)
        if (not unlimited) and d > depth:
            continue
        if cur.is_dir():
            results.append(cur)
            if unlimited or d < depth:
                for child in cur.iterdir():
                    if child.is_dir():
                        queue.append((child, d + 1))
    return results


def detect_mode(path: Path) -> Optional[str]:
    """仅识别 dimer/单点TS 目录，其它返回 None。"""
    # 仅当当前路径名为 DIMER 时判定为 dimer
    if path.name == "DIMER":
        return "dimer"
    return None


def write_default_kpoints(path: Path) -> None:
    """写入一份默认 KPOINTS，用于新生成。"""
    kpoints_text = (
        "Auto\n"
        "0\n"
        "G\n"
        "3 3 1\n"
        "0.  0.  0.\n"
    )
    (path / "KPOINTS").write_text(kpoints_text)


def copy_template(src: Path, dst: Path) -> None:
    """从模板文件复制到目标。"""
    shutil.copyfile(str(src), str(dst))


def find_potcar_template(path: Path, root: Path, template: Optional[str]) -> Optional[Path]:
    """尝试寻找可用的 POTCAR 模板。"""
    if template:
        tpath = Path(template)
        if tpath.exists():
            return tpath
    # 优先尝试 root/POTCAR
    root_potcar = root / "POTCAR"
    if root_potcar.exists():
        return root_potcar
    # 向上搜索直至 root
    cur = path.parent
    while True:
        cand = cur / "POTCAR"
        if cand.exists():
            return cand
        if cur == root or cur.parent == cur:
            break
        cur = cur.parent
    return None


def ensure_dimer_inputs(path: Path, root: Path, args: argparse.Namespace) -> Tuple[bool, str]:
    """dimer 缺失 KPOINTS/POTCAR 时自动生成，返回(是否可提交, 原因)。"""
    notes = []

    # POSCAR/INCAR 必须有，不做自动生成
    for f in ["POSCAR", "INCAR"]:
        if not (path / f).exists():
            return False, f"缺少 {f}"

    # MODECAR 不存在则尝试从上级目录用 POSCARis/POSCARfs 生成
    modecar = path / "MODECAR"
    if not modecar.exists():
        parent = path.parent
        poscar_is = parent / "POSCARis"
        poscar_fs = parent / "POSCARfs"
        if not poscar_is.exists() or not poscar_fs.exists():
            return False, "缺少 MODECAR 且上级目录无 POSCARis/POSCARfs"
        try:
            cp = subprocess.run(
                ["modemake.pl", "POSCARis", "POSCARfs"],
                cwd=str(parent),
                capture_output=True,
                text=True,
                check=False,
            )
            if cp.returncode != 0:
                return False, f"MODECAR 生成失败: {cp.stderr.strip() or cp.stdout.strip()}"
        except Exception as e:
            return False, f"MODECAR 生成失败: {e}"

        parent_modecar = parent / "MODECAR"
        if not parent_modecar.exists():
            return False, "MODECAR 生成失败: 未找到上级目录 MODECAR"
        copy_template(parent_modecar, modecar)
        notes.append("已生成 MODECAR(来自上级 POSCARis/POSCARfs)")

    # KPOINTS 不存在则自动生成
    kpoints = path / "KPOINTS"
    if not kpoints.exists():
        if args.kpoints_template:
            tpath = Path(args.kpoints_template)
            if tpath.exists():
                copy_template(tpath, kpoints)
                notes.append("已生成 KPOINTS(模板)")
            else:
                try:
                    cp = subprocess.run(
                        ["qvasp", "-k"],
                        cwd=str(path),
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    if cp.returncode != 0:
                        return False, f"KPOINTS 生成失败: {cp.stderr.strip() or cp.stdout.strip()}"
                except Exception as e:
                    return False, f"KPOINTS 生成失败: {e}"
                if not kpoints.exists():
                    return False, "KPOINTS 生成失败: 未找到 KPOINTS"
                notes.append("已生成 KPOINTS(qvasp -k)")
        else:
            try:
                cp = subprocess.run(
                    ["qvasp", "-k"],
                    cwd=str(path),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if cp.returncode != 0:
                    return False, f"KPOINTS 生成失败: {cp.stderr.strip() or cp.stdout.strip()}"
            except Exception as e:
                return False, f"KPOINTS 生成失败: {e}"
            if not kpoints.exists():
                return False, "KPOINTS 生成失败: 未找到 KPOINTS"
            notes.append("已生成 KPOINTS(qvasp -k)")

    # POTCAR 不存在则尝试从模板或使用 vaspkit 生成
    potcar = path / "POTCAR"
    if not potcar.exists():
        if args.potcar_template:
            tpath = Path(args.potcar_template)
            if tpath.exists():
                copy_template(tpath, potcar)
                notes.append("已生成 POTCAR(模板)")
            else:
                try:
                    cp = subprocess.run(
                        ["vaspkit"],
                        input="103\n",
                        cwd=str(path),
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    if cp.returncode != 0:
                        return False, f"POTCAR 生成失败: {cp.stderr.strip() or cp.stdout.strip()}"
                except Exception as e:
                    return False, f"POTCAR 生成失败: {e}"
                if not potcar.exists():
                    return False, "POTCAR 生成失败: 未找到 POTCAR"
                notes.append("已生成 POTCAR(vaspkit 103)")
        else:
            try:
                cp = subprocess.run(
                    ["vaspkit"],
                    input="103\n",
                    cwd=str(path),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if cp.returncode != 0:
                    return False, f"POTCAR 生成失败: {cp.stderr.strip() or cp.stdout.strip()}"
            except Exception as e:
                return False, f"POTCAR 生成失败: {e}"
            if not potcar.exists():
                return False, "POTCAR 生成失败: 未找到 POTCAR"
            notes.append("已生成 POTCAR(vaspkit 103)")

    return True, "; ".join(notes) if notes else "OK"


def check_inputs(path: Path, mode: str, root: Path,
                 args: argparse.Namespace) -> Tuple[bool, str]:
    """提交前输入检查，返回(是否可提交, 原因/说明)"""
    if mode == "dimer":
        return ensure_dimer_inputs(path, root, args)

    return False, "未知模式"


def has_submitted_marker(path: Path) -> bool:
    """判断是否已有提交标记文件。"""
    return (path / ".submitted").exists() or (path / ".submitted.json").exists()


def mark_submitted(path: Path, info: Dict) -> None:
    """写入提交标记文件，记录提交信息。"""
    marker = path / ".submitted.json"
    try:
        marker.write_text(json.dumps(info, ensure_ascii=False, indent=2))
    except Exception:
        # 失败也不致命，只要不中断提交
        pass


def read_squeue_jobnames(user: str) -> List[str]:
    """通过 squeue 获取当前队列的作业名列表。"""
    try:
        cp = subprocess.run(
            ["squeue", "-u", user, "-h", "-o", "%j"],
            capture_output=True, text=True, check=False
        )
        if cp.returncode != 0:
            return []
        lines = [line.strip() for line in cp.stdout.splitlines() if line.strip()]
        return lines
    except Exception:
        return []


def is_completed_outcar(outcar: Path, keywords: List[str]) -> bool:
    """判断 OUTCAR 是否包含完成关键词。"""
    text = read_text_safe(outcar)
    for kw in keywords:
        if kw in text:
            return True
    return False


def check_completed(path: Path, mode: str,
                    keywords: List[str]) -> Tuple[bool, str]:
    """判断任务是否已完成，返回(完成与否, 说明)"""
    if mode == "dimer":
        outcar = path / "OUTCAR"
        if outcar.exists() and is_completed_outcar(outcar, keywords):
            return True, "OUTCAR 显示已完成"
        return False, "未完成"
    return False, "未知模式"


def default_slurm_template() -> str:
    """默认 Slurm 作业模板。"""
    return (
        "#!/bin/bash\n"
        "#SBATCH --job-name={job_name}\n"
        "#SBATCH --partition={partition}\n"
        "#SBATCH --nodes={nodes}\n"
        "{ntasks_line}"
        "#SBATCH --time={time}\n"
        "{mem_line}"
        "#SBATCH --output={job_name}.out\n"
        "#SBATCH --error={job_name}.err\n"
        "\n"
        "set -e\n"
        "\n"
        "{pre_cmd}\n"
        "cd {workdir}\n"
        "{vasp_cmd}\n"
    )


def load_pre_cmd(args: argparse.Namespace) -> str:
    """获取用户指定的预处理命令。"""
    if args.pre_cmd_file:
        path = Path(args.pre_cmd_file)
        if path.exists():
            return path.read_text()
    if args.pre_cmd:
        return args.pre_cmd.replace("\\n", "\n")
    return ""


def write_job_script(path: Path, args: argparse.Namespace,
                     job_name: str) -> Path:
    """写入作业脚本，支持模板文件覆盖。"""
    ntasks_line = ""
    if args.ntasks is not None:
        ntasks_line = f"#SBATCH --ntasks={args.ntasks}\n"
    elif args.ntasks_per_node is not None:
        ntasks_line = f"#SBATCH --ntasks-per-node={args.ntasks_per_node}\n"
    # 允许 mem 通过环境变量传入(可扩展)
    mem_line = ""
    mem_env = os.environ.get("SLURM_MEM")
    if mem_env:
        mem_line = f"#SBATCH --mem={mem_env}\n"

    pre_cmd = load_pre_cmd(args)
    template = None
    if args.template:
        tpath = Path(args.template)
        if tpath.exists():
            template = tpath.read_text()
    if template is None:
        template = default_slurm_template()

    script_text = template.format(
        job_name=job_name,
        partition=args.partition,
        nodes=args.nodes,
        ntasks_line=ntasks_line,
        time=args.time,
        mem_line=mem_line,
        pre_cmd=pre_cmd,
        workdir=str(path),
        vasp_cmd=args.vasp_cmd,
    )

    script_path = path / args.job_script_name
    script_path.write_text(script_text)
    return script_path


def submit_job(script_path: Path) -> Tuple[bool, str]:
    """使用 sbatch 提交作业，返回(成功与否, jobid/错误)。"""
    try:
        cp = subprocess.run(
            ["sbatch", str(script_path)],
            capture_output=True, text=True, check=False
        )
        if cp.returncode != 0:
            return False, cp.stderr.strip() or "sbatch 失败"
        # Slurm 通常返回: Submitted batch job <jobid>
        stdout = cp.stdout.strip()
        m = re.search(r"Submitted batch job (\d+)", stdout)
        if m:
            return True, m.group(1)
        return True, stdout
    except Exception as e:
        return False, str(e)


def submit_job_in_dir(path: Path) -> Tuple[bool, str]:
    """在目录内执行 sbatch run，返回(成功与否, jobid/错误)。"""
    run_path = path / "run"
    if not run_path.exists():
        return False, "缺少提交脚本: run"
    try:
        cp = subprocess.run(
            ["sbatch", "run"],
            cwd=str(path),
            capture_output=True,
            text=True,
            check=False,
        )
        if cp.returncode != 0:
            return False, cp.stderr.strip() or "sbatch 失败"
        stdout = cp.stdout.strip()
        m = re.search(r"Submitted batch job (\d+)", stdout)
        if m:
            return True, m.group(1)
        return True, stdout
    except Exception as e:
        return False, str(e)

def log_result(log_file: Path, row: Dict) -> None:
    """写入 CSV 日志。若不存在则写表头。"""
    file_exists = log_file.exists()
    with log_file.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    args = parse_args()

    # 未指定分区时，使用 DIMER 目录下已有 run 脚本提交

    if args.ntasks is not None and args.ntasks_per_node is not None:
        print("错误：--ntasks 与 --ntasks-per-node 不能同时设置")
        sys.exit(1)

    if args.root is None:
        root = Path(__file__).resolve().parent
    else:
        root = Path(args.root).resolve()
    if not root.is_dir():
        print(f"错误：root 不是目录: {root}")
        sys.exit(1)

    # squeue 作业名列表（可选）
    jobnames_in_queue = []
    if not args.no_squeue:
        user = os.environ.get("USER", "")
        if user:
            jobnames_in_queue = read_squeue_jobnames(user)

    # 扫描目录
    candidates = scan_dirs(root, args.depth)

    # 提交计数
    submit_count = 0
    log_path = root / args.log_file

    for path in candidates:
        # 跳过 root 本身
        if path == root:
            continue

        # 模式判断
        mode = detect_mode(path)
        if mode != "dimer":
            continue

        # 检查输入文件
        ok, input_note = check_inputs(path, mode, root, args)
        status = "跳过"
        jobid = ""
        jobname = f"{args.job_prefix}_{path.name}"
        reason = input_note

        if not ok:
            status = "缺文件"
        else:
            # 是否已完成
            completed, creason = check_completed(
                path, mode, DEFAULT_COMPLETE_KEYWORDS
            )
            if completed:
                status = "完成"
                reason = creason
            else:
                # 是否已提交过
                if has_submitted_marker(path) and not args.force:
                    status = "已提交"
                    reason = "存在提交标记文件"
                else:
                    # squeue 检查重复
                    if (not args.no_squeue) and jobname in jobnames_in_queue:
                        status = "已提交"
                        reason = "队列中存在同名作业"
                    else:
                        # 写作业脚本并提交
                        if args.partition is None:
                            success, info = submit_job_in_dir(path)
                            if success:
                                status = "提交"
                                jobid = info
                                reason = "sbatch 成功"
                                # 写提交标记
                                mark_submitted(path, {
                                    "time": datetime.datetime.now().isoformat(),
                                    "jobname": jobname,
                                    "jobid": jobid,
                                    "mode": mode,
                                })
                                submit_count += 1
                            else:
                                status = "失败"
                                reason = info
                        else:
                            script_path = write_job_script(path, args, jobname)
                            success, info = submit_job(script_path)
                            if success:
                                status = "提交"
                                jobid = info
                                reason = "sbatch 成功"
                                # 写提交标记
                                mark_submitted(path, {
                                    "time": datetime.datetime.now().isoformat(),
                                    "jobname": jobname,
                                    "jobid": jobid,
                                    "mode": mode,
                                })
                                submit_count += 1
                            else:
                                status = "失败"
                                reason = info

        # 若输入有自动生成信息，追加到提交/干跑结果中
        if input_note and input_note != "OK" and status in ("提交",):
            reason = f"{reason}; {input_note}"

        # 写日志
        log_result(log_path, {
            "time": datetime.datetime.now().isoformat(),
            "path": str(path),
            "mode": mode,
            "jobname": jobname,
            "jobid": jobid,
            "status": status,
            "reason": reason,
        })

        # 若达到最大提交数，停止
        if args.max_submit is not None and submit_count >= args.max_submit:
            break

    print("完成：请查看日志", log_path)


if __name__ == "__main__":
    main()
