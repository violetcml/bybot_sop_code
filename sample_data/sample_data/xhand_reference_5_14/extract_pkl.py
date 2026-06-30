#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import pickle
import numpy as np


PKL_DIR = os.getcwd()
OUT_DIR = os.path.join(PKL_DIR, "pkl_extract_result")
os.makedirs(OUT_DIR, exist_ok=True)


def json_safe(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [json_safe(v) for v in obj]
    if isinstance(obj, tuple):
        return [json_safe(v) for v in obj]
    return obj


def write_structure(obj, f, name="root", indent=0):
    space = " " * indent

    if isinstance(obj, np.ndarray):
        f.write(f"{space}{name}: ndarray, shape={obj.shape}, dtype={obj.dtype}\n")
        if obj.size > 0:
            f.write(f"{space}preview: {obj.reshape(-1)[:30]}\n")

    elif isinstance(obj, dict):
        f.write(f"{space}{name}: dict, keys={list(obj.keys())}\n")
        for k, v in obj.items():
            write_structure(v, f, str(k), indent + 4)

    elif isinstance(obj, list):
        f.write(f"{space}{name}: list, len={len(obj)}\n")
        if len(obj) > 0:
            write_structure(obj[0], f, name + "[0]", indent + 4)

    elif isinstance(obj, tuple):
        f.write(f"{space}{name}: tuple, len={len(obj)}\n")
        if len(obj) > 0:
            write_structure(obj[0], f, name + "[0]", indent + 4)

    else:
        f.write(f"{space}{name}: {type(obj)}, value={repr(obj)[:500]}\n")


def save_array(obj, prefix):
    if isinstance(obj, np.ndarray):
        np.save(prefix + ".npy", obj)

        arr = obj
        if arr.ndim == 1:
            arr2 = arr.reshape(-1, 1)
        elif arr.ndim == 2:
            arr2 = arr
        else:
            arr2 = arr.reshape(arr.shape[0], -1)

        np.savetxt(prefix + ".csv", arr2, delimiter=",")
        return

    if isinstance(obj, dict):
        for k, v in obj.items():
            safe_k = str(k).replace("/", "_").replace(" ", "_")
            save_array(v, prefix + "_" + safe_k)

    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            save_array(v, prefix + f"_{i:04d}")

    elif isinstance(obj, tuple):
        for i, v in enumerate(obj):
            save_array(v, prefix + f"_{i:04d}")


print("当前读取目录:", PKL_DIR)
print("输出目录:", OUT_DIR)

pkl_files = [f for f in os.listdir(PKL_DIR) if f.endswith(".pkl")]

if not pkl_files:
    print("当前目录没有找到 .pkl 文件")
    exit()

for filename in pkl_files:
    pkl_path = os.path.join(PKL_DIR, filename)
    name = os.path.splitext(filename)[0]

    print("\n正在读取:", pkl_path)

    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    print("读取成功:", filename)
    print("顶层类型:", type(data))

    structure_path = os.path.join(OUT_DIR, name + "_structure.txt")
    raw_path = os.path.join(OUT_DIR, name + "_raw_repr.txt")
    json_path = os.path.join(OUT_DIR, name + ".json")

    with open(structure_path, "w", encoding="utf-8") as f:
        write_structure(data, f, name)

    with open(raw_path, "w", encoding="utf-8") as f:
        f.write(repr(data))

    try:
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(json_safe(data), f, ensure_ascii=False, indent=2)
    except Exception as e:
        print("json 保存失败:", e)

    save_array(data, os.path.join(OUT_DIR, name))

    print("已保存:", structure_path)
    print("已保存:", raw_path)
    print("已保存:", json_path)

print("\n全部完成，结果在:")
print(OUT_DIR)
