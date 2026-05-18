# 用于测试并行版本 final.py
# 监控整个进程树（主进程+所有子进程）的内存占用

default_script_path = "pagerank.py"

import psutil
import subprocess
import time
import sys
import os

def get_process_tree_memory(process):
    """获取进程及其所有子进程的内存总和（RSS）。"""
    try:
        total_memory = process.memory_info().rss / (1024 * 1024)
        
        # 获取所有子进程
        children = process.children(recursive=True)
        for child in children:
            try:
                total_memory += child.memory_info().rss / (1024 * 1024)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        
        return total_memory
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return 0.0

def monitor_memory_parallel(script_path, *args):
    """监控并行程序的内存（主进程+子进程树）。"""
    cmd = [sys.executable, script_path] + list(args)
    start_time = time.time()
    
    process = subprocess.Popen(cmd)
    p = psutil.Process(process.pid)
    max_memory = 0
    
    try:
        while process.poll() is None:
            try:
                memory_used = get_process_tree_memory(p)
                max_memory = max(max_memory, memory_used)
                
                print(f"\r memory used:{memory_used:.2f} MB, Maximum: {max_memory:.2f} MB", end="")
                
                time.sleep(0.1)
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                break
    except KeyboardInterrupt:
        print("\n KeyboardInterrupt")
        process.kill()
    
    process.wait()
    
    end_time = time.time()
    run_time = end_time - start_time
    
    print(f"\n Time elapsed: {run_time:.2f} s")
    print(f"Maximum: {max_memory:.2f} MB")
    
    with open("memory_usage_log.txt", "a", encoding='utf-8') as f:
        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {os.path.basename(script_path)} (parallel)\n")
        f.write(f"Maximum: {max_memory:.2f} MB\n")
        f.write(f"Time: {run_time:.2f} s\n\n")
    
    return max_memory, run_time

def main():
    total_memory = 0
    total_time = 0
    epochs = 10
    
    for i in range(epochs):
        if len(sys.argv) > 1:
            script_path = sys.argv[1]
            args = sys.argv[2:]
        else:
            script_path = default_script_path
            args = []
        
        if not os.path.exists(script_path):
            print(f"path '{script_path}' invalid")
            sys.exit(1)
        
        print(f"\n=== Epoch {i+1}/{epochs} ===")
        max_memory, run_time = monitor_memory_parallel(script_path, *args)
        total_memory += max_memory
        total_time += run_time
    
    avg_memory = total_memory / epochs
    avg_time = total_time / epochs
    
    outfile = open("memory_usage_avg.txt", "a", encoding='utf-8')
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {script_path} (parallel, {epochs} epochs)", file=outfile)
    print(f"avg maximum mem: {avg_memory:.2f} MB", file=outfile)
    print(f"avg time: {avg_time:.2f} s", file=outfile)
    print(f"", file=outfile)
    outfile.close()
    
    print(f"\n=== Summary ===")
    print(f"Average maximum memory: {avg_memory:.2f} MB")
    print(f"Average time: {avg_time:.2f} s")

if __name__ == "__main__":
    main()
