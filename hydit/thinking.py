import torch
import time

def occupy_gpu(gpu_id):
    device = torch.device(f'cuda:{gpu_id}')
    print(f"占用GPU {gpu_id}")
    
    # 分配大量显存
    tensors = []
    try:
        # 占满显存
        for i in range(100):
            tensor = torch.randn(6400, 6400, device=device)
            tensors.append(tensor)
    except:
        pass
    
    # 持续计算占满GPU
    a = torch.randn(12800, 1280, device=device)
    b = torch.randn(1280, 12800, device=device)
    
    while True:
        c = torch.mm(a, b)
        c = torch.relu(c)

if __name__ == "__main__":
    import threading
    
    # 获取GPU数量
    num_gpus = torch.cuda.device_count()
    print(f"找到 {num_gpus} 个GPU，全部占满")
    
    # 在每个GPU上启动线程
    threads = []
    for i in range(num_gpus):
        t = threading.Thread(target=occupy_gpu, args=(i,))
        t.start()
        threads.append(t)
    
    # 等待
    for t in threads:
        t.join()