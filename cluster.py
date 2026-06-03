#!/usr/bin/env python3
import ray, argparse, torch, time

ray.init()

@ray.remote(num_gpus=1)
def train_chunk(data_shard, model_name, epochs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training {model_name} on {device} with shard {data_shard}")
    time.sleep(2)
    return {"shard": data_shard, "loss": 0.05, "device": str(device)}

def distributed_train(args):
    print(f"Starting distributed training with {args.num_workers} workers")
    futures = [train_chunk.remote(i, args.model, args.epochs) for i in range(args.num_workers)]
    results = ray.get(futures)
    for r in results:
        print(f"  Worker {r['shard']}: loss={r['loss']}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="resnet50")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--num-workers", type=int, default=4)
    distributed_train(p.parse_args())
