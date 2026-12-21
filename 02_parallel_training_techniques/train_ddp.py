import os, time, argparse
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from transformers import AutoTokenizer, AutoModelForSequenceClassification

def setup_polaris_ddp():
    rank = int(os.environ.get("PMI_RANK", os.environ.get("RANK", 0)))
    world_size = int(os.environ.get("PMI_SIZE", os.environ.get("WORLD_SIZE", 1)))
    local_rank = int(os.environ.get("PMI_LOCAL_RANK", os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    return rank, world_size, local_rank

class CTCFDataset(Dataset):
    def __init__(self, seqs_file, labels_file, tokenizer, max_len=200):
        with open(seqs_file) as f:
            self.seqs = [" ".join([l.strip()[i:i+6] for i in range(len(l.strip()) - 5)]) for l in f if l.strip()]
        with open(labels_file) as f:
            self.labels = [int(l.strip()) for l in f if l.strip()]
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        enc = self.tokenizer(self.seqs[idx], truncation=True, padding="max_length", max_length=self.max_len, return_tensors="pt")
        return enc["input_ids"].squeeze(0), enc["attention_mask"].squeeze(0), torch.tensor(self.labels[idx], dtype=torch.long)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-5)
    args = parser.parse_args()

    rank, world_size, local_rank = setup_polaris_ddp()
    device = torch.device(f"cuda:{local_rank}")

    tokenizer = AutoTokenizer.from_pretrained(os.environ["DNA_LLM_DNABERT"], local_files_only=True)
    dataset = CTCFDataset(os.path.join(os.environ["DNA_LLM_DATA"], "seqs.txt"), os.path.join(os.environ["DNA_LLM_DATA"], "labels.txt"), tokenizer)

    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=42)
    loader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True)

    model = AutoModelForSequenceClassification.from_pretrained(os.environ["DNA_LLM_DNABERT"], num_labels=2, local_files_only=True).to(device)
    model = DDP(model, device_ids=[local_rank])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr * world_size)

    if rank == 0:
        print(f"DDP Active | Total GPUs: {world_size} | Global Batch Size: {args.batch_size * world_size}")

    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        model.train()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        total_loss = 0.0

        for input_ids, attention_mask, labels in loader:
            input_ids, attention_mask, labels = input_ids.to(device), attention_mask.to(device), labels.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        if rank == 0:
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
            print(f"Epoch {epoch+1}/{args.epochs} | Loss: {total_loss/len(loader):.4f} | Time: {elapsed:.2f}s | Throughput: {len(dataset)/elapsed:.1f} seq/s | Peak VRAM: {peak_gb:.2f} GB")

    dist.destroy_process_group()

if __name__ == "__main__":
    main()
