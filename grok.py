"""Grokking on modular addition with a one layer transformer.

Setup follows Nanda et al. (2023): inputs are the three tokens "a b =", the model predicts (a + b) mod p at the last
position, full batch AdamW, no LayerNorm. Every run writes a JSON log with train and test loss and accuracy, the total
weight norm and a Fourier sparsity measure of the embedding, plus the final weights.

Example:
    python grok.py --out runs/base_s0 --seed 0
    python grok.py --out runs/wd0.3_s0 --wd 0.3 --seed 0
"""
import argparse, json, math, os, time
import torch
import torch.nn as nn
import torch.nn.functional as F


def get_args(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--out", required=True, help="output folder")
    a.add_argument("--p", type=int, default=113, help="modulus (prime)")
    a.add_argument("--op", default="add", choices=["add", "sub", "mul"])
    a.add_argument("--frac", type=float, default=0.3, help="fraction of all p*p pairs used for training")
    a.add_argument("--d_model", type=int, default=128)
    a.add_argument("--n_heads", type=int, default=4)
    a.add_argument("--d_mlp", type=int, default=512)
    a.add_argument("--n_layers", type=int, default=1)
    a.add_argument("--lr", type=float, default=1e-3)
    a.add_argument("--wd", type=float, default=1.0, help="AdamW weight decay")
    a.add_argument("--beta2", type=float, default=0.98)
    a.add_argument("--init_scale", type=float, default=1.0, help="multiply every initial weight by this")
    a.add_argument("--steps", type=int, default=30000)
    a.add_argument("--warmup", type=int, default=10)
    a.add_argument("--log_every", type=int, default=100)
    a.add_argument("--seed", type=int, default=0, help="seeds the model initialization")
    a.add_argument("--data_seed", type=int, default=None, help="seeds the train/test split (default: same as --seed)")
    a.add_argument("--wd_off_at", type=int, default=None, help="set weight decay to 0 from this step on")
    a.add_argument("--wd_on_at", type=int, default=None, help="train with weight decay 0 until this step, then use --wd")
    a.add_argument("--rescale_at", type=int, default=None, help="at this step, multiply all weights so the total norm becomes --rescale_to")
    a.add_argument("--rescale_to", type=float, default=None)
    a.add_argument("--fix_norm_at", type=int, default=None, help="from this step on, rescale all weights after every update so the total norm stays at --fix_norm_to")
    a.add_argument("--fix_norm_to", type=float, default=None)
    a.add_argument("--stop_after_grok", type=int, default=2000, help="stop this many steps after test accuracy first reaches 99%%; -1 never stops early")
    a.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a.add_argument("--threads", type=int, default=1, help="CPU threads (several runs share a machine)")
    return a.parse_args(argv)


class Transformer(nn.Module):
    """Decoder only transformer without LayerNorm, as in Nanda et al. (2023)."""

    def __init__(self, vocab, d_model, n_heads, d_mlp, n_layers, n_ctx=3):
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)
        self.pos = nn.Parameter(torch.randn(n_ctx, d_model) / math.sqrt(d_model))
        self.blocks = nn.ModuleList()
        for _ in range(n_layers):
            self.blocks.append(nn.ModuleDict(dict(
                qkv=nn.Linear(d_model, 3 * d_model, bias=False),
                o=nn.Linear(d_model, d_model, bias=False),
                fc1=nn.Linear(d_model, d_mlp),
                fc2=nn.Linear(d_mlp, d_model),
            )))
        self.unembed = nn.Linear(d_model, vocab - 1, bias=False)  # predicts one of the p residues
        self.n_heads = n_heads
        nn.init.normal_(self.embed.weight, std=1 / math.sqrt(d_model))

    def forward(self, x):
        h = self.embed(x) + self.pos
        B, T, D = h.shape
        H = self.n_heads
        mask = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        for b in self.blocks:
            q, k, v = b["qkv"](h).view(B, T, 3, H, D // H).permute(2, 0, 3, 1, 4)
            att = (q @ k.transpose(-1, -2)) / math.sqrt(D // H)
            att = att.masked_fill(~mask, float("-inf")).softmax(-1)
            h = h + b["o"]((att @ v).transpose(1, 2).reshape(B, T, D))
            h = h + b["fc2"](F.relu(b["fc1"](h)))
        return self.unembed(h[:, -1])


def make_data(p, op, frac, seed, device):
    a, b = torch.meshgrid(torch.arange(p), torch.arange(p), indexing="ij")
    a, b = a.flatten(), b.flatten()
    y = {"add": a + b, "sub": a - b, "mul": a * b}[op] % p
    x = torch.stack([a, b, torch.full_like(a, p)], 1)  # token p is "="
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(p * p, generator=g)
    n = int(round(frac * p * p))
    tr, te = perm[:n], perm[n:]
    return x[tr].to(device), y[tr].to(device), x[te].to(device), y[te].to(device)


def total_norm(model):
    return math.sqrt(sum(float((w.detach() ** 2).sum()) for w in model.parameters()))


@torch.no_grad()
def fourier_stats(model, p):
    """Share of the embedding's norm in its 10 largest frequencies (Nanda et al. 2023: a model that has grokked
    concentrates the embedding on a handful of frequencies), and the number of frequencies holding 90%."""
    W = model.embed.weight[:p].float()                                  # p x d, one row per number
    F_ = torch.fft.rfft(W, dim=0)                                        # frequencies 0..p//2
    power = (F_.abs() ** 2).sum(1)
    power[1:] = power[1:] * 2 if p % 2 else power[1:]                    # each nonzero frequency appears twice
    power = power[1:] / power[1:].sum()                                  # ignore the constant term
    s = power.sort(descending=True).values
    top10 = float(s[:10].sum())
    k90 = int((s.cumsum(0) < 0.9).sum()) + 1
    return top10, k90, [int(i) + 1 for i in power.argsort(descending=True)[:6]]


def main(argv=None):
    args = get_args(argv)
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(args.threads)
    dev = torch.device(args.device)
    data_seed = args.seed if args.data_seed is None else args.data_seed
    xtr, ytr, xte, yte = make_data(args.p, args.op, args.frac, data_seed, dev)

    torch.manual_seed(args.seed)
    model = Transformer(args.p + 1, args.d_model, args.n_heads, args.d_mlp, args.n_layers).to(dev)
    if args.init_scale != 1.0:
        with torch.no_grad():
            for w in model.parameters():
                w.mul_(args.init_scale)
    n_params = sum(w.numel() for w in model.parameters())
    wd0 = 0.0 if args.wd_on_at is not None else args.wd
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=wd0, betas=(0.9, args.beta2),
                            fused=(dev.type == "cuda"))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup))

    log = dict(config=vars(args), n_params=n_params, n_train=len(ytr), n_test=len(yte), history=[])
    t0, mem_step, grok_step, stop_at = time.time(), None, None, None

    for step in range(args.steps + 1):
        if args.wd_off_at is not None and step == args.wd_off_at:
            for g in opt.param_groups: g["weight_decay"] = 0.0
        if args.wd_on_at is not None and step == args.wd_on_at:
            for g in opt.param_groups: g["weight_decay"] = args.wd
        if args.rescale_at is not None and step == args.rescale_at:
            with torch.no_grad():
                c = args.rescale_to / total_norm(model)
                for w in model.parameters(): w.mul_(c)

        if step % args.log_every == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                out_tr, out_te = model(xtr), model(xte)
                tr_loss, te_loss = float(F.cross_entropy(out_tr, ytr)), float(F.cross_entropy(out_te, yte))
                tr_acc = float((out_tr.argmax(-1) == ytr).float().mean())
                te_acc = float((out_te.argmax(-1) == yte).float().mean())
            top10, k90, freqs = fourier_stats(model, args.p)
            log["history"].append(dict(step=step, train_loss=tr_loss, test_loss=te_loss, train_acc=tr_acc,
                                       test_acc=te_acc, norm=total_norm(model), fourier_top10=top10, fourier_k90=k90,
                                       key_freqs=freqs, time=round(time.time() - t0, 1)))
            if mem_step is None and tr_acc >= 0.99: mem_step = step
            if grok_step is None and te_acc >= 0.99:
                grok_step = step
                if args.stop_after_grok >= 0: stop_at = step + args.stop_after_grok
            if stop_at is not None and step >= stop_at: break
            model.train()

        if step == args.steps: break
        loss = F.cross_entropy(model(xtr), ytr)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step(); sched.step()
        if args.fix_norm_at is not None and step + 1 >= args.fix_norm_at:
            with torch.no_grad():
                c = args.fix_norm_to / total_norm(model)
                for w in model.parameters(): w.mul_(c)

    log.update(memorize_step=mem_step, grok_step=grok_step, final=log["history"][-1],
               seconds=round(time.time() - t0, 1))
    with open(os.path.join(args.out, "log.json"), "w") as f:
        json.dump(log, f)
    torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
    h = log["history"][-1]
    print(f"{args.out}: memorized at {mem_step}, generalized at {grok_step}, final train {h['train_acc']:.3f} "
          f"test {h['test_acc']:.3f}, norm {h['norm']:.1f}, {log['seconds']}s")


if __name__ == "__main__":
    main()
