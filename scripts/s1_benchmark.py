"""S1 GPU benchmark on synthetic tensors. Usage: s1_benchmark.py {vit|unet|unet_sample} RES [BS]"""
import sys, time, json, torch, torch.nn as nn

assert torch.cuda.is_available(), "No CPU fallback"
kind, res = sys.argv[1], int(sys.argv[2]); bs = int(sys.argv[3]) if len(sys.argv) > 3 else 32
dev = "cuda"; torch.manual_seed(0)
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
torch.cuda.reset_peak_memory_stats()
amp = torch.bfloat16

if kind == "vit":
    from torchvision.models import VisionTransformer
    m = VisionTransformer(image_size=res, patch_size=16, num_layers=12, num_heads=12, hidden_dim=768, mlp_dim=3072, num_classes=9).to(dev)  # random init
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=0.05)
    x = torch.randn(bs, 3, res, res, device=dev); y = torch.randint(0, 9, (bs,), device=dev)
    def step():
        with torch.autocast("cuda", dtype=amp):
            loss = nn.functional.cross_entropy(m(x), y)
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
elif kind.startswith("unet"):
    from diffusers import UNet2DModel
    chans = (64, 128, 128, 256, 256) if res >= 224 else (64, 128, 256, 256)  # lighter UNet; attention only at lowest levels
    nb = len(chans)
    down = tuple("AttnDownBlock2D" if i == nb - 1 else "DownBlock2D" for i in range(nb))
    up = tuple("AttnUpBlock2D" if i == 0 else "UpBlock2D" for i in range(nb))
    m = UNet2DModel(sample_size=res, in_channels=3, out_channels=3, layers_per_block=2, block_out_channels=chans,
                    down_block_types=down, up_block_types=up, num_class_embeds=9).to(dev)
    nparam = sum(p.numel() for p in m.parameters())
    x = torch.randn(bs, 3, res, res, device=dev); y = torch.randint(0, 9, (bs,), device=dev)
    t = torch.randint(0, 1000, (bs,), device=dev)
    if kind == "unet":
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
        def step():
            with torch.autocast("cuda", dtype=amp):
                loss = nn.functional.mse_loss(m(x, t, class_labels=y).sample.float(), x)
            loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    else:  # sampling: one denoising forward (no grad); samples/s for S steps = img_per_s / S
        m.eval()
        def step():
            with torch.no_grad(), torch.autocast("cuda", dtype=amp):
                m(x, t, class_labels=y)

try:
    for _ in range(3): step()
    torch.cuda.synchronize(); t0 = time.time(); n = 0
    while time.time() - t0 < 25:  # ~25 s sustained
        step(); n += 1
    torch.cuda.synchronize(); dt = time.time() - t0
    r = dict(kind=kind, res=res, bs=bs, img_per_s=round(n * bs / dt, 1), peak_vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2), iters=n)
    if kind.startswith("unet"): r["params_M"] = round(nparam / 1e6, 1)
except torch.cuda.OutOfMemoryError:
    r = dict(kind=kind, res=res, bs=bs, error="OOM")
print(json.dumps(r))
