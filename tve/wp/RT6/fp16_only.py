import sys, os
sys.path.insert(0, r"G:/PearlCoin/cmp50-studio/tve/rt6")
sys.argv = ["fold_test.py", r"G:/PearlCoin/cmp50-studio/tve/wp/RT6/data/up_weights.safetensors"]
import torch, fold_test as T
gen = torch.Generator().manual_seed(7)
rw = T.real_weights(sys.argv[1])
for blk in (0, 1, 2):
    w = rw[blk]; c = w[0].shape[1]; f = 3 if w[4] == 2 else 4
    for s in (1.0,):
        x16 = (torch.randn(c, f, 12, 16, generator=gen, dtype=T.D) * s).to(torch.float16)
        T.fp16_analysis("REAL up_blocks.%d x~N(0,%g)" % (blk, s), w, x16)
    T.fp16_analysis("REAL up_blocks.%d ramp" % blk, w, T.ramp(c, f, 12, 16, gen, 1.0))
