"""RT6 / V2: exact folding of the SeedVR2 decoder's Upsample3D (1x1 expansion -> pixel shuffle -> causal 3x3x3 conv) into
one convolution over the LOW-resolution input, one 2x2 window per output phase. Pure torch, any device/dtype (the proofs
run it on the CPU in float64). No ComfyUI import.

Upsample3D (vae.py:1023-1117, ref/vae_live.py), C channels, spatial ratio 2, temporal ratio tr (1 or 2):
  E[c', T=f*tr+t, 2i+p, 2j+q] = sum_c W1[k(p,q,t,c'), c] x[c, f, i, j] + b1[k],   k = ((p*2+q)*tr + t)*C + c'
  (tr = 2 and the video's first slice: hi-res frame 1, i.e. (f=0, t=1), is dropped - "drop_head")
  out[n, T, Y, X] = b3[n] + sum_{c', dt, dy, dx} W3[n, c', dt, dy, dx] * Ep[c', T-2+dt, Y-1+dy, X-1+dx]
  Ep: zero border of 1 pixel in H and W; in time the causal head = the call's first hi-res frame twice, or the conv's
  cache ring (the previous two hi-res frames).
No norm or activation sits between the two convs, so the composition is one affine map.

Spatial fold. Output pixel (Y, X) = (2i+a, 2j+b), phase (a, b). Tap dy reads hi-res row 2i + a - 1 + dy = 2(i+u) + p:
  a=0: dy 0 -> (u=-1, p=1), dy 1 -> (0, 0), dy 2 -> (0, 1);   a=1: dy 0 -> (0, 0), dy 1 -> (0, 1), dy 2 -> (1, 0).
So phase a only reads low-res rows i-1+a and i+a: in a low-res buffer with a zero border of 1, padded rows i+a+ty,
ty in {0, 1} (ty = u + 1 - a). Columns the same with b, dx, q. => per phase a 2x2 window, 4 taps instead of 9 (TAP below).
Hi-res row Y-1+dy is outside [0, 2H) exactly when low-res row i+u is outside [0, H): the low-res zero border reproduces
the hi-res zero border for the W1*x part. The b1 part does NOT vanish in the low-res border (the hi-res border is 0, not
b1), so the bias is position dependent: tap dy=0 of phase a=0 drops out on the first low-res row, tap dy=2 of phase a=1
on the last (EDGE below); same for columns. => per phase 4 bias vectors (interior / edge row / edge column / corner).

Temporal fold. Each hi-res frame the conv reads is E(x_g, t) for a low-res frame g and a temporal phase t. For one output
frame the three taps dt=0,1,2 read three such descriptors ("signature"); grouping the taps by low-res frame gives
  out = sum_g conv2x2_phase(x_g, Wc[g]) + Bc,  Wc[g] = sum_{dt in g} sum_{dy,dx} W3[., ., dt, dy, dx] W1[k(p,q,t_dt)]
  Bc = b3 + sum_{dt} sum_{dy,dx in range} W3[., ., dt, dy, dx] b1[k(p,q,t_dt)]
Steady state tr=1: three distinct frames (f-2, f-1, f), 3 x 4 taps = 12 C^2 MAC per output pixel instead of 27 C^2 + C^2.
Steady state tr=2: output (f, tau) reads (f-1, tau-2+dt...) -> two low-res frames f-1 and f, 2 x 4 taps = 8 C^2 MAC.
Head frames (first slice of a video) and the frames() path (one temporal phase per call) produce other signatures; the
streaming class below keeps a ring of low-res descriptors that evolves exactly like vae.py's hi-res ring, so every
signature that the real call sequence produces is folded from the same rule (no special-casing of the first frame).
"""
import torch
import torch.nn.functional as F

INIT, ACTIVE, DISABLED = "INITIALIZING", "ACTIVE", "DISABLED"


def _tap(a, d):
    s = a - 1 + d            # hi-res offset of tap d relative to 2*i for output phase a
    u, p = s // 2, s % 2     # low-res offset and expansion row phase (floor division)
    return u + 1 - a, p      # (tap index in the phase's 2x2 window over the padded low-res buffer, phase p)


TAP = [[_tap(a, d) for d in range(3)] for a in range(2)]   # TAP[a][d] = (ty, p)
EDGE = (0, 2)   # the conv tap that falls into the zero border on the phase's edge row: a=0 -> dy=0 (top), a=1 -> dy=2 (bottom)


def split_expansion(w1, b1, c, tr):
    """(4*tr*C, C[,1,1,1]) 1x1 weight and (4*tr*C,) bias -> W1r[p][q][t] (C', C) and b1r[p][q][t] (C')."""
    w = w1.reshape(2, 2, tr, c, c)
    b = b1.reshape(2, 2, tr, c)
    return w, b


def fold_weights(w1, b1, w3, b3, tr, sig, dtype=torch.float64):
    """Composite weights and border biases for one signature.
    sig: 3 tuples (g, t) for the conv taps dt = 0, 1, 2 (g = low-res frame slot, oldest first; t = temporal phase).
    Returns Wc (4, N, C, G, 2, 2) and Bc (4, 2, 2, N); phase index ph = a*2 + b; Bc[ph, rc, cc] for rc/cc = 0 interior,
    1 edge (row a=0: first row, a=1: last row; column likewise)."""
    n, c = w3.shape[0], w3.shape[1]
    w3 = w3.to(dtype)
    w1r, b1r = split_expansion(w1.to(dtype), b1.to(dtype), c, tr)
    g_n = max(g for g, _ in sig if g >= 0) + 1   # g < 0: a tap that reads nothing (negative control 'head_zero')
    wc = torch.zeros(4, n, c, g_n, 2, 2, dtype=dtype, device=w3.device)
    bc = torch.zeros(4, 2, 2, n, dtype=dtype, device=w3.device)
    for a in range(2):
        for b in range(2):
            ph = a * 2 + b
            for rc in range(2):
                for cc in range(2):
                    bc[ph, rc, cc] = b3.to(dtype)
            for dt, (g, t) in enumerate(sig):
                if g < 0:
                    continue
                for dy in range(3):
                    ty, p = TAP[a][dy]
                    for dx in range(3):
                        tx, q = TAP[b][dx]
                        w3s = w3[:, :, dt, dy, dx]
                        wc[ph, :, :, g, ty, tx] += w3s @ w1r[p, q, t]
                        bv = w3s @ b1r[p, q, t]
                        for rc in range(2):
                            if rc and dy == EDGE[a]:
                                continue
                            for cc in range(2):
                                if cc and dx == EDGE[b]:
                                    continue
                                bc[ph, rc, cc] += bv
    return wc, bc


def round_fp16(wc, mode="sum", max_flips=None):
    """Composite weights (4, N, C, G, 2, 2) -> fp16 values (returned in wc's dtype).
    'rn'  round to nearest per element.
    'sum' round to nearest, then per (phase, n, c) flip single elements to the other fp16 neighbour while that brings
          the SUM over the G*4 taps closer to the exact sum (greedy, each element at most once). On smooth activations
          the taps of one (phase, n, c) see nearly the same input, so their rounding errors add coherently and the
          per-phase sum error becomes a fixed 2x2 pattern; this keeps that sum within about the smallest ulp of the
          group instead of a random walk over 8-12 half-ulps. Cost: a few elements carry up to one ulp of error."""
    r16 = wc.to(torch.float16)
    if mode == "rn":
        return r16.to(wc.dtype)
    if mode != "sum":
        raise ValueError(mode)
    k = wc.shape[3] * 4
    flat = wc.reshape(-1, k)
    r = r16.reshape(-1, k).to(wc.dtype)
    up = torch.nextafter(r16, torch.full_like(r16, float("inf"))).reshape(-1, k).to(wc.dtype)
    dn = torch.nextafter(r16, torch.full_like(r16, -float("inf"))).reshape(-1, k).to(wc.dtype)
    alt = torch.where(r >= flat, dn, up)
    finite = torch.isfinite(alt)
    err = (r - flat).sum(dim=1)
    used = ~finite
    for _ in range(max_flips or k):
        cand = err[:, None] - r + alt
        gain = err.abs()[:, None] - cand.abs()
        gain = gain.masked_fill(used, -float("inf"))
        g, j = gain.max(dim=1)
        do = g > 0
        if not bool(do.any()):
            break
        rows = do.nonzero().squeeze(1)
        jj = j[rows]
        r[rows, jj] = alt[rows, jj]
        err[rows] = cand[rows, jj]
        used[rows, jj] = True
    return r.reshape(wc.shape)


def pad_frame(x):
    """(C, h, w) -> (C, h+2, w+2) with a zero border of 1."""
    return F.pad(x, (1, 1, 1, 1))


def fold_conv(frames, wc, bc, fault=None):
    """One output frame from G padded low-res frames (C, h+2, w+2) and a folded (Wc, Bc): (N, 2h, 2w).
    fault (negative controls only): 'swap_phase' (phases (0,1) and (1,0) exchanged), 'shift' (phase-0 rows read one
    low-res row too low), 'no_edge' (interior bias everywhere), 'drop_slice' (one composite tap zeroed)."""
    c, hp, wp = frames[0].shape
    h, w = hp - 2, wp - 2
    n = wc.shape[1]
    out = torch.empty(n, 2 * h, 2 * w, dtype=wc.dtype, device=wc.device)
    for a in range(2):
        for b in range(2):
            ph = a * 2 + b
            src = ph
            if fault == "swap_phase" and ph in (1, 2):
                src = 3 - ph
            wk = wc[src]
            if fault == "drop_slice" and ph == 0:
                wk = wk.clone()
                wk[:, :, 0, 0, 0] = 0
            acc = None
            for g, fr in enumerate(frames):
                ra = a + 1 if (fault == "shift" and ph == 0 and a == 0) else a
                win = fr[:, ra:ra + h + 1, b:b + w + 1]
                if win.shape[1] != h + 1:   # the shifted window runs off the buffer: pad it (control only)
                    win = F.pad(win, (0, 0, 0, h + 1 - win.shape[1]))
                y = F.conv2d(win[None].to(wk.dtype), wk[:, :, g])[0]
                acc = y if acc is None else acc + y
            b00 = bc[ph, 0, 0]
            acc = acc + b00[:, None, None]
            if fault != "no_edge":
                er, ec = (0 if a == 0 else h - 1), (0 if b == 0 else w - 1)
                acc[:, er, :] += (bc[ph, 1, 0] - b00)[:, None]
                acc[:, :, ec] += (bc[ph, 0, 1] - b00)[:, None]
                acc[:, er, ec] += bc[ph, 1, 1] - bc[ph, 1, 0] - bc[ph, 0, 1] + b00
            out[:, a::2, b::2] = acc
    return out


def ref_upsample(x, w1, b1, w3, b3, tr, drop_head=True):
    """The unfolded Upsample3D over a whole video (C, F, h, w) in one pass (MemoryState DISABLED/INITIALIZING semantics):
    expansion, shuffle (vae.py:1110-1116), drop_head, causal head (first hi-res frame twice), zero spatial border."""
    c = x.shape[0]
    e = F.conv3d(x[None], w1.reshape(w1.shape[0], c, 1, 1, 1), b1)
    _, _, f, h, w = e.shape
    e = e.view(1, 2, 2, tr, c, f, h, w).permute(0, 4, 5, 3, 6, 1, 7, 2).reshape(1, c, f * tr, 2 * h, 2 * w)
    if tr == 2 and drop_head:
        e = torch.cat((e[:, :, :1], e[:, :, 2:]), dim=2)
    ep = torch.cat((e[:, :, :1], e[:, :, :1], e), dim=2)
    return F.conv3d(ep, w3, b3, padding=(0, 1, 1))[0]


class FoldStream:
    """Folded Upsample3D with vae.py's call protocol. The conv's hi-res cache ring (two padded hi-res frames) is replaced
    by a ring of two descriptors (low-res frame, temporal phase); the low-res frames are kept padded.
      run(x, state)            Upsample3D.run: x (C, F, h, w); with tr = 2 and state != ACTIVE the first frame gives only
                               phase 0 (drop_head)
      frames(x1, state)        Upsample3D.frames: one input frame (C, 1, h, w), one call per temporal phase (phase 0
                               with ``state``, later phases ACTIVE); with tr = 2 and state != ACTIVE only phase 0
    Both return the list of output frames (N, 2h, 2w). The ring follows _ck_buffered / _ck_taps exactly: state != ACTIVE
    pops it; halo = the ring's two entries, or (no ring) the call's first hi-res frame twice; after the call the ring is
    the last two of halo + body when state is INITIALIZING/ACTIVE, else nothing is kept."""

    def __init__(self, w1, b1, w3, b3, tr, dtype=torch.float64, fault=None):
        self.w1, self.b1, self.w3, self.b3, self.tr = w1, b1, w3, b3, tr
        self.dtype, self.fault = dtype, fault
        self.ring = []          # [(frame id, t)], oldest first, at most 2
        self.lowres = {}        # frame id -> padded (C, h+2, w+2)
        self.comp = {}          # signature -> (Wc, Bc)
        self.next_id = 0
        self.sigs = []          # signatures used, in call order (reporting)

    def _composite(self, sig):
        hit = self.comp.get(sig)
        if hit is None:
            hit = fold_weights(self.w1, self.b1, self.w3, self.b3, self.tr, sig, self.dtype)
            self.comp[sig] = hit
        return hit

    def _one(self, desc):
        """Output for the three hi-res descriptors read by taps dt = 0, 1, 2 (frame id None: reads nothing)."""
        order, sig = [], []
        for fid, t in desc:
            if fid is None:
                sig.append((-1, t))
                continue
            if fid not in order:
                order.append(fid)
            sig.append((order.index(fid), t))
        sig = tuple(sig)
        self.sigs.append(sig)
        wc, bc = self._composite(sig)
        spatial_fault = self.fault if self.fault in ("swap_phase", "shift", "no_edge", "drop_slice") else None
        return fold_conv([self.lowres[fid] for fid in order], wc, bc, spatial_fault)

    def _call(self, body, state):
        if state != ACTIVE:
            self.ring = []
        has_memory = bool(self.ring)
        if has_memory:
            halo = list(self.ring)
        elif self.fault == "head_zero":     # control: zero causal padding instead of the replicated first frame
            halo = [(None, 0), (None, 0)]
        else:
            halo = [body[0], body[0]]
        seq = halo + body
        outs = [self._one(seq[k:k + 3]) for k in range(len(body))]
        self.ring = seq[-2:] if state in (INIT, ACTIVE) else []
        if self.fault == "ring_tag" and self.tr == 2:   # control: the ring forgets which temporal phase it holds
            self.ring = [(fid, 1 - t) if fid is not None else (fid, t) for fid, t in self.ring]
        live = {fid for fid, _ in self.ring}
        for fid in [f for f in self.lowres if f not in live]:
            del self.lowres[fid]
        return outs

    def _add(self, x1):
        fid = self.next_id
        self.next_id += 1
        self.lowres[fid] = pad_frame(x1.to(self.dtype))
        return fid

    def run(self, x, state):
        drop_head = self.tr == 2 and state != ACTIVE
        body = []
        for f in range(x.shape[1]):
            fid = self._add(x[:, f])
            for t in range(self.tr):
                if drop_head and f == 0 and t > 0:
                    continue
                body.append((fid, t))
        return self._call(body, state)

    def frames(self, x1, state):
        fid = self._add(x1[:, 0])
        phases = [0] if self.tr == 2 and state != ACTIVE else range(self.tr)
        outs = []
        for n, t in enumerate(phases):
            outs += self._call([(fid, t)], state if n == 0 else ACTIVE)
        return outs


# ---- FLOP bookkeeping ------------------------------------------------------------------------------------------------
def decoder_flops(h_lat, w_lat):
    """Decoder conv FLOP per OUTPUT frame (amortised over the temporal rate), unfolded vs folded upsamplers.
    Channels (128, 256, 512, 512), layers_per_block 2 (+1 in the decoder), temporal_up_num 2 (vae.py:1289-1311).
    Returns a list of (stage, flop_now, flop_folded)."""
    rows = []
    px0 = h_lat * w_lat

    def conv(cin, cout, k, px, rate):
        return 2.0 * cin * cout * k * px * rate

    r_lat, r1, r2 = 0.25, 0.5, 1.0   # temporal rate of latent-res stages, after up0, after up1
    rows.append(("conv_in 16->512 @lat", conv(16, 512, 27, px0, r_lat), None))
    rows.append(("mid 4x conv 512 @lat", 4 * conv(512, 512, 27, px0, r_lat), None))
    rows.append(("up0 resnets 6x conv 512 @lat", 6 * conv(512, 512, 27, px0, r_lat), None))
    px1 = 4 * px0
    up0_now = conv(512, 4096, 1, px0, r_lat) + conv(512, 512, 27, px1, r1)
    up0_fold = conv(512, 512, 8, px1, r1)            # 2 low-res frames x 4 taps per output pixel
    rows.append(("up0 upsampler 512 (t x2) -> 2x", up0_now, up0_fold))
    rows.append(("up1 resnets 6x conv 512 @2x", 6 * conv(512, 512, 27, px1, r1), None))
    px2 = 4 * px1
    up1_now = conv(512, 4096, 1, px1, r1) + conv(512, 512, 27, px2, r2)
    up1_fold = conv(512, 512, 8, px2, r2)
    rows.append(("up1 upsampler 512 (t x2) -> 4x", up1_now, up1_fold))
    rows.append(("up2 resnets conv 512->256 + 5x 256 + 1x1 512->256 @4x",
                 conv(512, 256, 27, px2, r2) + 5 * conv(256, 256, 27, px2, r2) + conv(512, 256, 1, px2, r2), None))
    px3 = 4 * px2
    up2_now = conv(256, 1024, 1, px2, r2) + conv(256, 256, 27, px3, r2)
    up2_fold = conv(256, 256, 12, px3, r2)           # 3 low-res frames x 4 taps
    rows.append(("up2 upsampler 256 (spatial) -> 8x", up2_now, up2_fold))
    rows.append(("up3 resnets conv 256->128 + 5x 128 + 1x1 256->128 @8x",
                 conv(256, 128, 27, px3, r2) + 5 * conv(128, 128, 27, px3, r2) + conv(256, 128, 1, px3, r2), None))
    rows.append(("conv_out 128->3 @8x", conv(128, 3, 27, px3, r2), None))
    return rows
