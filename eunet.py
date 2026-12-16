# -*- coding: utf-8 -*-
"""
eU-Net: skin detection with an in-network illumination filter (MLALF) and learned hybrid pooling (AHP-Fusion).
Code of: H. A. H. Al Naffakh, R. Ghazali, "A Unified U-Net Framework for Robust Skin Detection under
Illumination Variations and Complex Backgrounds" (PyTorch).

One pipeline writes per-image result files; every result table and figure of the paper is generated from them.
  * lightweight networks trained from scratch: unet, mlalf, ahp, mlalf_ahp (+ APP on/off -> models M1..M8; M7 = eU-Net)
  * comparison networks trained with the SAME loop: deeplabv3plus, unetpp, segformer_b2 (segmentation_models_pytorch)
  * eU-Net-PT (HybridEUNet): MLALF + ImageNet-pretrained MiT-B2 encoder + full-resolution detail path
  * N_SPLITS random 70/15/15 splits (split seed = training seed), mean +- SD over splits
  * test-set probability maps are saved, so "with/without APP" is measured, not derived
Rules built into the code:
  - checkpoint selection and the LR schedule use the validation subset; APP uses fixed parameters,
    and its sensitivity grid is computed on validation only.

Usage:   import eunet as E ; E.check_data() ; E.main() ; E.main2() ; E.main3() ; E.main4()
"""
import hashlib, os, re, json, time, math, random, itertools
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F

# ================================ CONFIG ====================================
DRIVE = os.environ.get('EUNET_DRIVE', '/content/drive/MyDrive')
DATASETS = {                       # dataset root on Drive (searched recursively)
    'Pratheepan': f'{DRIVE}/datasets',
    'HGR':        f'{DRIVE}/hand',
    'TDSD':       f'{DRIVE}/datasetibtd',
    'FSD':        f'{DRIVE}/FSD_extracted/Dataset7_FSD',
}
OUT = os.environ.get('EUNET_OUT', f'{DRIVE}/eunet_revision')
IMG = 256; BATCH = 8; EPOCHS = 150; LR = 1e-4; PATIENCE = 20
N_SPLITS = 3     # three random 70/15/15 splits
AUGMENT = True                     # data augmentation on; the final runs use the 'strong' set (paper Table 3), identical for every model
BASE_CFG = {'deeplabv3plus': ('resnet50', 'imagenet'), 'unetpp': ('vgg16', None),      # paper Sec. 4.5
            'segformer_b2': ('mit_b2', 'imagenet'),
            'unet_mitb2': ('mit_b2', 'imagenet'),
            'unetpp_imagenet': ('vgg16', 'imagenet')}       # UNet++ with an ImageNet-pretrained encoder; unet_mitb2: U-Net decoder on the MiT-B2 encoder of SegFormer-B2
T_D, T_B, G_D, G_B = 0.40, 0.70, 1.5, 0.7      # MLALF thresholds and gains (paper Sec. 3.2)
NETS = ['unet', 'mlalf', 'ahp', 'mlalf_ahp']
NETS2 = ['ahp2', 'mlalf_ahp2']           # M3' and M7': eU-Net with the spatial-channel AHP-Fusion gate of eU-Net-PT (paper Eqs. 8-9)
EXTRA_BASE = ['unetpp_imagenet']         # UNet++ with ImageNet-pretrained VGG-16
BASELINES = ['deeplabv3plus', 'unetpp', 'segformer_b2']
# our modules plugged into pretrained comparison models (AHP-Fusion needs a stem max pooling: ResNet encoders only)
PLUGINS = ['segformer_b2__mlalf', 'deeplabv3plus__mlalf', 'deeplabv3plus__ahp', 'deeplabv3plus__mlalf_ahp']
MODELS = {'M1': ('unet', 0), 'M2': ('mlalf', 0), 'M3': ('ahp', 0), 'M4': ('unet', 1),
          'M5': ('mlalf', 1), 'M6': ('ahp', 1), 'M7': ('mlalf_ahp', 0), 'M8': ('mlalf_ahp', 1),
          'M3v2': ('ahp2', 0), 'M6v2': ('ahp2', 1), 'M7v2': ('mlalf_ahp2', 0), 'M8v2': ('mlalf_ahp2', 1)}
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'

# ================================= DATA =====================================
# TDSD ground truth is a colour image: skin pixels keep their colour, non-skin is painted white.
# HGR ground truth is inverted: skin is black (0) on a white background.
MASK_RULE = {'TDSD': 'nonwhite', 'HGR': 'invert'}
VER = {'TDSD': '_v2', 'HGR': '_v2'}            # bump when a dataset's loading rule changes (new cache + new run folders)
IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
MASK_HINTS = ('mask', 'gt', 'ground', 'truth', 'label', 'annotation')

def _stem(p):
    s = os.path.splitext(os.path.basename(p))[0].lower()
    m = re.match(r'^(.+?)_skin_\1$', s)          # FSD: 3899_skin_3899.png -> 3899
    if m: return m.group(1)
    for t in ('_mask', '-mask', '_gt', '-gt', '_skin', '_ground', '_truth', '_label'):
        if s.endswith(t): s = s[:-len(t)]
    return s

def list_pairs(root):
    files = sorted(os.path.join(dp, f) for dp, _, fs in os.walk(root) for f in fs
                   if f.lower().endswith(IMG_EXT))
    is_mask = lambda p: any(h in os.path.relpath(os.path.dirname(p), root).lower() for h in MASK_HINTS)
    masks = {}
    for p in files:
        if is_mask(p): masks.setdefault(_stem(p), p)
    pairs = [(p, masks[_stem(p)]) for p in files if not is_mask(p) and _stem(p) in masks]
    n_img = sum(1 for p in files if not is_mask(p))
    return pairs, n_img, len(masks)

def load_dataset(name):
    """uint8 arrays (N,IMG,IMG,3), (N,IMG,IMG) + file names; cached on Drive."""
    cache = f'{OUT}/cache/{name}{VER.get(name, "")}_{IMG}.npz'
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True); return z['X'], z['Y'], list(z['names'])
    pairs, n_img, n_msk = list_pairs(DATASETS[name])
    X, Y, names = [], [], []
    for ip, mp in pairs:
        im = cv2.imread(ip); nonwhite = MASK_RULE.get(name) == 'nonwhite'
        mk = cv2.imread(mp, cv2.IMREAD_COLOR if nonwhite else cv2.IMREAD_GRAYSCALE)
        if im is None or mk is None: continue
        if nonwhite: mk = np.where(mk.min(axis=2) < 240, 255, 0).astype(np.uint8)
        if MASK_RULE.get(name) == 'invert': mk = 255 - mk
        X.append(cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (IMG, IMG), interpolation=cv2.INTER_LINEAR))
        Y.append((cv2.resize(mk, (IMG, IMG), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8))
        names.append(os.path.relpath(ip, DATASETS[name]))
    if not X: raise RuntimeError(f'{name}: 0 pairs in {DATASETS[name]} ({n_img} images, {n_msk} masks)')
    X, Y = np.stack(X), np.stack(Y)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez_compressed(cache, X=X, Y=Y, names=np.array(names, dtype=object))
    print(f'{name}: {len(X)} pairs loaded ({n_img} images / {n_msk} masks found)')
    return X, Y, names

def check_data():
    """Run first: counts, skin fraction, exact-duplicate images inside each dataset."""
    for name in DATASETS:
        try:
            X, Y, names = load_dataset(name)
            h = [hash(x.tobytes()) for x in X]
            print(f'{name:11s} n={len(X):5d}  skin={Y.mean():.3f}  exact duplicates={len(h) - len(set(h))}')
        except Exception as e:
            print(f'{name:11s} PROBLEM: {e}')

def leak_check(name):
    """Looks for ground truth drawn into the input images: share of mask-boundary pixels that are
    strongly green (G - max(R,B) > 25), per image. A clean dataset gives values near 0."""
    X, Y, names = load_dataset(name); fr = []
    for x, y in zip(X, Y):
        g = (x[..., 1].astype(int) - np.maximum(x[..., 0], x[..., 2]).astype(int)) > 25
        e = cv2.morphologyEx(y, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        fr.append(g[e].mean() if e.any() else 0.)
    fr = np.array(fr)
    print(f'{name}: boundary pixels that are green: mean {fr.mean():.3f}; images with > 20% green boundary: {(fr > .2).sum()} of {len(fr)}; skin fraction {Y.mean():.3f}')
    return fr

def split_idx(n, s):
    idx = np.arange(n); np.random.RandomState(1000 + s).shuffle(idx)
    a, b = int(round(.70 * n)), int(round(.85 * n))
    return idx[:a], idx[a:b], idx[b:]

class DS(torch.utils.data.Dataset):
    def __init__(s, X, Y, aug): s.X, s.Y, s.aug = X, Y, ('base' if aug is True else aug)
    def __len__(s): return len(s.X)
    def __getitem__(s, i):
        x = torch.from_numpy(s.X[i]).permute(2, 0, 1).float() / 255.
        y = torch.from_numpy(s.Y[i])[None].float()
        if s.aug:
            if random.random() < .5: x, y = x.flip(-1), y.flip(-1)
            strong = s.aug == 'strong'
            a = math.radians(random.uniform(-15, 15)); co, si = math.cos(a), math.sin(a)
            z = random.uniform(0.75, 1.25) if strong else 1.            # zoom
            tx, ty = (random.uniform(-.15, .15), random.uniform(-.15, .15)) if strong else (0., 0.)
            g = F.affine_grid(torch.tensor([[[co * z, -si * z, tx], [si * z, co * z, ty]]]), (1, 1, IMG, IMG), align_corners=False)
            x = F.grid_sample(x[None], g, mode='bilinear', padding_mode='zeros', align_corners=False)[0]
            y = F.grid_sample(y[None], g, mode='nearest', padding_mode='zeros', align_corners=False)[0]
            if strong:                                                   # photometric: exposure, contrast, colour cast
                x = x.clamp(1e-4, 1) ** math.exp(random.uniform(-0.7, 0.7))          # gamma 0.5 .. 2.0
                x = x * random.uniform(0.8, 1.2) * torch.tensor([random.uniform(.9, 1.1) for _ in range(3)])[:, None, None]
                m = x.mean(); x = ((x - m) * random.uniform(0.8, 1.2) + m).clamp(0, 1)
        return x, y

# ================================ MODELS ====================================
class MLALF(nn.Module):
    """Stages 1-2: brightness class + fixed gain. Stage 3: 3-branch attention fusion on the input."""
    def __init__(s, cf=16, t_d=T_D, t_b=T_B, g_d=G_D, g_b=G_B, branches=('gen', 'loc', 'det'), learn=False):
        super().__init__()
        s.t_d, s.t_b, s.g_d, s.g_b, s.br, s.learn = t_d, t_b, g_d, g_b, branches, learn
        if learn:   # MLALF-L: thresholds and gains are trained with the network (initialised at the fixed values),
                    # the gain acts on the image itself and each branch can brighten or darken (factor 0.5 .. 1.5)
            s.p = nn.Parameter(torch.tensor([t_d, t_b, g_d, g_b], dtype=torch.float32))
        s.feat = nn.Sequential(nn.Conv2d(3, cf, 3, padding=1), nn.ReLU(True), nn.Conv2d(cf, cf, 3, padding=1), nn.ReLU(True))
        s.gen = nn.Sequential(nn.Linear(cf, max(cf // 2, 4)), nn.ReLU(True), nn.Linear(max(cf // 2, 4), 1), nn.Sigmoid())
        s.loc = nn.Sequential(nn.Conv2d(cf, cf, 3, padding=1), nn.ReLU(True), nn.Conv2d(cf, 1, 1), nn.Sigmoid())
        s.det = nn.Sequential(nn.Conv2d(cf, cf, 3, padding=2, dilation=2), nn.ReLU(True), nn.Conv2d(cf, 1, 1), nn.Sigmoid())
    def forward(s, I):
        if s.learn:
            B = I.mean(dim=(1, 2, 3), keepdim=True); t_d, t_b, g_d, g_b = s.p
            G = 1 + (g_d - 1) * torch.sigmoid(20 * (t_d - B)) + (g_b - 1) * torch.sigmoid(20 * (B - t_b))
            J = I * G; f = s.feat(J.clamp(0, 1)); w = []
            if 'gen' in s.br: w.append(s.gen(f.mean(dim=(2, 3)))[:, :, None, None].expand(-1, -1, *I.shape[2:]))
            if 'loc' in s.br: w.append(s.loc(f))
            if 'det' in s.br: w.append(s.det(f))
            return (J * (0.5 + sum(w) / len(w))).clamp(0, 1)
        B = I.mean(dim=(1, 2, 3), keepdim=True)
        G = torch.where(B < s.t_d, torch.full_like(B, s.g_d), torch.where(B > s.t_b, torch.full_like(B, s.g_b), torch.ones_like(B)))
        f = s.feat((I * G).clamp(0, 1)); outs = []
        if 'gen' in s.br: outs.append(I * s.gen(f.mean(dim=(2, 3)))[:, :, None, None] + I)
        if 'loc' in s.br: outs.append(I * s.loc(f) + I)
        if 'det' in s.br: outs.append(I * s.det(f) + I)
        return (sum(outs) / len(outs)).clamp(0, 1)

class AHPFusion(nn.Module):
    """Paper Sec. 3.3, Eqs. 4-7: P_max, P_avg (2x2) -> [alpha, beta] = Sigmoid(FC(ReLU(FC(GAP(concat))))),
    per channel, 0.5 at initialisation -> alpha*P_max + beta*P_avg -> 1x1 conv -> 3x3 conv -> BN -> ReLU.
    mode: 'free' (no constraint, as in the paper) | 'sum1' (alpha+beta=1) | 'fixed' (0.5/0.5).
    residual=True (plug-in use inside a pretrained encoder): out = fused + ref(fused), with the BN scale of ref
    initialised at 0, so the module starts as 0.5*max + 0.5*avg pooling and does not disturb the pretrained
    features at the start of fine-tuning."""
    def __init__(s, ch, mode='free', r=4, residual=False):
        super().__init__(); s.mode, s.ch, s.res = mode, ch, residual; h = max(ch // r, 4)
        s.fc = nn.Sequential(nn.Linear(2 * ch, h), nn.ReLU(True), nn.Linear(h, 2 * ch))
        nn.init.zeros_(s.fc[2].weight); nn.init.zeros_(s.fc[2].bias)
        s.ref = nn.Sequential(nn.Conv2d(ch, h, 1), nn.Conv2d(h, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.ReLU(True))
        if residual: nn.init.zeros_(s.ref[2].weight)
    def weights(s, pm, pa):
        if s.mode == 'fixed':
            w = pm.new_full((pm.shape[0], s.ch), 0.5); return w, w
        z = s.fc(torch.cat([pm.mean(dim=(2, 3)), pa.mean(dim=(2, 3))], 1)).view(-1, 2, s.ch)
        w = torch.softmax(z, 1) if s.mode == 'sum1' else torch.sigmoid(z)
        return w[:, 0], w[:, 1]
    def forward(s, x):
        pm, pa = F.max_pool2d(x, 2), F.avg_pool2d(x, 2); a, b = s.weights(pm, pa)
        f = a[:, :, None, None] * pm + b[:, :, None, None] * pa
        return f + s.ref(f) if s.res else s.ref(f)

class AHPFusion2(nn.Module):
    """AHP-Fusion v2 (spatial-channel attention hybrid pooling).
    v1 mixes max and average pooling with one global weight per channel and then squeezes the result through a
    ch/4 bottleneck. v2 (i) adds a spatial attention map, so the mix can differ between boundary pixels (max keeps
    thin structures) and smooth regions (average suppresses noise); (ii) constrains the two weights to sum to one:
        s = sigmoid(z_c + m(x, y)),   F = s * P_max + (1 - s) * P_avg
    with z_c the channel logit (global descriptor, as in v1) and m the spatial logit; (iii) refines F in residual
    form, F + R(F), without the channel bottleneck, R initialised at zero. At initialisation s = sigmoid(2) ~ 0.88,
    i.e. the module starts close to max pooling and learns where to depart from it."""
    def __init__(s, ch, r=4):
        super().__init__(); h = max(ch // r, 4); s.ch = ch
        s.fc = nn.Sequential(nn.Linear(2 * ch, h), nn.ReLU(True), nn.Linear(h, ch))
        nn.init.zeros_(s.fc[2].weight); nn.init.constant_(s.fc[2].bias, 2.0)
        s.sp = nn.Sequential(nn.Conv2d(2 * ch, h, 1), nn.ReLU(True), nn.Conv2d(h, 1, 3, padding=1))
        nn.init.zeros_(s.sp[2].weight); nn.init.zeros_(s.sp[2].bias)
        s.ref = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(True),
                              nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch))
        nn.init.zeros_(s.ref[4].weight)
    def gate(s, pm, pa):
        z = s.fc(torch.cat([pm.mean(dim=(2, 3)), pa.mean(dim=(2, 3))], 1))[:, :, None, None]
        return torch.sigmoid(z + s.sp(torch.cat([pm, pa], 1)))
    def forward(s, x):
        pm, pa = F.max_pool2d(x, 2), F.avg_pool2d(x, 2); g = s.gate(pm, pa)
        f = g * pm + (1 - g) * pa
        return F.relu(f + s.ref(f))

def _cb(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.ReLU(True), nn.Conv2d(o, o, 3, padding=1), nn.ReLU(True))

class UNet(nn.Module):
    """U-Net with `depth` encoder stages (final runs: depth=4, 32-64-128-256 + 512 bottleneck; FINAL_KW) (paper Sec. 3.1).
    Optional MLALF at the input and AHP-Fusion instead of max pooling at E1-E3."""
    def __init__(s, mlalf=False, ahp=False, base=32, depth=3, ahp_mode='free', mlalf_kw=None, ahp_v=1):
        super().__init__(); s.depth = depth
        c = [base * 2 ** i for i in range(depth + 1)]
        s.pre = MLALF(**(mlalf_kw or {})) if mlalf else nn.Identity()
        s.enc = nn.ModuleList([_cb(3, c[0])] + [_cb(c[i], c[i + 1]) for i in range(depth)])
        s.pool = nn.ModuleList([(AHPFusion2(c[i]) if ahp_v == 2 else AHPFusion(c[i], ahp_mode)) if ahp else nn.MaxPool2d(2) for i in range(depth)])
        s.dec = nn.ModuleList([_cb(c[i + 1] + c[i], c[i]) for i in range(depth)])
        s.out = nn.Conv2d(c[0], 1, 1)
    def forward(s, x):
        x = s.pre(x); sk = []
        for i in range(s.depth):
            x = s.enc[i](x); sk.append(x); x = s.pool[i](x)
        x = s.enc[s.depth](x)
        for i in reversed(range(s.depth)):
            x = s.dec[i](torch.cat([F.interpolate(x, scale_factor=2, mode='nearest'), sk[i]], 1))
        return s.out(x)                                   # logits

class _Normed(nn.Module):
    """Comparison models receive the same [0,1] RGB input as ours; ImageNet-pretrained encoders get the
    ImageNet mean/std normalisation they were trained with."""
    def __init__(s, m, imagenet):
        super().__init__(); s.m, s.im = m, imagenet
        s.register_buffer('mu', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        s.register_buffer('sd', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    def forward(s, x): return s.m((x - s.mu) / s.sd if s.im else x)

class _Plug(nn.Module):
    """Plug-in use of our modules in a comparison model: MLALF acts on the [0,1] RGB input, before the
    ImageNet normalisation; AHP-Fusion (if requested) already replaces the encoder's stem max pooling."""
    def __init__(s, m, imagenet, mlalf):
        super().__init__(); s.pre = MLALF() if mlalf else nn.Identity(); s.net = _Normed(m, imagenet)
    def forward(s, x): return s.net(s.pre(x))

def _cbn(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))

HYB_WEIGHTS = 'imagenet'
class HybridEUNet(nn.Module):
    """eU-Net-PT (paper Sec. 3.5): dual-path encoder + U-Net decoder.
    Semantic path: ImageNet-pretrained MiT-B2 (features at 1/4 .. 1/32 of the input, as in SegFormer-B2).
    Detail path (hr): the first two eU-Net encoder stages at full and half resolution, down-sampled by AHP-Fusion
    ('ahp') or by max pooling ('max'); hr=None removes the path (plain U-Net decoder on MiT-B2).
    MiT has no features above 1/4 resolution, so the detail path supplies the two high-resolution skip connections."""
    def __init__(s, hr='ahp', mlalf=False):
        super().__init__()
        import segmentation_models_pytorch as smp
        s.pre = MLALF() if mlalf else nn.Identity(); s.hr = hr
        s.enc = smp.encoders.get_encoder('mit_b2', in_channels=3, depth=5, weights=HYB_WEIGHTS)
        c = list(s.enc.out_channels)[2:]                                    # 64, 128, 320, 512
        s.register_buffer('mu', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        s.register_buffer('sd', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        h = 0
        if hr:
            mk = {'ahp': lambda ch: AHPFusion(ch), 'ahp2': lambda ch: AHPFusion2(ch), 'max': lambda ch: nn.MaxPool2d(2)}[hr]
            s.e1, s.p1, s.e2, s.p2 = _cbn(3, 32), mk(32), _cbn(32, 64), mk(64); h = 64
        s.d3, s.d2, s.d1 = _cbn(c[3] + c[2], 256), _cbn(256 + c[1], 128), _cbn(128 + c[0] + h, 64)
        s.u2, s.u1 = _cbn(64 + h, 48), _cbn(48 + (32 if hr else 0), 32)
        s.out = nn.Conv2d(32, 1, 1)
    def forward(s, x):
        x = s.pre(x); f = s.enc((x - s.mu) / s.sd)[2:]
        up = lambda t: F.interpolate(t, scale_factor=2, mode='bilinear', align_corners=False)
        d = s.d3(torch.cat([up(f[3]), f[2]], 1)); d = s.d2(torch.cat([up(d), f[1]], 1))
        if s.hr:
            h1 = s.e1(x); h2 = s.e2(s.p1(h1)); h3 = s.p2(h2)
            d = s.d1(torch.cat([up(d), f[0], h3], 1)); d = s.u2(torch.cat([up(d), h2], 1)); d = s.u1(torch.cat([up(d), h1], 1))
        else:
            d = s.d1(torch.cat([up(d), f[0]], 1)); d = s.u2(up(d)); d = s.u1(up(d))
        return s.out(d)

HYB = {'hyb_none': dict(hr=None), 'hyb_max': dict(hr='max'), 'hyb_ahp': dict(hr='ahp'), 'hyb_mlalf_ahp': dict(hr='ahp', mlalf=True),
       'hyb_ahp2': dict(hr='ahp2'), 'hyb_mlalf_ahp2': dict(hr='ahp2', mlalf=True)}

def build(net, **kw):
    if net in HYB:         return HybridEUNet(**HYB[net])
    if net == 'unet':      return UNet(**kw)
    if net == 'mlalf':     return UNet(mlalf=True, **kw)
    if net == 'ahp':       return UNet(ahp=True, **kw)
    if net == 'mlalf_ahp': return UNet(mlalf=True, ahp=True, **kw)
    if net == 'ahp2':      return UNet(ahp=True, ahp_v=2, **kw)                 # M3': eU-Net without MLALF, with the spatial-channel gate of eU-Net-PT
    if net == 'mlalf_ahp2': return UNet(mlalf=True, ahp=True, ahp_v=2, **kw)
    import segmentation_models_pytorch as smp
    base, _, mods = net.partition('__'); mods = mods.split('_') if mods else []   # e.g. 'deeplabv3plus__mlalf_ahp'
    enc, w = BASE_CFG[base]
    cls = {'deeplabv3plus': smp.DeepLabV3Plus, 'unetpp': smp.UnetPlusPlus, 'unetpp_imagenet': smp.UnetPlusPlus, 'segformer_b2': smp.Segformer, 'unet_mitb2': smp.Unet}[base]
    m = cls(enc, encoder_weights=w, classes=1)
    if not mods: return _Normed(m, imagenet=w == 'imagenet')
    if 'ahp' in mods:
        if not isinstance(getattr(m.encoder, 'maxpool', None), nn.MaxPool2d): raise ValueError(f'{base}: no stem pooling to replace')
        m.encoder.maxpool = AHPFusion(m.encoder.conv1.out_channels, residual=True)
    return _Plug(m, imagenet=w == 'imagenet', mlalf='mlalf' in mods)

# ============================== TRAIN / PREDICT ==============================
def loss_fn(lg, y, eps=1e-6):
    p = torch.sigmoid(lg); inter = (p * y).sum()
    return 0.5 * F.binary_cross_entropy_with_logits(lg, y) + 0.5 * (1 - (2 * inter + eps) / (p.sum() + y.sum() + eps))

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

@torch.no_grad()
def predict(model, X, tta=False):
    """Skin probability (uint8). tta: mean of the prediction and the prediction of the mirrored image."""
    model.eval(); out = []
    for i in range(0, len(X), 16):
        x = torch.from_numpy(X[i:i + 16]).permute(0, 3, 1, 2).float().div(255.).to(DEV)
        p = torch.sigmoid(model(x))
        if tta: p = (p + torch.sigmoid(model(x.flip(-1))).flip(-1)) / 2
        out.append((p[:, 0] * 255).round().byte().cpu().numpy())
    return np.concatenate(out)

def run_dir(ds, net, s, tag=''):
    return f'{OUT}/runs/{ds}{VER.get(ds, "")}/{net}{tag}/split{s}'

def train_one(ds, net, s, tag='', build_kw=None, epochs=None, verbose=True):
    """Trains one network on one split. Resumable: finished runs are skipped,
    an interrupted run continues from its last checkpoint on Drive."""
    d = run_dir(ds, net, s, tag); os.makedirs(d, exist_ok=True)
    if os.path.exists(f'{d}/done.json'):
        return json.load(open(f'{d}/done.json'))
    X, Y, names = load_dataset(ds); tr, va, te = split_idx(len(X), s)
    json.dump({k: [names[i] for i in v] for k, v in zip(('train', 'val', 'test'), (tr, va, te))}, open(f'{d}/split.json', 'w'))
    set_seed(s); model = build(net, **(build_kw or {})).to(DEV)
    opt = torch.optim.Adam(model.parameters(), LR)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5, min_lr=1e-6)
    dl = torch.utils.data.DataLoader(DS(X[tr], Y[tr], AUGMENT), BATCH, shuffle=True, drop_last=len(tr) > BATCH, num_workers=2)
    Xva = torch.from_numpy(X[va]).permute(0, 3, 1, 2).float().div(255.); Yva = torch.from_numpy(Y[va])[:, None].float()
    scaler = torch.amp.GradScaler(enabled=DEV == 'cuda'); st = dict(ep=0, best=1e9, bad=0, log=[], secs=0.)
    if os.path.exists(f'{d}/last.pt'):
        ck = torch.load(f'{d}/last.pt', map_location=DEV)
        model.load_state_dict(ck['m']); opt.load_state_dict(ck['o']); sch.load_state_dict(ck['s']); st = ck['st']
    t0 = time.time()
    for ep in range(st['ep'], epochs or EPOCHS):
        if st['bad'] >= PATIENCE: break
        model.train(); tl = 0.
        for x, y in dl:
            x, y = x.to(DEV), y.to(DEV); opt.zero_grad(set_to_none=True)
            with torch.autocast(DEV, enabled=DEV == 'cuda'):
                lg = model(x)
            l = loss_fn(lg.float(), y); scaler.scale(l).backward(); scaler.step(opt); scaler.update(); tl += l.item()
        model.eval(); vl = 0.
        with torch.no_grad():
            for i in range(0, len(Xva), 16):
                vl += loss_fn(model(Xva[i:i + 16].to(DEV)).float(), Yva[i:i + 16].to(DEV)).item() * len(Xva[i:i + 16])
        vl /= len(Xva); sch.step(vl); st['log'].append((ep + 1, tl / len(dl), vl)); st['ep'] = ep + 1
        if vl < st['best'] - 1e-5:
            st['best'], st['bad'] = vl, 0; torch.save(model.state_dict(), f'{d}/best.pt')
        else: st['bad'] += 1
        if (ep + 1) % 5 == 0 or st['bad'] >= PATIENCE:
            st['secs'] += time.time() - t0; t0 = time.time()
            torch.save(dict(m=model.state_dict(), o=opt.state_dict(), s=sch.state_dict(), st=st), f'{d}/last.pt')
            if verbose: print(f'  {ds}/{net}{tag}/s{s} ep{ep + 1:3d} train {tl / len(dl):.4f} val {vl:.4f} best {st["best"]:.4f}')
    model.load_state_dict(torch.load(f'{d}/best.pt', map_location=DEV))
    np.savez_compressed(f'{d}/pred.npz', val=predict(model, X[va]), test=predict(model, X[te]), val_idx=va, test_idx=te)
    info = dict(ds=ds, net=net, split=s, tag=tag, epochs=st['ep'], best_val_loss=st['best'],
                params=sum(p.numel() for p in model.parameters()), train_secs=st['secs'] + time.time() - t0,
                log=st['log'], cfg=dict(IMG=IMG, BATCH=BATCH, LR=LR, AUGMENT=AUGMENT, BASE_CFG=BASE_CFG, T=(T_D, T_B, G_D, G_B), build_kw=build_kw))
    json.dump(info, open(f'{d}/done.json', 'w'))
    for f in ('last.pt',):
        if os.path.exists(f'{d}/{f}'): os.remove(f'{d}/{f}')
    return info

POOL = ['Pratheepan', 'TDSD', 'FSD']      # HGR stays out until clean input images are confirmed

def train_pooled(net, s, datasets=None, tag='_pooled', build_kw=None, epochs=None, verbose=True, aug=None):
    """One network trained on the union of the training subsets of all datasets (same per-dataset
    70/15/15 splits as the per-dataset protocol) and tested on each dataset's own test subset."""
    datasets = list(datasets or POOL); dd = [run_dir(ds, net, s, tag) for ds in datasets]
    if all(os.path.exists(f'{d}/done.json') for d in dd): return json.load(open(f'{dd[0]}/done.json'))
    D = {ds: load_dataset(ds) for ds in datasets}; S = {ds: split_idx(len(D[ds][0]), s) for ds in datasets}
    Xtr = np.concatenate([D[ds][0][S[ds][0]] for ds in datasets]); Ytr = np.concatenate([D[ds][1][S[ds][0]] for ds in datasets])
    Xv = np.concatenate([D[ds][0][S[ds][1]] for ds in datasets]); Yv = np.concatenate([D[ds][1][S[ds][1]] for ds in datasets])
    d0 = f'{OUT}/runs/POOLED/{net}{tag}/split{s}'; os.makedirs(d0, exist_ok=True)
    set_seed(s); model = build(net, **(build_kw or {})).to(DEV)
    opt = torch.optim.Adam(model.parameters(), LR)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5, min_lr=1e-6)
    dl = torch.utils.data.DataLoader(DS(Xtr, Ytr, aug or AUGMENT), BATCH, shuffle=True, drop_last=True, num_workers=2)
    scaler = torch.amp.GradScaler(enabled=DEV == 'cuda'); st = dict(ep=0, best=1e9, bad=0, log=[], secs=0.)
    if os.path.exists(f'{d0}/last.pt'):
        ck = torch.load(f'{d0}/last.pt', map_location=DEV)
        model.load_state_dict(ck['m']); opt.load_state_dict(ck['o']); sch.load_state_dict(ck['s']); st = ck['st']
    t0 = time.time()
    for ep in range(st['ep'], epochs or EPOCHS):
        if st['bad'] >= PATIENCE: break
        model.train(); tl = 0.
        for x, y in dl:
            x, y = x.to(DEV), y.to(DEV); opt.zero_grad(set_to_none=True)
            with torch.autocast(DEV, enabled=DEV == 'cuda'):
                lg = model(x)
            l = loss_fn(lg.float(), y); scaler.scale(l).backward(); scaler.step(opt); scaler.update(); tl += l.item()
        model.eval(); vl = 0.
        with torch.no_grad():
            for i in range(0, len(Xv), 16):
                xb = torch.from_numpy(Xv[i:i + 16]).permute(0, 3, 1, 2).float().div(255.).to(DEV)
                yb = torch.from_numpy(Yv[i:i + 16])[:, None].float().to(DEV)
                vl += loss_fn(model(xb).float(), yb).item() * len(xb)
        vl /= len(Xv); sch.step(vl); st['log'].append((ep + 1, tl / len(dl), vl)); st['ep'] = ep + 1
        if vl < st['best'] - 1e-5:
            st['best'], st['bad'] = vl, 0; torch.save(model.state_dict(), f'{d0}/best.pt')
        else: st['bad'] += 1
        st['secs'] += time.time() - t0; t0 = time.time()
        torch.save(dict(m=model.state_dict(), o=opt.state_dict(), s=sch.state_dict(), st=st), f'{d0}/last.pt')
        if verbose: print(f'  POOLED/{net}{tag}/s{s} ep{ep + 1:3d} train {tl / len(dl):.4f} val {vl:.4f} best {st["best"]:.4f}')
    model.load_state_dict(torch.load(f'{d0}/best.pt', map_location=DEV))
    info = dict(ds='POOLED', net=net, split=s, tag=tag, epochs=st['ep'], best_val_loss=st['best'], n_train=int(len(Xtr)),
                params=sum(p.numel() for p in model.parameters()), train_secs=st['secs'], log=st['log'], datasets=datasets,
                build_kw=build_kw, aug=aug or 'base')
    for ds, d in zip(datasets, dd):
        os.makedirs(d, exist_ok=True); X = D[ds][0]; tr, va, te = S[ds]
        np.savez_compressed(f'{d}/pred.npz', val=predict(model, X[va]), test=predict(model, X[te]), val_idx=va, test_idx=te,
                            val_tta=predict(model, X[va], True), test_tta=predict(model, X[te], True))
        json.dump(info, open(f'{d}/done.json', 'w'))
    if os.path.exists(f'{d0}/last.pt'): os.remove(f'{d0}/last.pt')
    return info

# ================================== APP =====================================
APP_DEFAULT = dict(tau0=0.5, delta=0.1, k=5, min_area=15)            # paper Sec. 3.4
APP_GRID = dict(tau0=[0.4, 0.5, 0.6], delta=[0.0, 0.1], k=[3, 5, 7], min_area=[0, 15, 50, 100])

def app(P, tau0=0.5, delta=0.1, k=5, min_area=15, overlap=0.30, mu_hi=0.8):
    """Paper Sec. 3.4. (1) mu=mean(P); tau = clip(tau0 + delta if mu >= mu_hi else tau0 - delta, 0.3, 0.7)
    (2) B = P > tau  (3) k x k elliptical closing  (4) 8-connected components: keep if area >= min_area,
    or if more than `overlap` of the component lies in B."""
    tau = float(np.clip(tau0 + delta if P.mean() >= mu_hi else tau0 - delta, 0.3, 0.7))
    B = (P > tau).astype(np.uint8)
    m = cv2.morphologyEx(B, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    if min_area > 0:
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < min_area:
                c = lab == i
                if B[c].mean() <= overlap: m[c] = 0
    return m

def metrics(pred, gt, eps=1e-9):
    pred, gt = pred.astype(bool), gt.astype(bool)
    tp = (pred & gt).sum(); fp = (pred & ~gt).sum(); fn = (~pred & gt).sum(); tn = (~pred & ~gt).sum()
    return dict(acc=(tp + tn) / (tp + tn + fp + fn), prec=tp / (tp + fp + eps), rec=tp / (tp + fn + eps),
                dice=2 * tp / (2 * tp + fp + fn + eps), iou=tp / (tp + fp + fn + eps), tp=int(tp), fp=int(fp), fn=int(fn))

def tune_app(Pval, Yval, grid=None):
    """Sensitivity of APP to its parameters, measured on the VALIDATION subset only (reviewer 1)."""
    best, bp, rows = -1, None, []
    g = grid or APP_GRID
    for vals in itertools.product(*g.values()):
        kw = dict(zip(g.keys(), vals))
        d = float(np.mean([metrics(app(p / 255., **kw), y)['dice'] for p, y in zip(Pval, Yval)]))
        rows.append(dict(kw, val_dice=d))
        if d > best: best, bp = d, kw
    return bp, rows

# ================================ EVALUATE ==================================
_H = {}
def _hashes(ds):
    if ds not in _H: _H[ds] = [hashlib.md5(x.tobytes()).hexdigest() for x in load_dataset(ds)[0]]
    return _H[ds]

def _seen_hashes(pool, s):
    """md5 of every image used for training or validation in split s (all datasets of the pool)."""
    out = set()
    for ds in pool:
        h = _hashes(ds); tr, va, te = split_idx(len(h), s); out.update(h[i] for i in tr); out.update(h[i] for i in va)
    return out

def val_dice(tags, nets=None, s=0, datasets=None):
    """Model selection table: mean per-image Dice on the VALIDATION subsets (threshold 0.5, no APP)."""
    import pandas as pd
    rows = []
    for tag in tags:
        for net in nets or NETS:
            r = dict(tag=tag, net=net)
            for ds in datasets or POOL:
                d = run_dir(ds, net, s, tag)
                if not os.path.exists(f'{d}/done.json'): continue
                z = np.load(f'{d}/pred.npz'); Y = load_dataset(ds)[1]
                r[ds] = np.mean([metrics(p >= 128, Y[i])['dice'] for p, i in zip(z['val'], z['val_idx'])])
                if 'val_tta' in z.files: r[ds + '_tta'] = np.mean([metrics(p >= 128, Y[i])['dice'] for p, i in zip(z['val_tta'], z['val_idx'])])
            if len(r) > 2: rows.append(r)
    df = pd.DataFrame(rows).round(4); os.makedirs(f'{OUT}/results', exist_ok=True)
    df.to_csv(f'{OUT}/results/val_selection_split{s}.csv', index=False); print(df.to_string()); return df

GAMMAS = (0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 2.5)        # < 1 brightens, > 1 darkens the test images
def robustness(tag='_pooled', nets=None, splits=(0,), datasets=None, gammas=GAMMAS):
    """Illumination stress test: every trained network predicts the same TEST images after a gamma change
    (I' = I ** gamma). No retraining, no tuning. Writes robustness{tag}.csv (per-image Dice, threshold 0.5)."""
    import pandas as pd
    rows = []; f = f'{OUT}/results/robustness{tag}.csv'; want = set(nets or NETS)
    old = pd.read_csv(f) if os.path.exists(f) and gammas == GAMMAS and datasets is None else pd.DataFrame(columns=['net', 'split'])
    have = set(zip(old['net'], old['split']))               # finished (net, split) pairs are kept, only new ones are predicted
    for s in splits:
        for net in nets or NETS:
            d0 = f'{OUT}/runs/POOLED/{net}{tag}/split{s}'
            if (net, s) in have or not os.path.exists(f'{d0}/best.pt'): continue
            dn = [run_dir(ds, net, s, tag) for ds in datasets or POOL]
            if not os.path.exists(f'{dn[0]}/done.json'): continue
            info = json.load(open(f'{dn[0]}/done.json'))
            model = build(net, **(info.get('build_kw') or {})).to(DEV); model.load_state_dict(torch.load(f'{d0}/best.pt', map_location=DEV))
            seen = _seen_hashes(info.get('datasets') or POOL, s)
            for ds in datasets or POOL:
                X, Y, names = load_dataset(ds); te = [i for i in split_idx(len(X), s)[2] if _hashes(ds)[i] not in seen]
                for g in gammas:
                    Xg = (255. * (X[te] / 255.) ** g).round().astype(np.uint8); P = predict(model, Xg)
                    rows += [dict(dataset=ds, net=net, split=s, gamma=g, image=names[i], dice=metrics(p >= 128, Y[i])['dice']) for p, i in zip(P, te)]
    df = pd.concat([old, pd.DataFrame(rows)], ignore_index=True) if len(old) else pd.DataFrame(rows)
    os.makedirs(f'{OUT}/results', exist_ok=True)
    if rows or not os.path.exists(f): df.to_csv(f, index=False)
    df = df[df['net'].isin(want) & df['split'].isin(list(splits))] if len(df) else df
    t = df.groupby(['dataset', 'net', 'gamma']).dice.mean().unstack('gamma').round(4)
    t.to_csv(f'{OUT}/results/robustness_summary{tag}.csv'); print(t.to_string()); return df

HGR1_URL = 'https://sun.aei.polsl.pl/~mkawulok/gestures/'       # official HGR database page (M. Kawulok); research use, cite the listed papers
HGR1_DIR = f'{OUT}/data/hgr1_official'

DATASETS['HGR1'] = HGR1_DIR; MASK_RULE['HGR1'] = 'invert'      # official masks: skin black on white (checked on results/hgr1_preview.png)

def fetch_hgr1():
    """Downloads the official HGR1 files (hgr1_images.zip, hgr1_skin.zip) once, unpacks only image files (flat names),
    prints counts and raw mask statistics and writes results/hgr1_preview.png (image | raw mask) for a visual check.
    Nothing is trained on these images."""
    import urllib.request, zipfile
    os.makedirs(HGR1_DIR, exist_ok=True)
    for z, sub in (('hgr1_images.zip', 'images'), ('hgr1_skin.zip', 'skin_masks')):
        d = f'{HGR1_DIR}/{sub}'
        if os.path.isdir(d) and len(os.listdir(d)) > 100: continue
        zp = f'/content/{z}' if os.path.isdir('/content') else f'{HGR1_DIR}/{z}'
        urllib.request.urlretrieve(HGR1_URL + z, zp); print(z, os.path.getsize(zp) // 2 ** 20, 'MB')
        os.makedirs(d, exist_ok=True)
        with zipfile.ZipFile(zp) as zf:
            for m in zf.infolist():
                b = os.path.basename(m.filename)
                if m.is_dir() or not b.lower().endswith(IMG_EXT) or b.startswith('.'): continue
                with zf.open(m) as src, open(f'{d}/{b}', 'wb') as dst: dst.write(src.read())
    pairs, n_img, n_msk = list_pairs(HGR1_DIR); print('HGR1 official:', n_img, 'images,', n_msk, 'masks,', len(pairs), 'pairs')
    dark, rows = [], []
    for k, (ip, mp) in enumerate(pairs):
        mk = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
        if mk is None: continue
        dark.append((mk < 128).mean())
        if k % max(1, len(pairs) // 8) == 0 and len(rows) < 8:
            im = cv2.resize(cv2.imread(ip), (192, 192)); m3 = cv2.cvtColor(cv2.resize(mk, (192, 192), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
            rows.append(np.hstack([im, m3]))
    dark = np.array(dark); print(f'raw masks: dark-pixel fraction mean {dark.mean():.3f}, min {dark.min():.3f}, max {dark.max():.3f}')
    if rows:
        os.makedirs(f'{OUT}/results', exist_ok=True)
        cv2.imwrite(f'{OUT}/results/hgr1_preview.png', np.vstack([np.hstack(rows[:4]), np.hstack(rows[4:8])]) if len(rows) == 8 else np.vstack(rows))
    with open(f'{OUT}/results/hgr1_fetch.json', 'w') as f: json.dump(dict(images=n_img, masks=n_msk, pairs=len(pairs), dark_mean=float(dark.mean())), f)

def find_hgr():
    """Lists candidate sources of clean HGR images on Drive (the hand/skin_hand copies carry a drawn contour)."""
    import glob, zipfile
    for z in glob.glob(f'{DRIVE}/**/hand.zip', recursive=True):
        try:
            n = zipfile.ZipFile(z).namelist(); print(z, len(n), 'entries'); print('   ', n[:12])
        except Exception as e: print(z, 'PROBLEM', e)
    for d in glob.glob(f'{DRIVE}/**/original_images', recursive=True):
        f = sorted(os.listdir(d)); print(d, len(f), 'files', f[:6])

def evaluate(datasets=None, nets=None, tag='', tta=False, out_tag=None):
    """Builds results_per_image.csv (the single source for every table) + summary tables."""
    import pandas as pd
    from scipy.stats import wilcoxon
    rows, app_rows, n_excl = [], [], 0; out_tag = (tag + ('_tta' if tta else '')) if out_tag is None else out_tag
    for ds in datasets or DATASETS:
        if not os.path.isdir(f'{OUT}/runs/{ds}{VER.get(ds, "")}'): continue
        X, Y, names = load_dataset(ds)
        for net in nets or NETS + NETS2 + BASELINES + EXTRA_BASE + PLUGINS + STRONG:
            for s in range(N_SPLITS):
                d = run_dir(ds, net, s, tag)
                if not os.path.exists(f'{d}/done.json'): continue
                z = np.load(f'{d}/pred.npz'); kw = APP_DEFAULT
                kv, kt = ('val_tta', 'test_tta') if tta and 'test_tta' in z.files else ('val', 'test')
                seen = _seen_hashes(json.load(open(f'{d}/done.json')).get('datasets') or [ds], s)
                keep = [_hashes(ds)[i] not in seen for i in z['test_idx']]; n_excl += len(keep) - sum(keep)
                if net in NETS + NETS2:
                    app_rows += [dict(r, dataset=ds, net=net, split=s) for r in tune_app(z[kv], Y[z['val_idx']])[1]]
                for p, i, k in zip(z[kt], z['test_idx'], keep):
                    if not k: continue          # exact duplicate of a training/validation image: not a fair test image
                    for use_app in (0, 1):
                        m = app(p / 255., **kw) if use_app else (p >= 128)
                        rows.append(dict(dataset=ds, net=net, app=use_app, split=s, image=names[i], **metrics(m, Y[i])))
    df = pd.DataFrame(rows)
    if df.empty: print('no finished runs yet'); return df
    print(f'test predictions left out because the image is an exact duplicate of a train/val image: {n_excl}')
    inv = {v: k for k, v in MODELS.items()}
    df['model'] = [inv.get((n, a), f'{n}+APP' if a else n) for n, a in zip(df.net, df['app'])]
    os.makedirs(f'{OUT}/results', exist_ok=True)
    df.to_csv(f'{OUT}/results/results_per_image{out_tag}.csv', index=False)
    pd.DataFrame(app_rows).to_csv(f'{OUT}/results/app_grid_validation{out_tag}.csv', index=False)
    per_split = df.groupby(['dataset', 'model', 'split'])[['acc', 'prec', 'rec', 'dice', 'iou']].mean().reset_index()
    summ = per_split.groupby(['dataset', 'model'])[['acc', 'prec', 'rec', 'dice', 'iou']].agg(['mean', 'std', 'count']).round(4)
    summ.to_csv(f'{OUT}/results/summary_mean_sd{out_tag}.csv')
    c = df.groupby(['dataset', 'model', 'split'])[['tp', 'fp', 'fn']].sum().reset_index()   # dataset-level (pixel-pooled) scores
    c['dice_ds'] = 2 * c.tp / (2 * c.tp + c.fp + c.fn); c['iou_ds'] = c.tp / (c.tp + c.fp + c.fn)
    micro = c.groupby(['dataset', 'model'])[['dice_ds', 'iou_ds']].agg(['mean', 'std', 'count']).round(4)
    micro.to_csv(f'{OUT}/results/summary_dataset_level{out_tag}.csv')
    tests = []                                          # paired Wilcoxon on per-image Dice, all splits pooled
    for ds, g in df.groupby('dataset'):
        piv = g.pivot_table(index=['split', 'image'], columns='model', values='dice')
        for a, b in [('M8', 'M1'), ('M8', 'M7'), ('M7', 'M1'), ('M2', 'M1'), ('M3', 'M1'), ('M4', 'M1'), ('M7', 'M3'),
                     ('M7', 'deeplabv3plus'), ('M7', 'unetpp'), ('M7', 'segformer_b2')] + [(p, p.split('__')[0]) for p in PLUGINS] + \
                    [(HM, b) for HM in ('hyb_mlalf_ahp2',) for b in ('segformer_b2', 'deeplabv3plus', 'unetpp', 'hyb_max', 'hyb_ahp2', 'M7')] + \
                    [('hyb_mlalf_ahp2+APP', 'hyb_mlalf_ahp2'), ('hyb_ahp2', 'hyb_max'), ('hyb_max', 'hyb_none')] + \
                    [('M3v2', 'M1'), ('M7v2', 'M1'), ('M7v2', 'M2'), ('M7v2', 'M3v2'), ('M3v2', 'M3'), ('M7v2', 'M7'),
                     ('M6v2', 'M3v2'), ('M8v2', 'M7v2'), ('M7v2', 'unetpp'), ('M7v2', 'unetpp_imagenet'), ('M7v2', 'deeplabv3plus'),
                     ('M7v2', 'segformer_b2'), ('unetpp_imagenet', 'unetpp'), ('hyb_mlalf_ahp2', 'unetpp_imagenet')]:
            if a in piv and b in piv:
                q = piv[[a, b]].dropna(); dlt = (q[a] - q[b]).values
                p = wilcoxon(dlt).pvalue if np.any(dlt != 0) else 1.0
                rng = np.random.RandomState(0); bs = [dlt[rng.randint(0, len(dlt), len(dlt))].mean() for _ in range(5000)]
                tests.append(dict(dataset=ds, comparison=f'{a} vs {b}', n=len(dlt), mean_diff=dlt.mean(),
                                  ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5), wilcoxon_p=p))
    pd.DataFrame(tests).round(5).to_csv(f'{OUT}/results/paired_tests{out_tag}.csv', index=False)
    print(summ['dice'].join(micro['dice_ds'], rsuffix='_dataset_level')); return df

# ================================== PLANS ===================================
def plan(datasets, nets, splits):
    return [(d, n, s) for s in splits for d in datasets for n in nets]

PLAN_PILOT = plan(['Pratheepan', 'TDSD'], ['unet', 'mlalf_ahp'], [0])          # ~1 GPU hour: look before the big run
PLAN_MAIN  = plan(['Pratheepan', 'TDSD', 'HGR', 'FSD'], NETS, range(N_SPLITS))  # 80 trainings
PLAN_BASE  = plan(['Pratheepan', 'TDSD', 'HGR', 'FSD'], BASELINES, range(N_SPLITS))

def run(todo, **kw):
    for i, (ds, net, s) in enumerate(todo):
        t = time.time(); info = train_one(ds, net, s, **kw)
        print(f'[{i + 1}/{len(todo)}] {ds}/{net}/split{s}: {info["epochs"]} epochs, best val loss {info["best_val_loss"]:.4f} ({time.time() - t:.0f}s)')

# ================================== MAIN ====================================
FINAL_TAG, FINAL_KW, FINAL_AUG = '_sd4', {'depth': 4}, 'strong'     # chosen on validation Dice of split 0 (val_selection_split0.csv)

def main(splits=range(N_SPLITS), nets=('unet', 'mlalf_ahp', 'ahp', 'mlalf')):
    """Final configuration: pooled training, 4 encoder stages, strong augmentation, fixed MLALF, flip TTA at test time.
    Resumable; after every stage the test tables and the illumination stress test are rewritten.
    Order: our four networks on splits 0-1, the three comparison models on split 0 (first fair comparison),
    the plug-in models (PLUGINS) on split 0, then split by split (N_SPLITS) our networks, the comparison models
    and the pretrained-encoder variant. Same data, splits, augmentation, loss,
    optimiser, early stopping and test-time flip for every model."""
    def done(n, s): return all(os.path.exists(f'{run_dir(ds, n, s, FINAL_TAG)}/done.json') for ds in POOL)
    def ours(ss):
        for s in ss:
            new = [n for n in nets if not done(n, s)]           # tables are rewritten only when something new was trained
            for n in new: train_pooled(n, s, tag=FINAL_TAG, aug=FINAL_AUG, build_kw=FINAL_KW)
            if new: report(s)
    def base(ss, which=BASELINES):
        for s in ss:
            new = [n for n in which if not done(n, s)]
            for n in new:
                try: train_pooled(n, s, tag=FINAL_TAG, aug=FINAL_AUG)
                except Exception as e: print('BASELINE PROBLEM', n, s, repr(e))
            if new: report(s)
    def report(s):
        evaluate(tag=FINAL_TAG, tta=True)
        try: external_test(); failure_cases()
        except Exception as e: print('external/failure problem', repr(e))
        try: val_dice([FINAL_TAG], nets=list(nets) + BASELINES + PLUGINS + STRONG, s=0)
        except Exception as e: print('val_dice problem', repr(e))
        try: robustness(FINAL_TAG, nets=list(nets) + BASELINES + PLUGINS + STRONG, splits=range(max(splits) + 1))
        except Exception as e: print('robustness problem', repr(e))
    if not os.path.exists(f'{OUT}/results/hgr1_fetch.json'):
        try: fetch_hgr1()                 # official HGR1 files, used only as an external test set
        except Exception as e: print('HGR1 fetch problem', repr(e))
    ss = list(splits)
    ours(ss[:2]); base(ss[:1])
    base(ss[:1], PLUGINS)          # plug-in test on split 0 (no validation gain for any plug-in -> not repeated on the other splits)
    def block(sp):                 # split by split: our four networks, the comparison models, the pretrained-encoder variant
        for s in sp: ours([s]); base([s]); base([s], HYB_MAIN)
    base(ss[:1], HYB_MAIN)         # full pretrained-encoder model (MLALF + AHP-Fusion) on split 0
    block(ss[1:3])                 # three complete splits first
    main2()                        # illumination-shift protocol for our networks + reviewer-1 ablations (single session: the account allows one GPU session)
    block(ss[3:])
    if not os.path.exists(f'{OUT}/results/efficiency.csv'):
        try: efficiency()
        except Exception as e: print('efficiency problem', repr(e))

def main2():
    """Second, parallel session: experiments that share no run folder and no result file with main()."""
    try: illum_ours()              # illumination-shift protocol for our four networks (no photometric augmentation), splits 0-2
    except Exception as e: print('illum_ours problem', repr(e))
    try: ablations()               # reviewer 1: MLALF thresholds / gains / branches, AHP-Fusion weight constraint
    except Exception as e: print('ablations problem', repr(e))

HYB_MAIN = ['hyb_mlalf_ahp2', 'hyb_max']     # eU-Net with pretrained encoder: full model (MLALF + AHP-Fusion) and the same network without the two modules
WIDE_TAG, WIDE_KW = '_sd4w64', {'depth': 4, 'base': 64}             # our network at the parameter budget of the comparison models
STRONG = ['hyb_mlalf_ahp', 'hyb_none', 'hyb_ahp', 'hyb_max', 'hyb_ahp2', 'hyb_mlalf_ahp2']         # eU-Net-PT and its ablations (HybridEUNet)

ILL_TAG = '_d4geo'      # same networks, geometric augmentation only (flip, rotation): training lighting = dataset lighting

ILL_STRONG = ['hyb_max', 'hyb_ahp2', 'hyb_none']     # hybrid network under the illumination-shift protocol

def illum(splits=(0, 1, 2)):
    """Illumination-shift protocol. Every network (ours and the comparison models) is trained WITHOUT photometric
    augmentation, then tested on gamma-transformed test images (robustness()). This isolates how much robustness to
    unseen lighting each architecture brings by itself, which is what MLALF / AHP-Fusion are designed for."""
    rn = list(NETS) + BASELINES + ILL_STRONG
    for n in ILL_STRONG:                                    # split 0 first: max pooling vs AHP-Fusion v2 in the hybrid network
        try: train_pooled(n, 0, tag=ILL_TAG, aug='base')
        except Exception as e: print('ILLUM PROBLEM', n, 0, repr(e))
        try: robustness(ILL_TAG, nets=rn, splits=(0,))
        except Exception as e: print('illum report problem', repr(e))
    for s in splits:
        for n in NETS:
            try: train_pooled(n, s, tag=ILL_TAG, aug='base', build_kw=FINAL_KW)
            except Exception as e: print('ILLUM PROBLEM', n, s, repr(e))
        for n in BASELINES:
            try: train_pooled(n, s, tag=ILL_TAG, aug='base')
            except Exception as e: print('ILLUM PROBLEM', n, s, repr(e))
        try:
            evaluate(tag=ILL_TAG, tta=True)
            robustness(ILL_TAG, nets=rn, splits=range(s + 1))
        except Exception as e: print('illum report problem', repr(e))

def external_test(name='HGR1', tag=None, nets=None, tta=True):
    """External test set: every trained network (no retraining, no tuning) predicts ALL images of a dataset that was
    never used for training or validation. Writes results/external_{name}{tag}.csv (per image) and a summary
    (mean and SD over splits of the per-image Dice / IoU, plus pixel-pooled Dice). Finished (net, split) pairs are kept."""
    import pandas as pd
    tag = FINAL_TAG if tag is None else tag; f = f'{OUT}/results/external_{name}{tag}.csv'
    old = pd.read_csv(f) if os.path.exists(f) else pd.DataFrame(columns=['net', 'split']); have = set(zip(old['net'], old['split'])); rows = []
    X = Y = names = None
    for net in nets or NETS + NETS2 + BASELINES + EXTRA_BASE + STRONG:
        for s in range(N_SPLITS):
            d0 = f'{OUT}/runs/POOLED/{net}{tag}/split{s}'; dn = run_dir(POOL[0], net, s, tag)
            if (net, s) in have or not os.path.exists(f'{d0}/best.pt') or not os.path.exists(f'{dn}/done.json'): continue
            if X is None: X, Y, names = load_dataset(name)
            info = json.load(open(f'{dn}/done.json'))
            model = build(net, **(info.get('build_kw') or {})).to(DEV); model.load_state_dict(torch.load(f'{d0}/best.pt', map_location=DEV))
            P = predict(model, X, tta=tta); del model
            rows += [dict(net=net, split=s, image=names[i], **metrics(P[i] >= 128, Y[i])) for i in range(len(X))]
    df = pd.concat([old, pd.DataFrame(rows)], ignore_index=True) if rows else old
    if df.empty: print('external_test: nothing to evaluate yet'); return df
    if rows: os.makedirs(f'{OUT}/results', exist_ok=True); df.to_csv(f, index=False)
    ps = df.groupby(['net', 'split'])[['acc', 'prec', 'rec', 'dice', 'iou']].mean().reset_index()
    c = df.groupby(['net', 'split'])[['tp', 'fp', 'fn']].sum().reset_index(); ps['dice_ds'] = (2 * c.tp / (2 * c.tp + c.fp + c.fn)).values
    summ = ps.groupby('net')[['prec', 'rec', 'dice', 'iou', 'dice_ds']].agg(['mean', 'std', 'count']).round(4)
    summ.to_csv(f'{OUT}/results/external_{name}{tag}_summary.csv'); print(summ[['dice', 'dice_ds']].to_string()); return df

def failure_cases(nets=None, tag=None, s=0, k=12):
    """Failure analysis (reviewer 2): the k test images with the lowest Dice of each network on each dataset, with the
    numbers needed to describe the error (image brightness, skin share, false-positive / false-negative pixel shares),
    and a picture per dataset: image | ground truth | prediction (false positives red, false negatives blue)."""
    import pandas as pd
    tag = FINAL_TAG if tag is None else tag; rows = []
    for net in nets or [n for n in ('hyb_mlalf_ahp2', 'mlalf_ahp', 'segformer_b2')]:
        for ds in POOL:
            d = run_dir(ds, net, s, tag)
            if not os.path.exists(f'{d}/pred.npz'): continue
            X, Y, names = load_dataset(ds); z = np.load(f'{d}/pred.npz'); kt = 'test_tta' if 'test_tta' in z.files else 'test'
            rec = []
            for p, i in zip(z[kt], z['test_idx']):
                m = p >= 128; y = Y[i].astype(bool); n = y.size
                rec.append(dict(dataset=ds, net=net, split=s, image=names[i], idx=int(i), dice=metrics(m, y)['dice'], brightness=float(X[i].mean() / 255.),
                                skin_share=float(y.mean()), fp_share=float((m & ~y).sum() / n), fn_share=float((~m & y).sum() / n)))
            rec = sorted(rec, key=lambda r: r['dice'])[:k]; rows += rec; pm = dict(zip(z['test_idx'].tolist(), z[kt]))
            tiles = []
            for r in rec:
                i = r['idx']; im = cv2.cvtColor(X[i], cv2.COLOR_RGB2BGR); y = Y[i].astype(bool); m = pm[i] >= 128
                gt = np.repeat((Y[i] * 255)[..., None], 3, 2).astype(np.uint8); pr = np.repeat((m * 255)[..., None], 3, 2).astype(np.uint8)
                pr[m & ~y] = (0, 0, 255); pr[~m & y] = (255, 0, 0)
                cv2.putText(pr, f"{r['dice']:.2f}", (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0), 2)
                tiles.append(np.hstack([im, gt, pr]))
            if tiles:
                h = (len(tiles) + 1) // 2; blank = np.zeros_like(tiles[0])
                tiles += [blank] * (2 * h - len(tiles))
                os.makedirs(f'{OUT}/results', exist_ok=True)
                cv2.imwrite(f'{OUT}/results/failures_{ds}_{net}{tag}.jpg', np.hstack([np.vstack(tiles[:h]), np.vstack(tiles[h:])]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    df = pd.DataFrame(rows)
    if len(df): df.drop(columns='idx').round(4).to_csv(f'{OUT}/results/failure_cases{tag}.csv', index=False)
    return df

ABL_MLALF = {                       # reviewer 1: sensitivity of MLALF to its thresholds, gains and number of attention branches
    'thr_30_80': dict(t_d=0.30, t_b=0.80), 'thr_50_60': dict(t_d=0.50, t_b=0.60),
    'gain_125_085': dict(g_d=1.25, g_b=0.85), 'gain_200_050': dict(g_d=2.0, g_b=0.5),
    'branch_gen': dict(branches=('gen',)), 'branch_gen_loc': dict(branches=('gen', 'loc'))}
ABL_AHP = {'sum1': 'sum1', 'fixed': 'fixed'}    # reviewer 1: alpha + beta = 1 and fixed 0.5 / 0.5 instead of free weights

def ablations(s=0):
    """Module ablations on the lightweight eU-Net (MLALF + AHP-Fusion; AHP-Fusion alone for the weight constraint), split s,
    under the illumination-shift protocol (no photometric augmentation) so that the modules, not the augmentation, have to
    deal with the lighting. Reference rows: mlalf_ahp and ahp of illum_ours(). Writes results/ablation_modules.csv
    (test Dice of every variant at each gamma, gamma 1.0 = unchanged test images)."""
    import pandas as pd
    jobs = [('mlalf_ahp', f'{ILL_TAG}_{k}', dict(FINAL_KW, mlalf_kw=v)) for k, v in ABL_MLALF.items()] + \
           [('ahp', f'{ILL_TAG}_ahp{k}', dict(FINAL_KW, ahp_mode=v)) for k, v in ABL_AHP.items()]
    out = []
    for net, tag, kw in jobs:
        try: train_pooled(net, s, tag=tag, aug='base', build_kw=kw)
        except Exception as e: print('ABLATION PROBLEM', net, tag, repr(e)); continue
    for net, tag, kw in [('mlalf_ahp', ILL_TAG, None), ('ahp', ILL_TAG, None)] + jobs:
        try:
            df = robustness(tag, nets=[net], splits=(s,))
            if len(df): out.append(df.assign(variant=f'{net}{tag}'))
        except Exception as e: print('ablation report problem', tag, repr(e))
    if out:
        t = pd.concat(out).groupby(['dataset', 'variant', 'gamma']).dice.mean().unstack('gamma').round(4)
        t.to_csv(f'{OUT}/results/ablation_modules.csv'); print(t.to_string())

def illum_ours(splits=(0, 1, 2)):
    """Illumination-shift protocol restricted to our four networks: trained WITHOUT photometric augmentation,
    tested on gamma-transformed test images. Isolates what MLALF / AHP-Fusion add to robustness against unseen lighting."""
    new = False
    for s in splits:
        for n in NETS:
            if all(os.path.exists(f'{run_dir(ds, n, s, ILL_TAG)}/done.json') for ds in POOL): continue
            try: train_pooled(n, s, tag=ILL_TAG, aug='base', build_kw=FINAL_KW); new = True
            except Exception as e: print('ILLUM PROBLEM', n, s, repr(e))
    if new or not os.path.exists(f'{OUT}/results/robustness_summary{ILL_TAG}_ours.csv'):
        df = robustness(ILL_TAG, nets=list(NETS) + ILL_STRONG, splits=splits)
        df[df.net.isin(list(NETS))].groupby(['dataset', 'net', 'gamma']).dice.mean().unstack('gamma').round(4).to_csv(f'{OUT}/results/robustness_summary{ILL_TAG}_ours.csv')

def explore(s=0, wide=True):
    """Split 0 only. (a) our U-Net / eU-Net with 64 base channels (~31-33 M parameters, the size of the comparison models);
    (b) U-Net decoder on the ImageNet-pretrained MiT-B2 encoder of SegFormer-B2, without and with MLALF.
    Writes results/val_selection_explore.csv (validation Dice); the test subsets are not looked at here."""
    import pandas as pd
    for n in STRONG:
        try: train_pooled(n, s, tag=FINAL_TAG, aug=FINAL_AUG)
        except Exception as e: print('EXPLORE PROBLEM', n, repr(e))
        try: val_dice([FINAL_TAG], nets=list(NETS) + BASELINES + PLUGINS + STRONG, s=s)
        except Exception as e: print('val_dice problem', repr(e))
    for n in ('mlalf_ahp',) if wide else ():
        try: train_pooled(n, s, tag=WIDE_TAG, aug=FINAL_AUG, build_kw=WIDE_KW)
        except Exception as e: print('EXPLORE PROBLEM', n, repr(e))
    a = val_dice([FINAL_TAG], nets=list(NETS) + BASELINES + PLUGINS + STRONG, s=s)
    try: b = val_dice([WIDE_TAG], nets=['unet', 'mlalf_ahp'], s=s) if wide else a.iloc[:0]
    except Exception as e: print('val_dice problem', repr(e)); b = a.iloc[:0]
    df = pd.concat([a, b], ignore_index=True); df.to_csv(f'{OUT}/results/val_selection_explore.csv', index=False)
    print(df.to_string()); return df

def efficiency(nets=None, n_warm=20, n_run=100):
    """Size and speed of every network on one 256x256 RGB image: parameters, GFLOPs (torch FlopCounterMode,
    multiply-add = 2 FLOPs) and mean GPU latency (batch 1, eval mode, fp32, after warm-up), plus throughput at batch 16."""
    import pandas as pd
    from torch.utils.flop_counter import FlopCounterMode
    rows = []
    for net in nets or list(NETS) + NETS2 + BASELINES + EXTRA_BASE + ['hyb_mlalf_ahp2', 'hyb_max']:
        m = build(net, **(FINAL_KW if net in NETS + NETS2 else {})).to(DEV).eval()
        x = torch.rand(1, 3, IMG, IMG, device=DEV); xb = torch.rand(16, 3, IMG, IMG, device=DEV)
        with torch.no_grad():
            with FlopCounterMode(display=False) as fc: m(x)
            for _ in range(n_warm): m(x)
            if DEV == 'cuda': torch.cuda.synchronize()
            t = time.time()
            for _ in range(n_run): m(x)
            if DEV == 'cuda': torch.cuda.synchronize()
            lat = (time.time() - t) / n_run * 1000
            for _ in range(3): m(xb)
            if DEV == 'cuda': torch.cuda.synchronize()
            t = time.time()
            for _ in range(10): m(xb)
            if DEV == 'cuda': torch.cuda.synchronize()
            thr = 160 / (time.time() - t)
        rows.append(dict(net=net, params_M=sum(p.numel() for p in m.parameters()) / 1e6, gflops=fc.get_total_flops() / 1e9,
                         latency_ms_b1=lat, images_per_s_b16=thr, device=torch.cuda.get_device_name(0) if DEV == 'cuda' else 'cpu'))
        del m; torch.cuda.empty_cache() if DEV == 'cuda' else None
    df = pd.DataFrame(rows).round(3); os.makedirs(f'{OUT}/results', exist_ok=True)
    df.to_csv(f'{OUT}/results/efficiency.csv', index=False); print(df.to_string()); return df


# ============================ ADDITIONAL EXPERIMENTS ===========================
def main3(splits=range(N_SPLITS)):
    """Additional experiments:
    (0) size and speed of every network on the T4, including eU-Net-PT;
    (1a) eU-Net with the spatial-channel AHP-Fusion gate of eU-Net-PT (ahp2, mlalf_ahp2 = M3', M7'), standard protocol, 3 splits;
    (1b) the same two networks under the illumination-shift protocol (no photometric augmentation), 3 splits;
    (2)  UNet++ with an ImageNet-pretrained encoder, standard protocol, 3 splits.
    Resumable: finished runs are skipped. Earlier result files are copied to results/backup_v23 before the first rewrite."""
    import shutil, glob
    bk = f'{OUT}/results/backup_v23'
    if not os.path.isdir(bk):
        os.makedirs(bk); [shutil.copy(f, bk) for f in glob.glob(f'{OUT}/results/*.csv')]
    if not os.path.exists(f'{OUT}/results/efficiency_v24.csv'):
        try: efficiency(); shutil.copy(f'{OUT}/results/efficiency.csv', f'{OUT}/results/efficiency_v24.csv')
        except Exception as e: print('efficiency problem', repr(e))
    def done(n, s, tag): return all(os.path.exists(f'{run_dir(ds, n, s, tag)}/done.json') for ds in POOL)
    for s in splits:                                                     # (1a)
        new = [n for n in NETS2 if not done(n, s, FINAL_TAG)]
        for n in new: train_pooled(n, s, tag=FINAL_TAG, aug=FINAL_AUG, build_kw=FINAL_KW)
        if new: evaluate(tag=FINAL_TAG, tta=True)
    for s in splits:                                                     # (1b)
        new = [n for n in NETS2 if not done(n, s, ILL_TAG)]
        for n in new: train_pooled(n, s, tag=ILL_TAG, aug='base', build_kw=FINAL_KW)
        if new:
            evaluate(tag=ILL_TAG, tta=True)
            robustness(ILL_TAG, nets=list(NETS) + NETS2 + ILL_STRONG, splits=range(s + 1))
    for s in splits:                                                     # (2)
        if not done('unetpp_imagenet', s, FINAL_TAG):
            try: train_pooled('unetpp_imagenet', s, tag=FINAL_TAG, aug=FINAL_AUG); evaluate(tag=FINAL_TAG, tta=True)
            except Exception as e: print('UNET++ IMAGENET PROBLEM', s, repr(e))
    try: external_test(); failure_cases()
    except Exception as e: print('external/failure problem', repr(e))
    try: robustness(FINAL_TAG, nets=list(NETS) + NETS2 + BASELINES + EXTRA_BASE + PLUGINS + STRONG, splits=range(max(splits) + 1))
    except Exception as e: print('robustness problem', repr(e))
    print('main3 finished')

def main4(splits=range(N_SPLITS)):
    """The spatial-channel gate did not improve eU-Net (M7' vs M7, standard protocol, 3 splits), so step (1b) of
    main3 is not needed. Runs step (2) and the final steps of main3 only. Resumable: finished runs are skipped."""
    def done(n, s, tag): return all(os.path.exists(f'{run_dir(ds, n, s, tag)}/done.json') for ds in POOL)
    for s in splits:
        if not done('unetpp_imagenet', s, FINAL_TAG):
            try: train_pooled('unetpp_imagenet', s, tag=FINAL_TAG, aug=FINAL_AUG); evaluate(tag=FINAL_TAG, tta=True)
            except Exception as e: print('UNET++ IMAGENET PROBLEM', s, repr(e))
    try: external_test(); failure_cases()
    except Exception as e: print('external/failure problem', repr(e))
    try: robustness(FINAL_TAG, nets=list(NETS) + NETS2 + BASELINES + EXTRA_BASE + PLUGINS + STRONG, splits=range(max(splits) + 1))
    except Exception as e: print('robustness problem', repr(e))
    print('main4 finished')
