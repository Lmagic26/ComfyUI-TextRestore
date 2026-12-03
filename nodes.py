"""ComfyUI nodes: restore original text / logo detail onto a redrawn image.

Pipeline per image
    M      user mask, painted on the redrawn image, loosely over the text block
    O_al   original image, registered into the redrawn frame with ECC
    B_R    redrawn image with the garble erased        (LaMa)
    B_O    original image with the text erased         (LaMa)
    a,F    the original text layer, unmixed out of O
    K      per-pixel illumination ratio plate_R / plate_O
    out    B_R*(1-a) + a*K*F
"""

import os
import glob

import numpy as np
import cv2
import torch

try:
    import folder_paths
except Exception:  # allows importing outside ComfyUI for tests
    folder_paths = None

try:
    from . import textfix_core as C
except ImportError:
    import textfix_core as C

LAMA_EXT = (".pt",)

_CACHE = {}


# --------------------------------------------------------------------------
def model_search_dirs():
    dirs = []
    if folder_paths is not None:
        base = getattr(folder_paths, "models_dir", None) or ""
        for sub in ("lama", "inpaint", "inpaint/lama"):
            d = os.path.join(base, *sub.split("/"))
            if os.path.isdir(d):
                dirs.append(d)
        for name in ("lama", "inpaint"):
            try:
                dirs.extend(folder_paths.get_folder_paths(name))
            except Exception:
                pass
    for d in dirs:
        if os.path.isdir(d):
            yield d


def list_lama_models():
    seen, out = set(), []
    for d in model_search_dirs():
        for f in sorted(glob.glob(os.path.join(d, "*"))):
            if f.lower().endswith(LAMA_EXT) and os.path.isfile(f):
                n = os.path.basename(f)
                if n not in seen:
                    seen.add(n)
                    out.append(n)
    return out or ["big-lama.pt"]


def resolve_lama(name):
    for d in model_search_dirs():
        p = os.path.join(d, name)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"LaMa weights not found: {name}")


class LamaJit:
    def __init__(self, path, device):
        self.dev = torch.device(device)
        self.m = torch.jit.load(path, map_location=self.dev).eval()
        for p in self.m.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def __call__(self, rgb01, mask01):
        h, w = mask01.shape
        ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
        img = np.pad(rgb01, ((0, ph), (0, pw), (0, 0)), mode="reflect")
        msk = np.pad((mask01 > 0.5).astype(np.float32), ((0, ph), (0, pw)), mode="edge")
        t = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).float()[None].to(self.dev)
        m = torch.from_numpy(np.ascontiguousarray(msk))[None, None].to(self.dev)
        out = self.m(t, m)[0].permute(1, 2, 0).float().cpu().numpy()[:h, :w]
        return np.clip(out, 0.0, 1.0)


def get_lama(name, device):
    key = (name, str(device))
    if key not in _CACHE:
        _CACHE[key] = LamaJit(resolve_lama(name), device)
    return _CACHE[key]


# --------------------------------------------------------------------------
def bbox_of(mask, thr=0.5):
    ys, xs = np.nonzero(mask > thr)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def round_up(v, k=8):
    return int(np.ceil(v / k) * k)


def plate_roi(img, mask, lama, margin_frac=0.75, min_margin=48):
    """Run LaMa only on a crop around the mask, then paste it back."""
    bb = bbox_of(mask)
    if bb is None:
        return img.copy()
    x0, y0, x1, y1 = bb
    h, w = mask.shape
    m = max(min_margin, int(margin_frac * max(x1 - x0, y1 - y0)))
    cx0, cy0 = max(0, x0 - m), max(0, y0 - m)
    cx1, cy1 = min(w, x1 + m), min(h, y1 + m)
    cw, ch = round_up(cx1 - cx0), round_up(cy1 - cy0)
    cx1, cy1 = min(w, cx0 + cw), min(h, cy0 + ch)

    crop = img[cy0:cy1, cx0:cx1]
    mcrop = mask[cy0:cy1, cx0:cx1]
    filled = lama(crop, mcrop)

    out = img.copy()
    soft = np.clip(mcrop, 0, 1)[..., None]
    out[cy0:cy1, cx0:cx1] = filled * soft + crop * (1 - soft)
    return out


def align_o(O, R, mask, max_side=1024):
    """Warp O into R's frame. ECC runs on reduced copies, then the affine
    matrix is scaled up, so a 4320x6480 original costs one resample only."""
    hR, wR = R.shape[:2]
    f = min(1.0, max_side / float(max(hR, wR)))
    if f < 1.0:
        R_s = cv2.resize(R, (max(8, int(wR * f)), max(8, int(hR * f))), interpolation=cv2.INTER_AREA)
        M_s = cv2.resize(mask, (R_s.shape[1], R_s.shape[0]), interpolation=cv2.INTER_AREA)
    else:
        R_s, M_s = R, mask

    # O_s is ALWAYS brought to the reduced R size, so estimate_align() sees a
    # 1:1 frame pair and returns a matrix that maps R_s -> O_s (no internal
    # scale factor).  The remaining O/R scale has to be put back by hand:
    #   p_O = (O.w / R.w) * p_Os,   p_Rs = f * p_R
    #   =>  p_O = (O.w / R.w) * Ws * p_R          (f cancels out)
    O_s = cv2.resize(O, (R_s.shape[1], R_s.shape[0]), interpolation=cv2.INTER_AREA)

    Ws, _ = C.estimate_align(O_s, R_s, M_s)
    if Ws is None:
        print("[TextRestore] ECC registration failed -> falling back to a plain rescale. "
              "Check that both images show the same shot.")
        # fall back to a plain rescale of the whole original
        O_rs = cv2.resize(O, (wR, hR), interpolation=cv2.INTER_AREA)
        return O_rs, np.array([[wR / O.shape[1], 0, 0], [0, hR / O.shape[0], 0]], np.float32)

    sx = O.shape[1] / float(wR)
    sy = O.shape[0] / float(hR)
    S = np.array([[sx, 0, 0], [0, sy, 0], [0, 0, 1]], np.float32)
    W = (S @ np.vstack([Ws, [0, 0, 1]]).astype(np.float32))[:2]
    O_al = C.warp_into(O, (hR, wR), W, downscale=max(1.0, sx))
    return O_al, W


# --------------------------------------------------------------------------
class TextRestore:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "original": ("IMAGE",),
                "redrawn": ("IMAGE",),
                "mask": ("MASK",),
                "lama_model": (list_lama_models(),),
                "mask_expand": ("INT", {"default": 4, "min": 0, "max": 128, "step": 1}),
                "mask_feather": ("INT", {"default": 2, "min": 0, "max": 64, "step": 1}),
                "relight": (["tone", "exact", "ratio", "global", "off"], {"default": "tone"}),
                "color_strength": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.05}),
                "alpha_gain": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "align": ("BOOLEAN", {"default": True}),
                "speck_clean": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "device": (["auto", "cuda", "cpu"], {"default": "auto"}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE")
    RETURN_NAMES = ("image", "alpha", "plate")
    FUNCTION = "run"
    CATEGORY = "TextRestore"

    def run(self, original, redrawn, mask, lama_model, mask_expand, mask_feather,
            relight, color_strength, alpha_gain=0.0, align=True, speck_clean=False, device="auto"):
        dev = "cuda" if (device == "auto" and torch.cuda.is_available()) else \
              ("cpu" if device == "auto" else device)
        lama = get_lama(lama_model, dev)

        outs, alphas, plates = [], [], []
        n = max(original.shape[0], redrawn.shape[0], mask.shape[0])
        for i in range(n):
            O = original[min(i, original.shape[0] - 1)][..., :3].cpu().numpy().astype(np.float32)
            R = redrawn[min(i, redrawn.shape[0] - 1)][..., :3].cpu().numpy().astype(np.float32)
            M = mask[min(i, mask.shape[0] - 1)].cpu().numpy().astype(np.float32)

            if M.shape[:2] != R.shape[:2]:
                M = cv2.resize(M, (R.shape[1], R.shape[0]), interpolation=cv2.INTER_LINEAR)

            cov = float((M > 0.5).mean())
            if cov < 1e-4:
                print("[TextRestore] mask is empty -> returning the redrawn image unchanged")
                outs.append(torch.from_numpy(R))
                alphas.append(torch.zeros(R.shape[:2]))
                plates.append(torch.from_numpy(R))
                continue
            if cov > 0.60:
                print(f"[TextRestore] mask covers {cov:.0%} of the frame; the output will be "
                      "dominated by the plate. Shrink the mask to the printed area.")

            _o = cv2.resize(O, (512, 512), interpolation=cv2.INTER_AREA)
            _r = cv2.resize(R, (512, 512), interpolation=cv2.INTER_AREA)
            _m = cv2.resize(M, (512, 512), interpolation=cv2.INTER_AREA) > 0.3
            if _m.sum() > 64 and float(np.abs(_o - _r)[_m].mean()) < 2.0 / 255.0:
                print("[TextRestore] original and redrawn look identical inside the mask - "
                      "check the wiring (the node pastes the ORIGINAL's print onto the REDRAWN image)")

            if mask_expand > 0:
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * mask_expand + 1,) * 2)
                M = cv2.dilate(M, k)
            if mask_feather > 0:
                M = cv2.GaussianBlur(M, (0, 0), max(0.5, mask_feather * 0.5))
            M = np.clip(M, 0, 1)

            O_al = align_o(O, R, M)[0] if align else cv2.resize(O, (R.shape[1], R.shape[0]),
                                                              interpolation=cv2.INTER_AREA)

            B_R = plate_roi(R, M, lama)
            B_O = plate_roi(O_al, M, lama)

            Ol, BOl, BRl = C.srgb_to_linear(O_al), C.srgb_to_linear(B_O), C.srgb_to_linear(B_R)
            if relight == "tone":
                luts = C.fit_tone(BOl, BRl, M)
                Ol = C.apply_tone(Ol, luts)
                BOl = C.apply_tone(BOl, luts)
            a, F = C.extract_layer(Ol, BOl, M, alpha_gain=alpha_gain)
            if speck_clean:
                a = C.filter_specks(a)

            K = gain = None
            if relight == "exact":
                K = C.attenuate_chroma(C.ratio_exact(BRl, BOl), color_strength)
            elif relight == "ratio":
                K = C.attenuate_chroma(
                    C.ratio_map(BRl, BOl, M, sigma=max(6.0, a.shape[0] * 0.01)), color_strength)
            elif relight == "global":
                gain = C.global_gain(BRl, BOl, C.ring_of(M, 64))

            out = np.clip(C.linear_to_srgb(C.composite(BRl, F, a, K=K, gain=gain)), 0, 1)
            # guarantee: outside the mask the redrawn image is untouched
            keep = (M <= 1e-4)[..., None]
            out = np.where(keep, R, out)

            outs.append(torch.from_numpy(out))
            alphas.append(torch.from_numpy(a))
            plates.append(torch.from_numpy(B_R))

        return (torch.stack(outs), torch.stack(alphas), torch.stack(plates))


NODE_CLASS_MAPPINGS = {"TextRestore": TextRestore}
NODE_DISPLAY_NAME_MAPPINGS = {"TextRestore": "Text Restore"}
