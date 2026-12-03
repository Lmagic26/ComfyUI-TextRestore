"""Core image algorithms for the text-restore ComfyUI node pack.

Pure numpy + opencv.  No comfy imports, no model downloads, no globals.
All colour mixing happens in LINEAR light; sRGB is only the container format.

Notation
--------
O   original image            (has the correct text, may be dirty/noisy)
R   redrawn image              (text is garbled, plate is clean)
M   user mask, 0..1, painted on R, roughly covers the text block
B_O plate of O               (text removed)
B_R plate of R               (garble removed)
F   unmixed text layer colour (premultiply by alpha before warping)
a   text alpha 0..1
K   per-pixel illumination ratio L_R / L_O
"""

import numpy as np
import cv2

EPS = 1e-6


# --------------------------------------------------------------------------
# colour space
# --------------------------------------------------------------------------
def srgb_to_linear(x):
    x = np.asarray(x, np.float32)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(x):
    x = np.clip(np.asarray(x, np.float32), 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055).astype(np.float32)


def luma(a):
    return (a[..., 0] * 0.2126 + a[..., 1] * 0.7152 + a[..., 2] * 0.0722).astype(np.float32)


# --------------------------------------------------------------------------
# guided filter (He et al.) -- avoids a hard dependency on opencv-contrib
# --------------------------------------------------------------------------
def guided_filter(I, p, radius=4, eps=1e-3):
    k = (2 * radius + 1, 2 * radius + 1)
    I = np.asarray(I, np.float32)
    p = np.asarray(p, np.float32)
    mI = cv2.boxFilter(I, -1, k)
    mp = cv2.boxFilter(p, -1, k)
    cI = cv2.boxFilter(I * I, -1, k)
    cIp = cv2.boxFilter(I * p, -1, k)
    varI = cI - mI * mI
    covIp = cIp - mI * mp
    a = covIp / (varI + eps)
    b = mp - a * mI
    return cv2.boxFilter(a, -1, k) * I + cv2.boxFilter(b, -1, k)


# --------------------------------------------------------------------------
# registration: warp O into R's canvas
# --------------------------------------------------------------------------
def _grad8(img_f):
    g = cv2.GaussianBlur(img_f, (0, 0), 1.2)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def estimate_align(O, R, exclude, motion=cv2.MOTION_AFFINE, iters=500):
    """Return a 2x3 affine mapping R pixel coords -> O pixel coords.

    Exhaustive check showed ECC works far better on normalised luma than on
    gradient magnitude, and that the masked (garbled) region must simply be
    *excluded* rather than rolled into a ring.  AFFINE is required: a redraw
    routinely shifts scale by several percent, which EUCLIDEAN cannot express.
    """
    O_rs = cv2.resize(O, (R.shape[1], R.shape[0]), interpolation=cv2.INTER_AREA)

    def prep(img):
        g = luma(img)
        return (g - g.mean()) / (g.std() + EPS)

    tpl = prep(R).astype(np.float32)
    inp = prep(O_rs).astype(np.float32)
    mask = ((exclude < 0.5).astype(np.uint8)) * 255

    W = np.array([[1, 0, 0], [0, 1, 0]], np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, 1e-8)
    try:
        cc, W_rs = cv2.findTransformECC(tpl, inp, W, motion, crit, mask, 5)
    except cv2.error:
        return None, 0.0

    A = W_rs[:, :2]
    sx, sy = A[0, 0], A[1, 1]
    shear = max(abs(A[0, 1]), abs(A[1, 0]))
    det = abs(np.linalg.det(A))
    if not (0.35 < sx < 3.0 and 0.35 < sy < 3.0) or det < 0.2 or shear > 0.25:
        return None, 0.0

    fx = O.shape[1] / float(R.shape[1])
    fy = O.shape[0] / float(R.shape[0])
    S = np.array([[fx, 0, 0], [0, fy, 0], [0, 0, 1]], np.float32)
    W3 = np.vstack([W_rs, [0, 0, 1]]).astype(np.float32)
    return (S @ W3)[:2], (fx + fy) * 0.5


def warp_into(O, R_shape, W, downscale=1.0):
    """Sample O into R's canvas using W (R coords -> O coords)."""
    pre = 0.55 * max(0.0, downscale - 1.0) + 0.15
    src = cv2.GaussianBlur(O, (0, 0), pre)
    out = cv2.warpAffine(
        src, W, (R_shape[1], R_shape[0]),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return out


# --------------------------------------------------------------------------
# plates
# --------------------------------------------------------------------------
def plate_placeholder(img, mask, radius=7, smooth=13.0):
    """STAND-IN for LaMa inside the prototype only.

    Production uses the LaMa node; this keeps the prototype dependency-free.
    """
    m8 = (mask > 0.35).astype(np.uint8) * 255
    u8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    fill = cv2.inpaint(u8, m8, radius, cv2.INPAINT_NS).astype(np.float32) / 255.0
    soft = cv2.GaussianBlur(fill, (0, 0), smooth)
    core = cv2.erode(m8, np.ones((5, 5), np.uint8))
    w = cv2.GaussianBlur((core > 0).astype(np.float32), (0, 0), 3.0)
    w = np.clip(w, 0, 1)[..., None]
    out = fill * (1 - w) + soft * w
    return out


def plate_nc(img, mask, scales=(64.0, 24.0, 8.0), grain=True, ring_radius=60):
    """Normalised-convolution plate: coarse-to-fine fill from real neighbours.

    Better stand-in for LaMa on large smooth regions than cv2.inpaint, which
    streaks badly when the hole is wider than a few pixels.
    """
    m_keep = (1.0 - np.clip(mask, 0, 1)).astype(np.float32)
    est = None
    for s in scales:
        num = cv2.GaussianBlur(img * m_keep[..., None], (0, 0), s)
        den = cv2.GaussianBlur(m_keep, (0, 0), s)
        L = num / np.maximum(den, 1e-4)[..., None]
        conf = np.clip(den * 6.0, 0, 1)[..., None]  # trust local mean only where we have support
        est = L if est is None else (conf * L + (1 - conf) * est)

    # deep inside the hole the smallest scale had no support -> est is the
    # coarse estimate, already blended in above.
    out = img * (1 - np.clip(mask, 0, 1)[..., None]) + est * np.clip(mask, 0, 1)[..., None]

    if grain:
        ring = ring_of(mask, ring_radius) * (1 - np.clip(mask, 0, 1))
        if ring.sum() > 64:
            hf = img - cv2.GaussianBlur(img, (0, 0), 2.0)
            sigma = float(np.std(hf[ring > 0.5]))
            n = (cv2.randn(np.zeros_like(img[..., 0]), 0, sigma)[..., None]
                 * np.ones(3, np.float32))
            out = out + n * np.clip(mask, 0, 1)[..., None] * 0.8
    return np.clip(out, 0, 1)


# --------------------------------------------------------------------------
# text layer
# --------------------------------------------------------------------------
def ring_of(mask, radius):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    d = cv2.dilate(mask, k)
    r = np.clip(d - mask, 0, 1)
    return r


def estimate_noise(x, sel):
    v = x[sel > 0.5]
    if v.size < 32:
        return 1e-3
    med = np.median(v)
    return float(np.median(np.abs(v - med)) * 1.4826)


def extract_layer(O_lin, B_O_lin, mask, noise_amp=None, guide_radius=2, gf_eps=1e-4,
                  per_component=True, alpha_gain=0.0):
    """Solve  O = F*a + B_O*(1-a)  for the text layer.

    Returns (alpha, P) where P is the PREMULTIPLIED text colour
    (P = B_O*a + residual).  Never return F and multiply by a afterwards:
    at low alpha F = B_O + D/a explodes and the round trip loses precision.

    per_component: a low-contrast graphic (a green leaf, a pale logo) sitting
    inside the same mask as high-contrast text must not be normalised against
    that text -- it would come back at half opacity and its colour would be
    diluted by the plate.  Every connected blob therefore gets its own tau.
    """
    D = O_lin - B_O_lin
    amp = np.abs(D).max(axis=2)
    ring = ring_of(mask, 60)

    if noise_amp is None:
        noise_amp = estimate_noise(amp, ring * (1 - mask))

    inside = amp[mask > 0.35]
    tau = float(np.percentile(inside, 95)) if inside.size > 64 else 0.2
    tau = max(tau, 6.0 * noise_amp, 0.02)

    if per_component:
        m8 = (mask > 0.35).astype(np.uint8)
        n, lab, _st, _cent = cv2.connectedComponentsWithStats(m8, 8)
        tau_map = np.full(amp.shape, tau, np.float32)
        for i in range(1, n):
            sel = lab == i
            v = amp[sel]
            if v.size >= 24:
                t_i = max(float(np.percentile(v, 92)), 4.0 * noise_amp, 0.02)
                # never normalise a blob more than 3x below the global scale,
                # otherwise faint print would be lifted to the same density
                # as solid print
                tau_map[sel] = np.clip(t_i, 0.35 * tau, tau)
        a = np.clip(amp / np.maximum(tau_map, 1e-4), 0.0, 1.0)
    else:
        a = np.clip(amp / tau, 0.0, 1.0)

    # hard gate: anything below the local noise floor is dirt, not ink
    a = np.where(amp > 2.0 * noise_amp, a, 0.0)
    a = guided_filter(luma(O_lin), a, radius=guide_radius, eps=gf_eps)
    a = np.clip(a, 0.0, 1.0) * np.clip(mask, 0, 1)
    if alpha_gain > 0:
        a = solidify_alpha(a, alpha_gain)

    # edge-preserving denoise of the residual only: keeps glyph edges,
    # kills sensor / jpeg speckle that would otherwise be pasted back
    s = 3.0 * max(noise_amp, 1e-4)
    D_s = cv2.bilateralFilter(D.astype(np.float32), 5, s, 3.0)

    F = B_O_lin + D_s / np.clip(a, 0.05, 1.0)[..., None]
    return a, np.clip(F, 0.0, 4.0).astype(np.float32)


def solidify_alpha(a, gain=0.4):
    """Bend alpha toward 0/1 so a solid patch is replaced instead of blended.

    A half-transparent composite of a coloured logo dilute its saturation by
    blending it with the plate.  gain=0 leaves alpha untouched; gain=1 is a
    hard threshold (crisp, but the edge stops being feathered).
    """
    g = float(np.clip(gain, 0.0, 1.0))
    p = 1.0 / (1.0 + 2.0 * g)
    t = 0.20 * g
    out = (np.power(np.clip(a, 0, 1), p) - t) / max(1.0 - t, 1e-3)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


# --------------------------------------------------------------------------
# illumination transfer
# --------------------------------------------------------------------------
def filter_specks(a, thr=0.35, abs_min=4, size_frac=0.007, max_side=10, fill_min=0.5):
    """Drop dust grains from alpha without eating glyph strokes.

    Dust, sensor speckle and jpeg mosquito noise survive the guided filter as
    *small, compact, solid* blobs.  Glyph fragments -- including (tm), dots,
    commas and thin strokes -- are either elongated or sparse inside their
    bounding box.  A component is therefore removed only when it is tiny AND
    short in both directions AND solid; size_frac links the absolute limit to
    the frame so the same rule works at 1024 or 4320.
    """
    m = (a > thr).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 2:
        return a
    side = max(int(max_side), int(round(size_frac * min(a.shape[:2]))))
    keep = np.ones(n, np.uint8)
    keep[0] = 0
    for i in range(1, n):
        x, y, w, h, ar = st[i]
        if ar < abs_min:
            keep[i] = 0
        elif max(w, h) <= side and (ar / float(max(w * h, 1))) >= fill_min:
            keep[i] = 0
    return (a * keep[lab]).astype(np.float32)


def ratio_map(B_R_lin, B_O_lin, mask, sigma=12.0, lo=0.55, hi=1.8):
    """K = L_R / L_O, low-passed, evaluated on the plate (no text)."""
    m = np.clip(mask, 0, 1)[..., None]
    # inpaint-ish: use the plate itself, blur to kill texture, masked mean
    lb = cv2.GaussianBlur(B_R_lin * m, (0, 0), sigma)
    lo_ = cv2.GaussianBlur(B_O_lin * m, (0, 0), sigma)
    w = cv2.GaussianBlur(m, (0, 0), sigma)
    L_R = lb / np.maximum(w, 1e-3)[..., None]
    L_O = lo_ / np.maximum(w, 1e-3)[..., None]
    K = (L_R + 1e-4) / (L_O + 1e-4)
    return np.clip(K, lo, hi).astype(np.float32)


def ratio_exact(B_R_lin, B_O_lin, lo=0.4, hi=2.5):
    """Per-pixel plate ratio K = B_R / B_O.

    Because both plates are already text-free, K*B_O == B_R exactly, so the
    composite  B_R*(1-a) + K*F*a  stays continuous where a -> 0.  A smoothed
    ratio (ratio_map) does not have that property and leaves a halo of
    a*(K*B_O - B_R) around every glyph.
    """
    K = (B_R_lin + 1e-4) / (B_O_lin + 1e-4)
    return np.clip(K, lo, hi).astype(np.float32)


def attenuate_chroma(K, strength):
    """Keep the luminance part of K, pull the per-channel tilt back toward 1.

    Two images that share a scene often do not share a white balance; pushing
    a full chromatic ratio onto near-white print turns it green.  User knob.
    """
    kl = luma(K)[..., None]
    kc = 1.0 + float(strength) * (K / np.maximum(kl, 1e-3) - 1.0)
    return (kl * kc).astype(np.float32)


def global_gain(B_R_lin, B_O_lin, ring):
    sel = ring > 0.5
    g = []
    for c in range(3):
        o = B_O_lin[..., c][sel]
        r = B_R_lin[..., c][sel]
        g.append(float(np.median(r)) / max(float(np.median(o)), 1e-4))
    return np.array(g, np.float32)


# --------------------------------------------------------------------------
# composite
# --------------------------------------------------------------------------
def composite(B_R_lin, F, a, K=None, gain=None):
    """out = B_R*(1-a) + a*K*F.  F may be noisy where a is tiny; the
    multiplication by a is what keeps that noise out of the result, so
    never reorder this into F*a with a clamped away."""
    Fq = F
    if K is not None:
        Fq = Fq * K
    if gain is not None:
        Fq = Fq * gain[None, None, :]
    aa = a[..., None]
    return np.clip(B_R_lin * (1 - aa) + Fq * aa, 0.0, 1.0)


# --------------------------------------------------------------------------
# tone transfer
# --------------------------------------------------------------------------
def _fit_one(x, y, nb=48):
    edges = np.linspace(0.0, 1.0, nb + 1)
    idx = np.clip(np.digitize(x, edges) - 1, 0, nb - 1)
    xs, ys = [], []
    for k in range(nb):
        sel = idx == k
        if sel.sum() > 50:
            xs.append(0.5 * (edges[k] + edges[k + 1]))
            ys.append(float(np.median(y[sel])))
    if len(xs) < 4:
        return None
    xs = np.asarray(xs, np.float32)
    ys = np.maximum.accumulate(np.asarray(ys, np.float32))
    return xs, ys


def fit_tone(B_O_lin, B_R_lin, mask, nb=48):
    """Fit the plate-to-plate tone curve O -> R, per channel.

    Use this instead of a ratio when the redrawn image is a *colour grade*
    (de-fog / contrast / black point) rather than a change of light: a ratio
    learned on the dark plate and applied to near-white ink darkens it.
    """
    sel = mask < 0.05
    return [_fit_one(B_O_lin[..., c][sel].ravel(), B_R_lin[..., c][sel].ravel(), nb)
            for c in range(3)]


def apply_tone(img_lin, luts):
    out = img_lin.copy()
    for c, lut in enumerate(luts):
        if lut is None:
            continue
        xs, ys = lut
        v = img_lin[..., c]
        f = np.interp(v, xs, ys)
        sl = (ys[1] - ys[0]) / max(xs[1] - xs[0], 1e-4)
        sh = (ys[-1] - ys[-2]) / max(xs[-1] - xs[-2], 1e-4)
        f = np.where(v < xs[0], ys[0] + sl * (v - xs[0]), f)
        f = np.where(v > xs[-1], ys[-1] + sh * (v - xs[-1]), f)
        out[..., c] = f
    return np.clip(out, 0.0, 1.0)
