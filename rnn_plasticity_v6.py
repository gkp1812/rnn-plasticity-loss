#!/usr/bin/env python3
"""
rnn_plasticity_v6.py  --  Loss of plasticity in recurrent networks, revision experiments.

New in v6 (the v5 MNIST / Fashion-MNIST results are kept and reused):
  * real sequence data with a natural shift between tasks
      speech : Google Speech Commands v2, 40 log-mel bands x 51 frames; each task is a
               5-way word classification problem with 5 words drawn from the 35
      text   : byte-level next-character prediction on Wikipedia text; each task is a
               new language (one language per task, 60 languages)
      har    : UCI-HAR wearable sensors, 9 channels x 128 steps; each task is a new
               person (30 subjects), 6 activities, train/test split inside each
               activity bout with a gap so that overlapping windows never cross the split
  * a proposed remedy, saturation-guided gate re-initialisation (sgr), with its
    controls: random row re-initialisation with matched counts (rrr), ReDo (redo),
    continual backpropagation (cbp), weight-norm projection (normproj), L2-Init
    (l2init_all) and Shrink & Perturb (snp)
  * LSTM ablation: the activation on the candidate only (lstm-cand), on the cell
    output only (lstm-out) or on both (lstm)
  * several seeds trained at once (the weights of S seeds are stacked and trained with
    batched matrix products; every seed keeps its own data, initialisation, gradient
    clipping and optimiser state, so the seeds are independent runs)
  * paired fresh-network references: for each seed, fresh networks are trained on the
    same tasks that the continual network sees (mode "reset")
  * gradient flow through time: |dL/dh_t| for every step t, logged at fixed tasks
  * saturation measured on the new task's data before training on it (pre_*)

Usage on Kaggle
  data (CPU notebook, Internet ON):  python rnn_plasticity_v6.py --prepare --out v6data
  code check (CPU or GPU):           python rnn_plasticity_v6.py --smoke --parallel 2
  GPU session A:  python rnn_plasticity_v6.py --num_shards 8 --parallel 4 --shard 0 --hours 11.3
  GPU session B:  python rnn_plasticity_v6.py --num_shards 8 --parallel 4 --shard 4 --hours 11.3
A session stops by itself after --hours and writes plasticity_v6_shards{a}-{b}of{n}.zip.
"""
import argparse
import csv
import glob
import hashlib
import io
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
import zipfile

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None
    nn = None
    F = None

VERSION = "v6-2026-12-08"
ALL_ACTS = ["tanh", "relu", "leaky_relu", "elu", "silu", "gelu"]
GROUPS = {"rnn": ["h"], "lstm": ["i", "f", "g", "o"], "gru": ["r", "z", "n"]}
GATE_IDX = {"rnn": [], "lstm": [0, 1, 3], "gru": [0, 1]}
CAND_IDX = {"rnn": 0, "lstm": 2, "gru": 2}
METHODS = ["none", "l2init_all", "snp", "normproj", "redo", "cbp", "rrr", "sgr"]
BENCH_DATASET = {"perm": "mnist", "rand": "mnist", "speech": "speech", "text": "text", "har": "har"}


def base_of(arch):
    return arch.split("-")[0]


# --------------------------------------------------------------------------
# activations and their derivatives
# --------------------------------------------------------------------------
def act_fn(name, x):
    if name == "tanh":
        return torch.tanh(x)
    if name == "relu":
        return F.relu(x)
    if name == "leaky_relu":
        return F.leaky_relu(x, 0.01)
    if name == "elu":
        return F.elu(x)
    if name == "silu":
        return F.silu(x)
    if name == "gelu":
        return F.gelu(x)
    raise ValueError("unknown activation " + name)


def act_deriv(name, x):
    """Analytic derivative phi'(x); diagnostics only."""
    if name == "tanh":
        return 1.0 - torch.tanh(x) ** 2
    if name == "relu":
        return (x > 0).to(x.dtype)
    if name == "leaky_relu":
        return torch.where(x > 0, torch.ones_like(x), torch.full_like(x, 0.01))
    if name == "elu":
        return torch.where(x > 0, torch.ones_like(x), torch.exp(torch.clamp(x, max=0.0)))
    if name == "silu":
        s = torch.sigmoid(x)
        return s + x * s * (1.0 - s)
    if name == "gelu":
        cdf = 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))
        pdf = torch.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)
        return cdf + x * pdf
    raise ValueError("unknown activation " + name)


# --------------------------------------------------------------------------
# stacked (multi-seed) models
# --------------------------------------------------------------------------
def _unif(shape, bound, g):
    return (torch.rand(shape, generator=g) * 2.0 - 1.0) * bound


def _orth(n, g):
    a = torch.randn(n, n, generator=g)
    q, r = torch.linalg.qr(a)
    return q * torch.sign(torch.diagonal(r)).unsqueeze(0)


if torch is not None:

    class VNet(nn.Module):
        """S independent single-layer RNN / LSTM / GRU networks (or MLPs) with stacked weights.
        Layout: Wx (S, n_in, G*H), Wh (S, H, G*H); block k of the columns is group k.
        LSTM: c = f*c + i*phi_c(g),  h = o*phi_o(c)   (lstm: phi_c = phi_o = act;
              lstm-cand: phi_c = act, phi_o = tanh;  lstm-out: phi_c = tanh, phi_o = act)
        GRU : n = phi(Wx x + r*(Uh h + b)),  h = (1-z)*n + z*h.   RNN: h = phi(Wx x + Wh h).
        Initialisation as in v5: Xavier-uniform input weights, orthogonal recurrent blocks,
        zero biases, LSTM forget-gate bias 1, PyTorch default for the output layer."""

        def __init__(self, arch, act, init_seeds, n_in, n_out, hid=128, vocab=0, emb=64,
                     seq_out=False, mlp_in=0, mlp_hid=256, mlp_depth=3):
            super().__init__()
            self.arch, self.base, self.act = arch, base_of(arch), act
            self.S, self.H, self.vocab, self.seq_out = len(init_seeds), hid, vocab, seq_out
            self.track = False          # collect mean |h| per unit during training (CBP)
            self.track_sum = None
            self.track_n = 0
            S = self.S
            gens = [torch.Generator().manual_seed(int(s)) for s in init_seeds]
            if self.base == "lstm":
                v = arch.split("-")[1] if "-" in arch else "both"
                self.act_c = act if v in ("both", "cand") else "tanh"
                self.act_o = act if v in ("both", "out") else "tanh"
            else:
                self.act_c, self.act_o = act, None
            if self.base == "mlp":
                dims = [mlp_in] + [mlp_hid] * mlp_depth
                self.Ws, self.bs = nn.ParameterList(), nn.ParameterList()
                for i in range(mlp_depth):
                    bnd = 1.0 / math.sqrt(dims[i])
                    W, b = [], []
                    for g in gens:
                        W.append(_unif((dims[i], dims[i + 1]), bnd, g))
                        b.append(_unif((dims[i + 1],), bnd, g))
                    self.Ws.append(nn.Parameter(torch.stack(W)))
                    self.bs.append(nn.Parameter(torch.stack(b)))
                h_out = mlp_hid
            else:
                G = len(GROUPS[self.base])
                self.G = G
                nin = emb if vocab else n_in
                self.n_in_eff = nin
                self.bx_bound = math.sqrt(6.0 / (nin + G * hid))
                E, Wx, Wh = [], [], []
                for g in gens:
                    if vocab:
                        E.append(torch.randn(vocab, emb, generator=g))
                    Wx.append(_unif((nin, G * hid), self.bx_bound, g))
                    Wh.append(torch.cat([_orth(hid, g).t() for _ in range(G)], dim=1))
                if vocab:
                    self.E = nn.Parameter(torch.stack(E))
                self.Wx = nn.Parameter(torch.stack(Wx))
                self.Wh = nn.Parameter(torch.stack(Wh))
                bx = torch.zeros(S, G * hid)
                if self.base == "lstm":
                    bx[:, hid:2 * hid] = 1.0  # forget-gate bias 1 (chunk order i, f, g, o)
                self.bx = nn.Parameter(bx)
                self.register_buffer("bx0", bx.clone())
                if self.base == "gru":
                    self.bh = nn.Parameter(torch.zeros(S, G * hid))
                else:
                    self.bh = None
                h_out = hid
            bnd = 1.0 / math.sqrt(h_out)
            Wo, bo = [], []
            for g in gens:
                Wo.append(_unif((h_out, n_out), bnd, g))
                bo.append(_unif((n_out,), bnd, g))
            self.Wo = nn.Parameter(torch.stack(Wo))
            self.bo = nn.Parameter(torch.stack(bo))

        def weight_params(self):
            if self.base == "mlp":
                return list(self.Ws) + [self.Wo]
            return [self.Wx, self.Wh, self.Wo]

        def forward(self, x, probe=None, keep_h=False):
            S, H = self.S, self.H
            if self.base == "mlp":
                h = x.reshape(S, x.shape[1], -1)
                ds, as_ = [], []
                for W, b in zip(self.Ws, self.bs):
                    pre = torch.baddbmm(b.unsqueeze(1), h, W)
                    h = act_fn(self.act, pre)
                    if probe is not None:
                        ds.append(act_deriv(self.act, pre).abs().mean(1))
                        as_.append(h.abs().mean(1))
                if probe is not None:
                    probe["d"] = torch.cat(ds, 1)
                    probe["a_list"] = as_
                    probe["g"] = probe["gm"] = probe["od"] = None
                    probe["h"] = h
                return torch.baddbmm(self.bo.unsqueeze(1), h, self.Wo), h, None
            if self.vocab:
                ar = torch.arange(S, device=x.device).view(S, 1, 1)
                x = self.E[ar, x]                       # (S, B, T, emb)
            B, T = x.shape[1], x.shape[2]
            A = torch.baddbmm(self.bx.unsqueeze(1), x.reshape(S, B * T, -1), self.Wx).view(S, B, T, -1)
            h = A.new_zeros(S, B, H)
            c = A.new_zeros(S, B, H)
            hs = [] if (self.seq_out or keep_h) else None
            d_sum = a_sum = g_sum = gm_sum = od_sum = None
            tr_sum = None
            track = self.track and self.training and probe is None and not keep_h
            for t in range(T):
                a = A[:, :, t]
                if self.bh is not None:
                    b = torch.baddbmm(self.bh.unsqueeze(1), h, self.Wh)
                else:
                    b = torch.bmm(h, self.Wh)
                gate_pre = None
                if self.base == "rnn":
                    pre = a + b
                    h = act_fn(self.act, pre)
                elif self.base == "lstm":
                    zi, zf, pre, zo = (a + b).chunk(4, dim=2)
                    gate_pre = torch.cat([zi, zf, zo], dim=2)
                    i, f, o = torch.sigmoid(zi), torch.sigmoid(zf), torch.sigmoid(zo)
                    c = f * c + i * act_fn(self.act_c, pre)
                    h = o * act_fn(self.act_o, c)
                else:
                    ar_, az, an = a.chunk(3, dim=2)
                    br, bz, bn = b.chunk(3, dim=2)
                    zr, zz = ar_ + br, az + bz
                    gate_pre = torch.cat([zr, zz], dim=2)
                    r, z = torch.sigmoid(zr), torch.sigmoid(zz)
                    pre = an + r * bn
                    h = (1.0 - z) * act_fn(self.act, pre) + z * h
                if keep_h:
                    h.retain_grad()
                if hs is not None:
                    hs.append(h)
                if track:
                    m = h.detach().abs().mean(1)
                    tr_sum = m if tr_sum is None else tr_sum + m
                if probe is not None:
                    d = act_deriv(self.act_c, pre).abs().mean(1)
                    am = h.abs().mean(1)
                    d_sum = d if d_sum is None else d_sum + d
                    a_sum = am if a_sum is None else a_sum + am
                    if gate_pre is not None:
                        s = torch.sigmoid(gate_pre)
                        gg, gm = (s * (1.0 - s)).mean(1), s.mean(1)
                        g_sum = gg if g_sum is None else g_sum + gg
                        gm_sum = gm if gm_sum is None else gm_sum + gm
                    if self.base == "lstm":
                        od = act_deriv(self.act_o, c).abs().mean(1)
                        od_sum = od if od_sum is None else od_sum + od
            if track:
                self.track_sum = tr_sum / T if self.track_sum is None else self.track_sum + tr_sum / T
                self.track_n += 1
            if probe is not None:
                probe["d"] = d_sum / T
                probe["a_list"] = [a_sum / T]
                probe["g"] = None if g_sum is None else g_sum / T
                probe["gm"] = None if gm_sum is None else gm_sum / T
                probe["od"] = None if od_sum is None else od_sum / T
                probe["h"] = h
            if self.seq_out:
                Hs = torch.stack(hs, 2)               # (S, B, T, H)
                logits = torch.baddbmm(self.bo.unsqueeze(1), Hs.reshape(S, B * T, H), self.Wo)
                return logits.view(S, B, T, -1), h, hs
            return torch.baddbmm(self.bo.unsqueeze(1), h, self.Wo), h, hs


# --------------------------------------------------------------------------
# data preparation (run once, CPU notebook with Internet ON)
# --------------------------------------------------------------------------
SC_URL = "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
SC_WORDS = ["backward", "bed", "bird", "cat", "dog", "down", "eight", "five", "follow", "forward",
            "four", "go", "happy", "house", "learn", "left", "marvin", "nine", "no", "off", "on",
            "one", "right", "seven", "sheila", "six", "stop", "three", "tree", "two", "up",
            "visual", "wow", "yes", "zero"]
HAR_URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
HAR_CH = ["body_acc_x", "body_acc_y", "body_acc_z", "body_gyro_x", "body_gyro_y", "body_gyro_z",
          "total_acc_x", "total_acc_y", "total_acc_z"]
WIKI_LANGS = ["en", "de", "fr", "es", "it", "pt", "nl", "sv", "pl", "cs", "ro", "hu", "fi", "tr",
              "vi", "id", "sw", "da", "no", "hr", "sk", "sl", "et", "lv", "lt", "eu", "ca", "gl",
              "af", "sq", "ms", "tl", "cy", "ga", "is", "az", "uz", "ru", "uk", "bg", "sr", "mk",
              "kk", "be", "mn", "el", "hy", "ka", "ar", "fa", "ur", "he", "hi", "bn", "ta", "te",
              "mr", "gu", "kn", "ml", "pa", "ne", "si", "th", "zh", "ja", "ko", "am", "my", "km"]


def _mel_filterbank(sr=16000, n_fft=512, n_mels=40, fmin=20.0, fmax=8000.0):
    def hz2mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel2hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    mels = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)
    hz = mel2hz(mels)
    bins = np.fft.rfftfreq(n_fft, 1.0 / sr)
    fb = np.zeros((n_mels, len(bins)), dtype=np.float32)
    for m in range(n_mels):
        lo, ce, hi = hz[m], hz[m + 1], hz[m + 2]
        up = (bins - lo) / (ce - lo)
        dn = (hi - bins) / (hi - ce)
        fb[m] = np.maximum(0.0, np.minimum(up, dn))
    return fb


def logmel(wave, fb, win=480, hop=320, n_fft=512):
    """1-s clip at 16 kHz -> (51, 40) log-mel (30 ms Hann window, 20 ms hop)."""
    x = np.zeros(16000, dtype=np.float32)
    w = wave[:16000]
    x[:len(w)] = w
    x = np.pad(x, (win // 2, win // 2))
    n_fr = 1 + (len(x) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n_fr)[:, None]
    frames = x[idx] * np.hanning(win).astype(np.float32)[None, :]
    spec = np.abs(np.fft.rfft(frames, n=n_fft, axis=1)) ** 2
    return np.log(spec @ fb.T + 1e-6).astype(np.float32)


def prep_speech(out, report):
    import tarfile
    import urllib.request
    from scipy.io import wavfile
    fb = _mel_filterbank()
    feats, keys, val_list, test_list, md5s = [], [], None, None, []
    t0 = time.time()
    print("[prep] downloading and streaming %s" % SC_URL, flush=True)
    with urllib.request.urlopen(SC_URL) as resp:
        with tarfile.open(fileobj=resp, mode="r|gz") as tar:
            for m in tar:
                if not m.isfile():
                    continue
                name = m.name[2:] if m.name.startswith("./") else m.name
                f = tar.extractfile(m)
                if f is None:
                    continue
                data = f.read()
                if name == "validation_list.txt":
                    val_list = set(data.decode().split())
                    continue
                if name == "testing_list.txt":
                    test_list = set(data.decode().split())
                    continue
                if not name.endswith(".wav") or name.startswith("_background_noise_"):
                    continue
                word = name.split("/")[0]
                if word not in SC_WORDS:
                    continue
                sr, w = wavfile.read(io.BytesIO(data))
                if sr != 16000:
                    continue
                w = w.astype(np.float32) / 32768.0
                feats.append(logmel(w, fb))
                keys.append(name)
                md5s.append(hashlib.md5(data).hexdigest())
                if len(keys) % 10000 == 0:
                    print("[prep]   %d clips, %.1f min" % (len(keys), (time.time() - t0) / 60), flush=True)
    if val_list is None or test_list is None:
        sys.exit("[prep] split lists missing in the Speech Commands archive")
    X = np.stack(feats)
    y = np.array([SC_WORDS.index(k.split("/")[0]) for k in keys], dtype=np.int16)
    spk = np.array([k.split("/")[1].split("_nohash_")[0] for k in keys])
    split = np.array([2 if k in test_list else (1 if k in val_list else 0) for k in keys], dtype=np.int8)
    tr = split == 0
    mu = X[tr].mean(axis=(0, 1))
    sd = X[tr].std(axis=(0, 1)) + 1e-5
    X = ((X - mu) / sd).astype(np.float16)
    m_tr = set(np.array(md5s)[tr])
    te = split == 2
    rep = {"n_clips": int(len(keys)), "n_train": int(tr.sum()), "n_val_unused": int((split == 1).sum()),
           "n_test": int(te.sum()), "frames": int(X.shape[1]), "mels": int(X.shape[2]),
           "speaker_overlap_train_test": int(len(set(spk[tr]) & set(spk[te]))),
           "dup_audio_train_test": int(sum(1 for i in np.where(te)[0] if md5s[i] in m_tr)),
           "dup_audio_within_train": int(tr.sum() - len(m_tr)),
           "min_train_per_word": int(min((y[tr] == c).sum() for c in range(35))),
           "min_test_per_word": int(min((y[te] == c).sum() for c in range(35))),
           "minutes": round((time.time() - t0) / 60, 1)}
    np.savez(os.path.join(out, "speech_commands_v2_logmel.npz"), X=X, y=y, split=split,
             words=np.array(SC_WORDS), mean=mu, std=sd)
    report["speech"] = rep
    print("[prep] speech %s" % json.dumps(rep), flush=True)


def prep_har(out, report):
    import urllib.request
    print("[prep] downloading %s" % HAR_URL, flush=True)
    raw = urllib.request.urlopen(HAR_URL).read()
    z = zipfile.ZipFile(io.BytesIO(raw))
    inner = [n for n in z.namelist() if n.endswith(".zip")]
    if inner:
        z = zipfile.ZipFile(io.BytesIO(z.read(inner[0])))
    names = z.namelist()

    def rd(suffix):
        cand = [n for n in names if n.endswith(suffix)]
        if not cand:
            sys.exit("[prep] HAR file not found: " + suffix)
        return np.loadtxt(io.BytesIO(z.read(cand[0])))
    Xs, ys, ss, sp = [], [], [], []
    for k, part in enumerate(["train", "test"]):
        ch = [rd("%s/Inertial Signals/%s_%s.txt" % (part, c, part)) for c in HAR_CH]
        Xs.append(np.stack(ch, axis=2).astype(np.float32))       # (n, 128, 9)
        ys.append(rd("%s/y_%s.txt" % (part, part)).astype(np.int64) - 1)
        ss.append(rd("%s/subject_%s.txt" % (part, part)).astype(np.int64))
        sp.append(np.full(len(ys[-1]), k))
    X, y, subj, off = np.concatenate(Xs), np.concatenate(ys), np.concatenate(ss), np.concatenate(sp)
    mu = X[off == 0].mean(axis=(0, 1))
    sd = X[off == 0].std(axis=(0, 1)) + 1e-6
    X = ((X - mu) / sd).astype(np.float32)
    # split inside every activity bout (consecutive windows of one subject and one label):
    # first 70% -> train, skip one window (50% overlap), the rest -> test
    role = np.zeros(len(y), dtype=np.int8)        # 0 train, 1 test, 2 gap (unused)
    bouts, i = 0, 0
    while i < len(y):
        j = i
        while j + 1 < len(y) and subj[j + 1] == subj[i] and y[j + 1] == y[i] and off[j + 1] == off[i]:
            j += 1
        n = j - i + 1
        n_tr = int(math.floor(0.7 * n))
        role[i:i + n_tr] = 0
        if n_tr < n:
            role[i + n_tr] = 2
        role[i + n_tr + 1:j + 1] = 1
        bouts += 1
        i = j + 1
    per = {int(s): (int(((subj == s) & (role == 0)).sum()), int(((subj == s) & (role == 1)).sum()))
           for s in np.unique(subj)}
    rep = {"n_windows": int(len(y)), "n_subjects": int(len(per)), "n_bouts": bouts,
           "min_train_per_subject": int(min(v[0] for v in per.values())),
           "min_test_per_subject": int(min(v[1] for v in per.values())),
           "n_gap_windows": int((role == 2).sum()), "per_subject_train_test": per}
    np.savez(os.path.join(out, "uci_har_inertial.npz"), X=X, y=y, subject=subj, role=role,
             official_split=off, mean=mu, std=sd)
    report["har"] = rep
    print("[prep] har %s" % json.dumps({k: v for k, v in rep.items() if k != "per_subject_train_test"}), flush=True)


def _clean_text(s):
    s = s.replace("\r", "")
    s = re.sub(r"\n\s*\n+", "\n", s)
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()


def prep_text(out, report, n_langs=60, n_train=1200000, n_test=120000, min_len=400):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    trains, tests, codes, info = [], [], [], {}
    t0 = time.time()

    def articles(code):
        """Articles of the first parquet file of the dump, in file order, row group by row group."""
        files = sorted(fs.ls("datasets/wikimedia/wikipedia/20231101." + code, detail=False))
        files = [f for f in files if f.endswith(".parquet")]
        pf = pq.ParquetFile(fs.open(files[0]))
        for rg in range(pf.metadata.num_row_groups):
            for x in pf.read_row_group(rg, columns=["text"])["text"]:
                yield x.as_py()

    for code in WIKI_LANGS:
        if len(codes) >= n_langs:
            break
        try:
            tr, te, n_tr, n_te, n_art_tr, n_art_te = [], [], 0, 0, 0, 0
            for text in articles(code):
                s = _clean_text(text)
                if len(s) < min_len:
                    continue
                b = (s + "\n").encode("utf-8")
                k_art = n_art_tr + n_art_te            # every 10th article goes to the test text
                if (k_art % 10 == 9 or n_tr >= n_train) and n_te < n_test:
                    te.append(b[:20000])                # at most 20 kB per test article
                    n_te += len(te[-1])
                    n_art_te += 1
                elif n_tr < n_train:
                    tr.append(b)
                    n_tr += len(b)
                    n_art_tr += 1
                if n_tr >= n_train and n_te >= n_test:
                    break
            if n_te < n_test or n_tr < n_train:
                print("[prep] text %s: not enough text (%d/%d bytes), skipped" % (code, n_tr, n_te), flush=True)
                continue
            trains.append(np.frombuffer(b"".join(tr)[:n_train], dtype=np.uint8))
            tests.append(np.frombuffer(b"".join(te)[:n_test], dtype=np.uint8))
            codes.append(code)
            info[code] = {"train_articles": n_art_tr, "test_articles": n_art_te}
            print("[prep] text %-3s ok (%d+%d articles), %.1f min" % (code, n_art_tr, n_art_te,
                                                                     (time.time() - t0) / 60), flush=True)
        except Exception as e:
            print("[prep] text %s failed: %s" % (code, str(e)[:200]), flush=True)
    if len(codes) < 20:
        sys.exit("[prep] too few languages downloaded (%d)" % len(codes))
    np.savez(os.path.join(out, "wiki_bytes.npz"), train=np.stack(trains), test=np.stack(tests),
             langs=np.array(codes))
    report["text"] = {"n_langs": len(codes), "langs": codes, "train_bytes": n_train, "test_bytes": n_test,
                      "articles": info, "source": "wikimedia/wikipedia 20231101, first parquet file of each language, articles in file order",
                      "minutes": round((time.time() - t0) / 60, 1)}


def prepare(args):
    os.makedirs(args.out, exist_ok=True)
    rp = os.path.join(args.out, "prep_report.json")
    report = json.load(open(rp)) if os.path.exists(rp) else {}
    for what in args.prep_only.split(","):
        if what == "har":
            prep_har(args.out, report)
        elif what == "speech":
            prep_speech(args.out, report)
        elif what == "text":
            prep_text(args.out, report, n_langs=args.n_langs)
        report["version"] = VERSION
        with open(rp, "w") as f:
            json.dump(report, f, indent=1)
    print("[prep] done -> %s" % os.listdir(args.out), flush=True)


# --------------------------------------------------------------------------
# data loading for training
# --------------------------------------------------------------------------
MNIST_STATS = {"mnist": ("MNIST", 0.1307, 0.3081), "fashion": ("FashionMNIST", 0.2860, 0.3530)}


def find_file(name, args):
    pats = [os.path.join(args.data_dir, name)] if args.data_dir else []
    pats += [os.path.join("/kaggle/input", "**", name), os.path.join(".", "**", name)]
    for p in pats:
        hits = sorted(glob.glob(p, recursive=True))
        if hits:
            return hits[0]
    sys.exit("Data file %s not found. Attach the output of the data-preparation notebook "
             "(python rnn_plasticity_v6.py --prepare) as an input, or pass --data_dir." % name)


def load_dataset_dev(name, args, dev):
    """Returns a dict of tensors on dev."""
    if args.smoke:
        g = torch.Generator().manual_seed(7)
        if name == "mnist":
            X = torch.randn(1500, 784, generator=g)
            return {"X": X.to(dev), "y": torch.randint(0, 10, (1500,), generator=g).to(dev),
                    "Xte": torch.randn(300, 784, generator=g).to(dev),
                    "yte": torch.randint(0, 10, (300,), generator=g).to(dev)}
        if name == "speech":
            n = 35 * 30
            X = torch.randn(n, 51, 40, generator=g).half()
            y = torch.arange(35).repeat(30)
            split = torch.tensor(([0] * 20 + [2] * 10) * 35).view(35, 30).t().reshape(-1)
            return {"X": X.to(dev), "y": y.to(dev), "split": split.to(dev), "n_classes": 35}
        if name == "har":
            n = 30 * 40
            X = torch.randn(n, 128, 9, generator=g)
            y = torch.randint(0, 6, (n,), generator=g)
            subj = torch.arange(1, 31).repeat_interleave(40)
            role = torch.tensor([0] * 28 + [2] + [1] * 11).repeat(30)
            return {"X": X.to(dev), "y": y.to(dev), "subject": subj.to(dev), "role": role.to(dev)}
        if name == "text":
            tr = torch.randint(0, 256, (6, 20000), generator=g).to(torch.uint8)
            te = torch.randint(0, 256, (6, 4000), generator=g).to(torch.uint8)
            return {"train": tr.to(dev), "test": te.to(dev), "langs": ["l%d" % i for i in range(6)]}
    if name in MNIST_STATS:
        from torchvision import datasets
        cls = getattr(datasets, MNIST_STATS[name][0])
        tr = cls(args.data_root, train=True, download=True)
        te = cls(args.data_root, train=False, download=True)
        mean, std = MNIST_STATS[name][1:]
        X = (tr.data.reshape(-1, 784).float() / 255.0 - mean) / std
        Xte = (te.data.reshape(-1, 784).float() / 255.0 - mean) / std
        return {"X": X.to(dev), "y": tr.targets.long().to(dev),
                "Xte": Xte[:args.test_n].to(dev), "yte": te.targets.long()[:args.test_n].to(dev)}
    if name == "speech":
        z = np.load(find_file("speech_commands_v2_logmel.npz", args))
        return {"X": torch.from_numpy(z["X"]).to(dev), "y": torch.from_numpy(z["y"].astype(np.int64)).to(dev),
                "split": torch.from_numpy(z["split"].astype(np.int64)).to(dev), "n_classes": 35}
    if name == "har":
        z = np.load(find_file("uci_har_inertial.npz", args))
        return {"X": torch.from_numpy(z["X"]).to(dev), "y": torch.from_numpy(z["y"]).to(dev),
                "subject": torch.from_numpy(z["subject"]).to(dev),
                "role": torch.from_numpy(z["role"].astype(np.int64)).to(dev)}
    if name == "text":
        z = np.load(find_file("wiki_bytes.npz", args))
        return {"train": torch.from_numpy(z["train"]).to(dev), "test": torch.from_numpy(z["test"]).to(dev),
                "langs": [str(s) for s in z["langs"]]}
    raise ValueError(name)


# --------------------------------------------------------------------------
# benchmark definitions
# --------------------------------------------------------------------------
def bench_spec(bench, args, data):
    """Static properties of a benchmark: shapes, number of tasks, budget."""
    if bench in ("perm", "rand"):
        sp = {"n_in": 28, "T": 28, "n_out": 10, "mlp_in": 784, "vocab": 0, "seq_out": False}
        if bench == "perm":
            sp.update(n_tasks=args.perm_tasks, epochs=1, bs=args.bs)
        else:
            sp.update(n_tasks=args.rand_tasks, epochs=args.rand_epochs, bs=args.bs)
    elif bench == "speech":
        sp = {"n_in": 40, "T": 51, "n_out": args.sc_way, "mlp_in": 51 * 40, "vocab": 0, "seq_out": False,
              "n_tasks": args.speech_tasks, "epochs": args.sc_epochs, "bs": args.bs}
    elif bench == "har":
        n_sub = 30
        sp = {"n_in": 9, "T": 128, "n_out": 6, "mlp_in": 128 * 9, "vocab": 0, "seq_out": False,
              "n_tasks": min(args.har_tasks, n_sub), "epochs": args.har_epochs, "bs": args.har_bs}
    elif bench == "text":
        n_l = data["train"].shape[0] if data is not None else args.text_tasks
        sp = {"n_in": 0, "T": args.text_T, "n_out": 256, "mlp_in": 0, "vocab": 256, "seq_out": True,
              "n_tasks": min(args.text_tasks, n_l), "epochs": 1, "bs": args.bs}
    else:
        raise ValueError(bench)
    return sp


def ref_tasks(bench, n_tasks):
    """Tasks on which fresh networks are trained (paired references)."""
    if bench == "har":
        return list(range(n_tasks))
    first, last = {"perm": (10, 20), "rand": (10, 10), "speech": (10, 20), "text": (5, 10)}[bench]
    first, last = min(first, n_tasks), min(last, n_tasks)
    return sorted(set(range(first)) | set(range(n_tasks - last, n_tasks)))


def make_task(bench, seeds, task, data, args, dev, spec):
    """Stacked task data for S seeds: Xtr (S, n, ...), ytr (S, n), Xte, yte, and one
    CPU generator per seed for the batch order. Identical for 'cont' and 'reset' modes."""
    gens, Xtr, ytr, Xte, yte = [], [], [], [], []
    info = []
    for sd in seeds:
        if bench == "perm":                  # same task stream as v5 for the same seed
            g = torch.Generator().manual_seed(sd * 100003 + task)
            N = data["X"].shape[0]
            perm = torch.randperm(784, generator=g).to(dev)
            idx = torch.randperm(N, generator=g)[:min(args.perm_n, N)].to(dev)
            Xtr.append(data["X"][idx][:, perm].half())
            ytr.append(data["y"][idx])
            Xte.append(data["Xte"][:, perm].half())
            yte.append(data["yte"])
        elif bench == "rand":
            g0 = torch.Generator().manual_seed(sd * 7919 + 13)
            N = data["X"].shape[0]
            fix = torch.randperm(N, generator=g0)[:min(args.rand_n, N)].to(dev)
            g = torch.Generator().manual_seed(sd * 100003 + task)
            Xtr.append(data["X"][fix].half())
            ytr.append(torch.randint(0, 10, (fix.shape[0],), generator=g).to(dev))
        elif bench == "speech":
            g = torch.Generator().manual_seed(sd * 100003 + task + 17)
            words = torch.randperm(data["n_classes"], generator=g)[:args.sc_way].tolist()
            xs, ys, xt, yt = [], [], [], []
            for lab, w in enumerate(words):
                itr = torch.nonzero((data["y"] == w) & (data["split"] == 0)).flatten().cpu()
                ite = torch.nonzero((data["y"] == w) & (data["split"] == 2)).flatten().cpu()
                n_tr, n_te = min(args.sc_train, len(itr)), min(args.sc_test, len(ite))
                if n_tr < args.sc_train or n_te < args.sc_test:
                    raise RuntimeError("word %d has too few clips (%d train, %d test)" % (w, len(itr), len(ite)))
                a = itr[torch.randperm(len(itr), generator=g)[:n_tr]].to(dev)
                b = ite[torch.randperm(len(ite), generator=g)[:n_te]].to(dev)
                xs.append(data["X"][a]); ys.append(torch.full((n_tr,), lab, device=dev, dtype=torch.long))
                xt.append(data["X"][b]); yt.append(torch.full((n_te,), lab, device=dev, dtype=torch.long))
            Xtr.append(torch.cat(xs)); ytr.append(torch.cat(ys)); Xte.append(torch.cat(xt)); yte.append(torch.cat(yt))
            info.append(words)
        elif bench == "har":
            go = torch.Generator().manual_seed(sd * 31 + 7)
            subjects = (torch.randperm(30, generator=go) + 1).tolist()
            s_id = subjects[task]
            g = torch.Generator().manual_seed(sd * 100003 + task + 29)
            itr = torch.nonzero((data["subject"] == s_id) & (data["role"] == 0)).flatten().cpu()
            ite = torch.nonzero((data["subject"] == s_id) & (data["role"] == 1)).flatten().cpu()
            if len(itr) < args.har_train or len(ite) < args.har_test:
                raise RuntimeError("subject %d has too few windows" % s_id)
            a = itr[torch.randperm(len(itr), generator=g)[:args.har_train]].to(dev)
            b = ite[torch.randperm(len(ite), generator=g)[:args.har_test]].to(dev)
            Xtr.append(data["X"][a].half()); ytr.append(data["y"][a])
            Xte.append(data["X"][b].half()); yte.append(data["y"][b])
            info.append(s_id)
        elif bench == "text":
            go = torch.Generator().manual_seed(sd * 31 + 11)
            L = data["train"].shape[0]
            order = torch.randperm(L, generator=go).tolist()
            lang = order[task % L]
            g = torch.Generator().manual_seed(sd * 100003 + task + 41)
            T = spec["T"]
            buf = data["train"][lang]
            n = args.text_updates * spec["bs"]
            st = torch.randint(0, buf.shape[0] - T - 1, (n,), generator=g).to(dev)
            Xtr.append(buf[st.unsqueeze(1) + torch.arange(T + 1, device=dev).unsqueeze(0)])
            gt = torch.Generator().manual_seed(1000 + lang)
            tb = data["test"][lang]
            st2 = torch.randint(0, tb.shape[0] - T - 1, (args.text_test,), generator=gt).to(dev)
            Xte.append(tb[st2.unsqueeze(1) + torch.arange(T + 1, device=dev).unsqueeze(0)])
            info.append(data["langs"][lang])
            g = torch.Generator().manual_seed(sd * 100003 + task + 43)
        gens.append(g)
    t = {"Xtr": torch.stack(Xtr), "gens": gens, "info": info}
    t["ytr"] = torch.stack(ytr) if ytr else None
    t["Xte"] = torch.stack(Xte) if Xte else None
    t["yte"] = torch.stack(yte) if yte else None
    return t


def batch_xy(bench, Xtr, ytr, idx, spec):
    """idx (S, b) -> model input and targets."""
    S = Xtr.shape[0]
    ar = torch.arange(S, device=Xtr.device).view(S, 1)
    if bench == "text":
        w = Xtr[ar, idx].long()                     # (S, b, T+1)
        return w[:, :, :-1], w[:, :, 1:]
    x = Xtr[ar, idx].float()
    if bench in ("perm", "rand"):
        x = x.view(S, idx.shape[1], 28, 28)
    return x, ytr[ar, idx]


def per_seed_ce(logits, y):
    """Mean cross-entropy and accuracy per seed (S,)."""
    S = logits.shape[0]
    C = logits.shape[-1]
    ce = F.cross_entropy(logits.reshape(-1, C), y.reshape(-1), reduction="none").view(S, -1)
    acc = (logits.argmax(-1) == y).float().view(S, -1)
    return ce.mean(1), acc.mean(1)


# --------------------------------------------------------------------------
# diagnostics
# --------------------------------------------------------------------------
def effective_rank(h):
    try:
        h = h.float()
        if not bool(torch.isfinite(h).all()):
            return float("nan")
        s = torch.linalg.svdvals(h)
        p = s / (s.sum() + 1e-12)
        p = p[p > 0]
        return float(torch.exp(-(p * p.log()).sum()))
    except Exception:
        return float("nan")


def run_probe(model, x):
    P = {}
    was = model.training
    model.eval()
    with torch.no_grad():
        model(x, P)
    model.train(was)
    return P


def probe_metrics(model, P, prefix=""):
    """Per-seed dict of diagnostics from a probe (v5 names; prefix 'pre_' for the new-task probe)."""
    S, H = model.S, (model.H if model.base != "mlp" else None)
    d = P["d"]
    out = {"deriv_mean": d.mean(1), "unit_sat_02": (d < 0.02).float().mean(1),
           "unit_sat_10": (d < 0.10).float().mean(1)}
    scores = torch.cat([a / (a.mean(1, keepdim=True) + 1e-12) for a in P["a_list"]], 1)
    out["act_dormant"] = (scores <= 0.025).float().mean(1)
    out["act_dormant_10"] = (scores <= 0.10).float().mean(1)
    if P["g"] is not None:
        g, gm = P["g"], P["gm"]
        out["gate_deriv_mean"] = g.mean(1)
        out["gate_sat_02"] = (g < 0.02).float().mean(1)
        names = [GROUPS[model.base][k] for k in GATE_IDX[model.base]]
        for k, nm in enumerate(names):
            gk, gmk = g[:, k * H:(k + 1) * H], gm[:, k * H:(k + 1) * H]
            out["gate_sat_02_" + nm] = (gk < 0.02).float().mean(1)
            out["gate_deriv_" + nm] = gk.mean(1)
            out["gate_mean_" + nm] = gmk.mean(1)
    if P["od"] is not None:
        out["out_sat_10"] = (P["od"] < 0.10).float().mean(1)
        out["out_deriv_mean"] = P["od"].mean(1)
    res = [{} for _ in range(S)]
    for k, v in out.items():
        v = v.detach().float().cpu().tolist()
        for s in range(S):
            res[s][prefix + k] = v[s]
    if not prefix:
        wn = sum((p.detach().float() ** 2).flatten(1).sum(1) for p in model.parameters()).sqrt().cpu().tolist()
        wr = model.Wh.detach().float().flatten(1).norm(dim=1).cpu().tolist() if model.base != "mlp" else None
        hlast = P["h"]
        for s in range(S):
            res[s]["wnorm"] = wn[s]
            if wr is not None:
                res[s]["wnorm_rec"] = wr[s]
            res[s]["erank"] = effective_rank(hlast[s])
    return res


def group_grad_norms(model):
    S = model.S
    out = {}
    if model.base == "mlp":
        for i, W in enumerate(model.Ws):
            out["g0_l%d" % i] = W.grad.flatten(1).norm(dim=1)
    else:
        H = model.H
        for k, nm in enumerate(GROUPS[model.base]):
            gx = model.Wx.grad[:, :, k * H:(k + 1) * H]
            gh = model.Wh.grad[:, :, k * H:(k + 1) * H]
            out["g0_" + nm] = torch.sqrt((gx ** 2).flatten(1).sum(1) + (gh ** 2).flatten(1).sum(1))
    out["g0_out"] = model.Wo.grad.flatten(1).norm(dim=1)
    res = [{} for _ in range(S)]
    for k, v in out.items():
        v = v.float().cpu().tolist()
        for s in range(S):
            res[s][k] = v[s]
    return res


def grad_flow(model, bench, x, y):
    """Mean |dL/dh_t| over the probe batch for every step t (recurrent models only)."""
    if model.base == "mlp":
        return None
    was = model.training
    model.train()
    for p in model.parameters():
        p.grad = None
    logits, _, hs = model(x, keep_h=True)
    ce, _ = per_seed_ce(logits, y)
    ce.sum().backward()
    S = model.S
    norms = torch.stack([h.grad.norm(dim=2).mean(1) for h in hs], 1)     # (S, T)
    for p in model.parameters():
        p.grad = None
    model.train(was)
    return [[float("%.4g" % v) for v in norms[s].cpu().tolist()] for s in range(S)]


@torch.no_grad() if torch is not None else (lambda f: f)
def evaluate(model, bench, Xte, yte, bs=500):
    """Per-seed test accuracy (and bits per byte for text)."""
    was = model.training
    model.eval()
    S, n = Xte.shape[0], Xte.shape[1]
    ce_sum = torch.zeros(S, device=Xte.device)
    acc_sum = torch.zeros(S, device=Xte.device)
    for s0 in range(0, n, bs):
        idx = torch.arange(s0, min(n, s0 + bs), device=Xte.device).unsqueeze(0).expand(S, -1)
        x, y = batch_xy(bench, Xte, yte, idx, None) if bench != "text" else batch_xy("text", Xte, None, idx, None)
        logits, _, _ = model(x)
        ce, acc = per_seed_ce(logits, y)
        ce_sum += ce * idx.shape[1]
        acc_sum += acc * idx.shape[1]
    model.train(was)
    acc = (acc_sum / n).cpu().tolist()
    bpb = (ce_sum / n / math.log(2.0)).cpu().tolist() if bench == "text" else None
    return acc, bpb


# --------------------------------------------------------------------------
# remedies
# --------------------------------------------------------------------------
class L2Init:
    def __init__(self, model, lam):
        self.lam = lam
        self.items = [(p, p.detach().clone()) for p in model.parameters()]

    def penalty(self):
        return self.lam * sum(((p - p0) ** 2).sum() for p, p0 in self.items)


def _adam_zero(opt, p, s, cols=None, rows=None):
    st = opt.state.get(p)
    if not st:
        return
    for key in ("exp_avg", "exp_avg_sq"):
        if key in st:
            if cols is not None:
                st[key][s][..., cols] = 0.0
            if rows is not None:
                st[key][s][rows] = 0.0


def reinit_columns(model, opt, s, cols, g):
    """Re-initialise the incoming weights (input and recurrent column, bias) of the
    given gate/candidate rows (column indices into the G*H axis) of seed s."""
    if len(cols) == 0:
        return
    dev = model.Wx.device
    k, H = len(cols), model.H
    cols_t = torch.as_tensor(cols, device=dev, dtype=torch.long)
    with torch.no_grad():
        model.Wx[s][:, cols_t] = ((torch.rand(model.n_in_eff, k, generator=g) * 2 - 1) * model.bx_bound).to(dev)
        r = torch.randn(H, k, generator=g)
        model.Wh[s][:, cols_t] = (r / r.norm(dim=0, keepdim=True)).to(dev)
        model.bx[s][cols_t] = model.bx0[s][cols_t]
        if model.bh is not None:
            model.bh[s][cols_t] = 0.0
    for p in ([model.Wx, model.Wh] + ([model.bx] + ([model.bh] if model.bh is not None else []))):
        _adam_zero(opt, p, s, cols=cols_t)


def reset_units(model, opt, s, units, g):
    """ReDo / CBP style unit reset: incoming weights of every group re-initialised,
    outgoing weights (recurrent row and read-out row) set to zero."""
    if len(units) == 0:
        return
    H, G = model.H, model.G
    cols = [k * H + j for k in range(G) for j in units]
    reinit_columns(model, opt, s, cols, g)
    u = torch.as_tensor(units, device=model.Wx.device, dtype=torch.long)
    with torch.no_grad():
        model.Wh[s][u, :] = 0.0
        model.Wo[s][u, :] = 0.0
    _adam_zero(opt, model.Wh, s, rows=u)
    _adam_zero(opt, model.Wo, s, rows=u)


def sgr_select(model, P, args, alive):
    """Saturation-guided selection: for every seed and every group (gate or candidate),
    the units whose mean derivative on the new task's data is below the threshold,
    lowest first, at most sgr_cap * H per group."""
    H, base = model.H, model.base
    cap = int(math.floor(args.sgr_cap * H))
    sel = []
    for s in range(model.S):
        per = {}
        if alive[s]:
            groups = [(CAND_IDX[base], P["d"][s], args.sgr_tau_c)]
            for gi, k in enumerate(GATE_IDX[base]):
                groups.append((k, P["g"][s, gi * H:(gi + 1) * H], args.sgr_tau_g))
            for k, score, tau in groups:
                cand = torch.nonzero(score < tau).flatten()
                if len(cand) > cap:
                    cand = cand[torch.argsort(score[cand])[:cap]]
                per[k] = sorted(int(j) for j in cand.cpu().tolist())
        sel.append(per)
    return sel


def apply_rows(model, opt, sel, gens, randomise=False):
    """Re-initialise the selected rows; with randomise=True the same number of rows per
    (seed, group) is chosen uniformly at random instead (matched control)."""
    H = model.H
    counts = []
    for s, per in enumerate(sel):
        cols, cnt = [], {}
        for k, units in per.items():
            n = len(units)
            if randomise and n > 0:
                units = sorted(torch.randperm(H, generator=gens[s])[:n].tolist())
            cols += [k * H + j for j in units]
            cnt["reset_" + GROUPS[model.base][k]] = n
        reinit_columns(model, opt, s, cols, gens[s])
        cnt["n_reset"] = sum(cnt.values()) if cnt else 0
        counts.append(cnt)
    return counts


class CBP:
    """Continual backpropagation (Dohare et al. 2024) for one recurrent layer:
    contribution utility u = mean|h| * (sum |outgoing recurrent| + sum |read-out|),
    running average with decay eta, bias-corrected; replacement rate rho per step,
    maturity m steps. Replaced units: incoming re-initialised, outgoing zero."""

    def __init__(self, model, args, dev):
        S, H = model.S, model.H
        self.u = torch.zeros(S, H, device=dev)
        self.age = torch.zeros(S, H, device=dev)
        self.acc = 0.0
        self.eta, self.rho, self.m = args.cbp_eta, args.cbp_rho, args.cbp_maturity
        self.n_reset = [0] * S

    def step(self, model, opt, gens, alive):
        if model.track_sum is None:
            return
        a = model.track_sum / max(1, model.track_n)
        model.track_sum, model.track_n = None, 0
        with torch.no_grad():
            outw = model.Wh.abs().sum(2) + model.Wo.abs().sum(2)
            self.u.mul_(self.eta).add_((1 - self.eta) * a * outw)
            self.age += 1
        self.acc += self.rho * model.H
        while self.acc >= 1.0:
            self.acc -= 1.0
            uh = self.u / (1 - self.eta ** self.age.clamp(min=1))
            elig = self.age > self.m
            uh = torch.where(elig, uh, torch.full_like(uh, float("inf")))
            j = uh.argmin(1).cpu().tolist()
            ok = elig.any(1).cpu().tolist()
            for s in range(model.S):
                if ok[s] and alive[s]:
                    reset_units(model, opt, s, [j[s]], gens[s])
                    self.u[s, j[s]] = 0.0
                    self.age[s, j[s]] = 0.0
                    self.n_reset[s] += 1

    def state(self):
        return {"u": self.u, "age": self.age, "acc": self.acc, "n_reset": self.n_reset}

    def load(self, st):
        self.u.copy_(st["u"]); self.age.copy_(st["age"]); self.acc = st["acc"]; self.n_reset = st["n_reset"]


# --------------------------------------------------------------------------
# one job = one (bench, mode, arch, act, lr, remedy) configuration for S seeds
# --------------------------------------------------------------------------
def seed_name(j, seed):
    base = "%s_%s_%s_%s_lr%g_s%d" % (j["bench"], j["mode"], j["arch"], j["act"], j["lr"], seed)
    if j.get("tasks"):
        base += "_T%d" % j["tasks"]
    rem = j.get("remedy", "none")
    return (base if rem == "none" else base + "_" + rem) + "_v6"


def job_name(j):
    s = j["seeds"]
    return seed_name(j, s[0]).replace("_s%d_" % s[0], "_s%d-%d_" % (s[0], s[-1]))


def build(job, spec, args, init_seeds, dev):
    return VNet(job["arch"], job["act"], init_seeds, spec["n_in"], spec["n_out"], hid=args.hid,
                vocab=spec["vocab"], emb=args.emb, seq_out=spec["seq_out"], mlp_in=spec["mlp_in"],
                mlp_hid=args.mlp_hid).to(dev)


def env_info(dev):
    info = {"script": VERSION, "torch": torch.__version__, "python": platform.python_version(), "device": str(dev)}
    if dev.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_ckpt(path, dev):
    try:
        return torch.load(path, map_location=dev, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=dev)


def train_task(model, opt, job, task, tdata, spec, args, reg, cbp, gens_m, alive):
    """Train S seeds on one task; returns per-seed records (training part)."""
    bench = job["bench"]
    S = model.S
    Xtr, ytr = tdata["Xtr"], tdata["ytr"]
    n = Xtr.shape[1]
    bs = spec["bs"]
    dev = Xtr.device
    accs, losses, gns = [], [], []
    g0 = None
    for _ in range(spec["epochs"]):
        if bench == "text":
            order = torch.arange(n, device=dev).unsqueeze(0).expand(S, -1)   # windows are already random
        else:
            order = torch.stack([torch.randperm(n, generator=g) for g in tdata["gens"]]).to(dev)
        for s0 in range(0, n, bs):
            idx = order[:, s0:s0 + bs]
            x, y = batch_xy(bench, Xtr, ytr, idx, spec)
            logits, _, _ = model(x)
            ce, acc = per_seed_ce(logits, y)
            total = ce.sum() if reg is None else ce.sum() + reg.penalty()
            opt.zero_grad(set_to_none=True)
            total.backward()
            if g0 is None:
                g0 = group_grad_norms(model)
            sq = sum((p.grad.float() ** 2).flatten(1).sum(1) for p in model.parameters() if p.grad is not None)
            gn = sq.sqrt()
            scale = torch.clamp(args.clip / (gn + 1e-6), max=1.0)
            scale = torch.where(torch.isfinite(scale), scale, torch.zeros_like(scale))
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.mul_(scale.view(-1, *([1] * (p.grad.dim() - 1))).to(p.grad.dtype))
            opt.step()
            if cbp is not None:
                cbp.step(model, opt, gens_m, alive)
            accs.append(acc.detach())
            losses.append(ce.detach())
            gns.append(gn.detach())
    A, L, G = torch.stack(accs, 1), torch.stack(losses, 1), torch.stack(gns, 1)   # (S, n_batches)
    tail = max(1, A.shape[1] // 10)
    out = []
    Am, Af = A.mean(1).cpu().tolist(), A[:, -tail:].mean(1).cpu().tolist()
    Lm, Lf, L0 = L.mean(1).cpu().tolist(), L[:, -tail:].mean(1).cpu().tolist(), L[:, 0].cpu().tolist()
    Gm = G.mean(1).cpu().tolist()
    for s in range(S):
        r = {"task": task, "online_acc": Am[s], "final_acc": Af[s], "online_loss": Lm[s],
             "final_loss": Lf[s], "loss0": L0[s], "grad_norm": Gm[s]}
        r.update(g0[s])
        out.append(r)
    return out


def run_job(job, data, args, dev, deadline):
    seeds = job["seeds"]
    S = len(seeds)
    names = [seed_name(job, sd) for sd in seeds]
    res_paths = [os.path.join(args.out, "results", nm + ".json") for nm in names]
    if all(os.path.exists(p) for p in res_paths):
        return "skip"
    ck_path = os.path.join(args.out, "ckpt", job_name(job) + ".pt")
    bench, mode, remedy = job["bench"], job["mode"], job.get("remedy", "none")
    spec = bench_spec(bench, args, data)
    n_tasks = int(job.get("tasks") or spec["n_tasks"])
    task_list = list(range(n_tasks)) if mode == "cont" else ref_tasks(bench, n_tasks)
    if base_of(job["arch"]) == "mlp" and remedy not in ("none", "l2init_all", "snp", "normproj"):
        raise ValueError("remedy %s is defined for recurrent cells only" % remedy)
    model = build(job, spec, args, seeds, dev)
    opt = torch.optim.Adam(model.parameters(), lr=job["lr"])
    reg = L2Init(model, args.l2init_lam) if remedy == "l2init_all" else None
    w0 = [p.detach().flatten(1).norm(dim=1).clone() for p in model.weight_params()] if remedy == "normproj" else None
    cbp = CBP(model, args, dev) if remedy == "cbp" else None
    if cbp is not None:
        model.track = True
    gens_m = [torch.Generator().manual_seed(sd * 7777 + 5) for sd in seeds]
    logs = [[] for _ in range(S)]
    alive = [True] * S
    pos, spent = 0, 0.0
    gflow_at = set(range(0, n_tasks, max(1, n_tasks // args.gflow_points))) | {n_tasks - 1}
    if os.path.exists(ck_path):
        ck = load_ckpt(ck_path, dev)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        logs, pos, spent, alive = ck["logs"], ck["pos"], ck["spent"], ck["alive"]
        for g, st in zip(gens_m, ck["gens_m"]):
            g.set_state(st)
        if cbp is not None:
            cbp.load(ck["cbp"])
        if reg is not None:
            for (p, p0), q in zip(reg.items, ck["l2init_ref"]):
                p0.copy_(q)
        if w0 is not None:
            w0 = ck["w0"]
        print("  resumed %s at position %d" % (job_name(job), pos), flush=True)
    t0 = time.time()

    def save_ck(p):
        atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "logs": logs, "pos": p,
                     "spent": spent + time.time() - t0, "alive": alive,
                     "gens_m": [g.get_state() for g in gens_m],
                     "cbp": cbp.state() if cbp is not None else None,
                     "l2init_ref": [p0 for _, p0 in reg.items] if reg is not None else None,
                     "w0": w0}, ck_path)

    model.train()
    for k in range(pos, len(task_list)):
        task = task_list[k]
        if time.time() > deadline:
            save_ck(k)
            return "timeout"
        if mode == "reset":
            model = build(job, spec, args, [sd * 1000 + task + 1 for sd in seeds], dev)
            opt = torch.optim.Adam(model.parameters(), lr=job["lr"])
            model.train()
        tdata = make_task(bench, seeds, task, data, args, dev, spec)
        n_all = tdata["Xtr"].shape[1]       # evenly spaced, so that every class is in the probe
        p_idx = torch.linspace(0, n_all - 1, steps=min(args.probe_n, n_all), device=dev).long()
        pre_x, pre_y = batch_xy(bench, tdata["Xtr"], tdata["ytr"], p_idx.unsqueeze(0).expand(S, -1), spec)
        P0 = run_probe(model, pre_x)
        pre = probe_metrics(model, P0, prefix="pre_")
        counts = [{} for _ in range(S)]
        if mode == "cont" and k > 0:
            if remedy == "snp":
                fresh = build(job, spec, args, [sd * 1000 + task + 500000 for sd in seeds], dev)
                with torch.no_grad():
                    for q, f in zip(model.parameters(), fresh.parameters()):
                        q.mul_(1.0 - args.snp_p).add_(f, alpha=args.snp_p)
                del fresh
            elif remedy == "normproj":
                with torch.no_grad():
                    for p, n0 in zip(model.weight_params(), w0):
                        nn_ = p.flatten(1).norm(dim=1)
                        sc = torch.clamp(n0 / (nn_ + 1e-12), max=1.0)
                        p.mul_(sc.view(-1, *([1] * (p.dim() - 1))))
            elif remedy in ("sgr", "rrr"):
                sel = sgr_select(model, P0, args, alive)
                counts = apply_rows(model, opt, sel, gens_m, randomise=(remedy == "rrr"))
            elif remedy == "redo":
                a = P0["a_list"][0]
                sc = a / (a.mean(1, keepdim=True) + 1e-12)
                for s in range(S):
                    units = torch.nonzero(sc[s] <= args.redo_tau).flatten().cpu().tolist() if alive[s] else []
                    reset_units(model, opt, s, units, gens_m[s])
                    counts[s] = {"n_reset": len(units)}
        if cbp is not None:
            before = list(cbp.n_reset)
        recs = train_task(model, opt, job, task, tdata, spec, args, reg, cbp, gens_m, alive)
        if cbp is not None:
            counts = [{"n_reset": cbp.n_reset[s] - before[s]} for s in range(S)]
        P = run_probe(model, pre_x)
        post = probe_metrics(model, P)
        te_acc, te_bpb = (None, None)
        if tdata["Xte"] is not None:
            te_acc, te_bpb = evaluate(model, bench, tdata["Xte"], tdata["yte"])
        gf = None
        if mode == "cont" and task in gflow_at:
            n_g = min(128, pre_x.shape[1])
            gf = grad_flow(model, bench, pre_x[:, :n_g], pre_y[:, :n_g])
        for s in range(S):
            if not alive[s]:
                continue
            r = recs[s]
            r.update(pre[s]); r.update(post[s]); r.update(counts[s])
            if te_acc is not None:
                r["test_acc"] = te_acc[s]
            if te_bpb is not None:
                r["test_bpb"] = te_bpb[s]
            if gf is not None:
                r["grad_flow"] = gf[s]
            if tdata["info"]:
                r["task_info"] = tdata["info"][s]
            if not math.isfinite(r["online_loss"]):
                r["diverged"] = True
                alive[s] = False
            logs[s].append(r)
        if (k + 1) % args.print_every == 0 or k == 0:
            r0 = recs[0]
            print("  %s task %4d  acc %.3f  test %s  sat %.3f  gate %s  erank %.1f"
                  % (job_name(job), task + 1, r0["online_acc"],
                     ("%.3f" % te_acc[0]) if te_acc else "-", post[0]["unit_sat_10"],
                     ("%.3f" % post[0]["gate_sat_02"]) if "gate_sat_02" in post[0] else "-",
                     post[0]["erank"]), flush=True)
        if (k + 1) % args.ck_every == 0:
            save_ck(k + 1)
        if not any(alive):
            break
    secs = spent + time.time() - t0
    cfg = {kk: vv for kk, vv in vars(args).items()}
    cfg.update({"optimizer": "Adam(betas=0.9,0.999, eps=1e-8)", "loss": "cross_entropy",
                "n_params_per_seed": sum(p.numel() for p in model.parameters()) // S, "n_tasks": n_tasks,
                "task_list": task_list, "remedy": remedy, "spec": spec, "seeds_in_job": seeds,
                "init": "xavier-uniform input, orthogonal recurrent blocks, zero bias, LSTM forget bias 1"
                        if model.base != "mlp" else "PyTorch default Linear init",
                "dataset": BENCH_DATASET[bench]})
    for s, sd in enumerate(seeds):
        result = {k2: v2 for k2, v2 in job.items() if k2 != "seeds"}
        result.update({"seed": sd, "dataset": BENCH_DATASET[bench], "name": names[s],
                       "diverged": not alive[s], "log": logs[s], "seconds": secs / S, "job_seconds": secs,
                       "config": cfg, "env": env_info(dev)})
        tmp = res_paths[s] + ".tmp"
        with open(tmp, "w") as f:
            json.dump(result, f)
        os.replace(tmp, res_paths[s])
    if os.path.exists(ck_path):
        os.remove(ck_path)
    return "done"


# --------------------------------------------------------------------------
# experiment plan
# --------------------------------------------------------------------------
def plan_items(args):
    """(priority, job) list.  0 real data, 1 proposed method and controls,
    2 LSTM ablation and long horizon, 3 more MNIST seeds with paired references,
    4 learning-rate check on speech."""
    lr = 1e-3
    items = []
    T10, T5, T3 = list(range(10)), list(range(5)), list(range(3))
    acts3 = ["tanh", "relu", "silu"]
    meths = ["sgr", "rrr", "redo", "cbp", "normproj", "l2init_all", "snp"]

    def add(p, bench, mode, arch, act, seeds, remedy="none", tasks=None, lr_=lr):
        j = {"bench": bench, "mode": mode, "arch": arch, "act": act, "lr": lr_, "seeds": seeds, "remedy": remedy}
        if tasks:
            j["tasks"] = tasks
        items.append((p, j))

    if args.smoke:
        for bench in ["perm", "rand", "speech", "har", "text"]:
            for arch in ["rnn", "lstm", "gru"] + (["mlp"] if bench != "text" else []):
                add(0, bench, "cont", arch, "tanh", [0, 1])
                add(0, bench, "reset", arch, "relu", [0, 1])
        for rem in meths:
            add(1, "rand", "cont", "lstm", "tanh", [0, 1], rem)
            add(1, "speech", "cont", "gru", "tanh", [0, 1], rem)
            add(1, "text", "cont", "rnn", "relu", [0, 1], rem)
        for arch in ["lstm-cand", "lstm-out"]:
            add(2, "perm", "cont", arch, "silu", [0, 1], tasks=4)
        return items
    # 0: real sequence data, fresh-network references on the same tasks
    for arch in ["rnn", "lstm", "gru", "mlp"]:
        for act in acts3:
            for mode in ["cont", "reset"]:
                add(0, "speech", mode, arch, act, T10)
                add(0, "har", mode, arch, act, T10)
    for arch in ["rnn", "lstm", "gru"]:
        for act in acts3:
            for mode in ["cont", "reset"]:
                add(0, "text", mode, arch, act, T5)
    # 1: proposed method (sgr) and its controls
    for rem in meths + ["none"]:
        for arch in ["rnn", "lstm", "gru"]:
            add(1, "rand", "cont", arch, "tanh", T5, rem)
        add(1, "perm", "cont", "rnn", "tanh", T5, rem)
    for rem in meths:
        add(1, "speech", "cont", "rnn", "tanh", T5, rem)
        add(1, "speech", "cont", "lstm", "tanh", T5, rem)
        add(1, "text", "cont", "lstm", "tanh", T5, rem)
        add(1, "har", "cont", "rnn", "tanh", T10, rem)
        add(1, "har", "cont", "lstm", "tanh", T10, rem)
    # 2: LSTM ablation and long horizon
    for rem in ["none", "sgr"]:
        add(2, "perm", "cont", "lstm", "tanh", T3, rem, tasks=800)
    for arch in ["lstm-cand", "lstm-out"]:
        add(2, "perm", "cont", arch, "relu", T3, tasks=800)
        for act in ["relu", "silu"]:
            add(2, "rand", "cont", arch, act, T5)
        for mode in ["cont", "reset"]:
            add(2, "speech", mode, arch, "relu", T10)
    for act in ["relu", "silu"]:
        add(2, "rand", "cont", "lstm", act, T5)
    for rem in ["sgr", "rrr", "redo"]:
        add(2, "rand", "cont", "lstm", "relu", T5, rem)
        add(2, "rand", "cont", "gru", "relu", T5, rem)
    add(2, "perm", "cont", "lstm", "tanh", T3, "rrr", tasks=800)
    # 3: MNIST seeds 5-9 (v5 has 0-4) and paired references for seeds 0-9
    for bench in ["perm", "rand"]:
        for arch in ["rnn", "lstm", "gru"]:
            for act in acts3:
                add(3, bench, "cont", arch, act, list(range(5, 10)))
                add(3, bench, "reset", arch, act, T10)
    # 4: learning-rate check on speech
    for lr_ in [3e-4, 3e-3]:
        for arch in ["rnn", "lstm"]:
            for mode in ["cont", "reset"]:
                add(4, "speech", mode, arch, "tanh", T5, lr_=lr_)
    return items


# minutes per 1e6 (step x update) of one seed on a Kaggle T4 with 4 workers (v5 timing),
# and the cost growth when S seeds are stacked
MS_STEP = {"rnn": 0.64, "lstm": 1.34, "gru": 1.45}


def est_minutes(j, args):
    sp = bench_spec(j["bench"], args, None)
    n_tasks = int(j.get("tasks") or sp["n_tasks"])
    if j["mode"] == "reset":
        n_tasks = len(ref_tasks(j["bench"], n_tasks))
    if j["bench"] == "perm":
        upd = args.perm_n // args.bs
    elif j["bench"] == "rand":
        upd = args.rand_epochs * math.ceil(args.rand_n / args.bs)
    elif j["bench"] == "speech":
        upd = args.sc_epochs * math.ceil(args.sc_way * args.sc_train / args.bs)
    elif j["bench"] == "har":
        upd = args.har_epochs * math.ceil(args.har_train / args.har_bs)
    else:
        upd = args.text_updates
    S = len(j["seeds"])
    fS = 1.0 + 0.12 * (S - 1)
    b = base_of(j["arch"])
    if b == "mlp":
        m = n_tasks * upd * 3.0e-3 / 60.0
    else:
        m = n_tasks * upd * sp["T"] * MS_STEP[b] * 1e-3 / 60.0
    if j["bench"] == "text":
        m *= 1.25
    if j.get("remedy") == "cbp":
        m *= 1.2
    return m * fS + 0.3


def plan_jobs(args, shard):
    items = plan_items(args)
    loads = [0.0] * args.num_shards
    out = []
    for pri in sorted({p for p, _ in items}):
        cls = sorted([j for p, j in items if p == pri], key=lambda j: (-est_minutes(j, args), job_name(j)))
        for j in cls:
            k = min(range(args.num_shards), key=lambda i: (loads[i], i))
            loads[k] += est_minutes(j, args)
            if k == shard:
                out.append(j)
    return out


# --------------------------------------------------------------------------
# summary and zip
# --------------------------------------------------------------------------
def summarize(out):
    rows = []
    for fpath in sorted(glob.glob(os.path.join(out, "results", "*.json"))):
        try:
            with open(fpath) as f:
                r = json.load(f)
        except Exception:
            continue
        log = [t for t in r["log"] if "erank" in t]
        if not log:
            continue
        k = max(1, min(10, len(log) // 10 if len(log) >= 20 else len(log)))

        def m(key, part):
            v = [t.get(key) for t in part]
            v = [x for x in v if isinstance(x, (int, float)) and math.isfinite(x)]
            return round(sum(v) / len(v), 4) if v else ""
        row = {"bench": r["bench"], "mode": r["mode"], "arch": r["arch"], "act": r["act"],
               "remedy": r.get("remedy", "none"), "lr": r["lr"], "seed": r["seed"], "tasks": len(log),
               "diverged": int(bool(r.get("diverged"))), "minutes_job": round(r.get("job_seconds", 0) / 60, 1)}
        for key in ["online_acc", "final_acc", "test_acc", "test_bpb", "unit_sat_10", "gate_sat_02", "erank", "wnorm"]:
            row[key + "_first"] = m(key, log[:k])
            row[key + "_last"] = m(key, log[-k:])
        rows.append(row)
    if rows:
        keys = list(rows[0].keys())
        for r in rows:
            for kk in r:
                if kk not in keys:
                    keys.append(kk)
        with open(os.path.join(out, "summary_v6.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    print("[summary] %d result files" % len(rows), flush=True)


def make_zip(out, zip_path):
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(out):
            for fn in files:
                if fn.endswith(".tmp"):
                    continue
                full = os.path.join(root, fn)
                z.write(full, os.path.relpath(full, os.path.dirname(os.path.abspath(out))))
    print("[zip] wrote %s (%.1f MB)" % (zip_path, os.path.getsize(zip_path) / 1e6), flush=True)


# --------------------------------------------------------------------------
# workers
# --------------------------------------------------------------------------
def launch_parallel(args, argv, script, n_gpus, poll=30, report=900):
    logdir = os.path.join(args.out, "logs")
    os.makedirs(logdir, exist_ok=True)
    procs = []
    for k in range(args.parallel):
        shard = args.shard + k
        env = dict(os.environ)
        if n_gpus > 0:
            env["CUDA_VISIBLE_DEVICES"] = str(k % n_gpus)
        env["OMP_NUM_THREADS"] = "1"
        logpath = os.path.join(logdir, "shard%d.log" % shard)
        logf = open(logpath, "a")
        cmd = [sys.executable, script] + list(argv) + ["--shard", str(shard), "--parallel", "1", "--child"]
        procs.append((shard, subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env), logf, logpath))
        print("[launch] shard %d on GPU %s -> %s" % (shard, env.get("CUDA_VISIBLE_DEVICES", "-"), logpath), flush=True)
    t0, last = time.time(), time.time()
    while any(p.poll() is None for _, p, _, _ in procs):
        time.sleep(poll)
        if time.time() - last >= report:
            last = time.time()
            n = len(glob.glob(os.path.join(args.out, "results", "*.json")))
            print("[progress] %.2f h  %d result files" % ((time.time() - t0) / 3600.0, n), flush=True)
    for shard, p, logf, logpath in procs:
        logf.close()
        with open(logpath) as f:
            tail = f.readlines()[-(30 if p.returncode else 3):]
        print("[worker] shard %d exit code %s; log tail:" % (shard, p.returncode), flush=True)
        print("    " + "    ".join(tail), flush=True)


def finalize(args, shards, zip_path):
    summarize(args.out)
    make_zip(args.out, zip_path)
    total, left = 0, 0
    for s in shards:
        for j in plan_jobs(args, s):
            for sd in j["seeds"]:
                total += 1
                left += not os.path.exists(os.path.join(args.out, "results", seed_name(j, sd) + ".json"))
    print("[end] %d of %d seed-runs finished, %d still open" % (total - left, total, left), flush=True)
    if args.smoke:
        print("SMOKE TEST OK" if left == 0 else "SMOKE TEST INCOMPLETE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true", help="download and preprocess the real datasets")
    ap.add_argument("--prep_only", default="har,speech,text")
    ap.add_argument("--n_langs", type=int, default=60)
    ap.add_argument("--data_dir", default="")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--hours", type=float, default=11.3)
    ap.add_argument("--hid", type=int, default=128)
    ap.add_argument("--emb", type=int, default=64)
    ap.add_argument("--mlp_hid", type=int, default=256)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--perm_tasks", type=int, default=200)
    ap.add_argument("--perm_n", type=int, default=12800)
    ap.add_argument("--rand_tasks", type=int, default=100)
    ap.add_argument("--rand_n", type=int, default=1280)
    ap.add_argument("--rand_epochs", type=int, default=20)
    ap.add_argument("--speech_tasks", type=int, default=200)
    ap.add_argument("--sc_way", type=int, default=5)
    ap.add_argument("--sc_train", type=int, default=1000)
    ap.add_argument("--sc_test", type=int, default=150)
    ap.add_argument("--sc_epochs", type=int, default=2)
    ap.add_argument("--har_tasks", type=int, default=30)
    ap.add_argument("--har_train", type=int, default=160)
    ap.add_argument("--har_test", type=int, default=60)
    ap.add_argument("--har_epochs", type=int, default=20)
    ap.add_argument("--har_bs", type=int, default=32)
    ap.add_argument("--text_tasks", type=int, default=60)
    ap.add_argument("--text_T", type=int, default=64)
    ap.add_argument("--text_updates", type=int, default=300)
    ap.add_argument("--text_test", type=int, default=256)
    ap.add_argument("--l2init_lam", type=float, default=1e-3)
    ap.add_argument("--snp_p", type=float, default=0.1)
    ap.add_argument("--redo_tau", type=float, default=0.1)
    ap.add_argument("--sgr_tau_c", type=float, default=0.10, help="candidate: mean |phi'| below this is saturated")
    ap.add_argument("--sgr_tau_g", type=float, default=0.02, help="gate: mean sigma(1-sigma) below this is saturated")
    ap.add_argument("--sgr_cap", type=float, default=0.2, help="at most this fraction of a group per boundary")
    ap.add_argument("--cbp_rho", type=float, default=1e-4)
    ap.add_argument("--cbp_eta", type=float, default=0.99)
    ap.add_argument("--cbp_maturity", type=int, default=100)
    ap.add_argument("--probe_n", type=int, default=512)
    ap.add_argument("--test_n", type=int, default=2000)
    ap.add_argument("--gflow_points", type=int, default=10)
    ap.add_argument("--ck_every", type=int, default=10)
    ap.add_argument("--print_every", type=int, default=25)
    ap.add_argument("--out", default="plasticity_v6_out")
    ap.add_argument("--data_root", default="./data")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--resume_zip", default="")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--list_plan", action="store_true", help="print the jobs of every shard and exit")
    ap.add_argument("--summarize_only", action="store_true")
    args, _ = ap.parse_known_args()

    if args.prepare:
        prepare(args)
        return
    if args.summarize_only:
        summarize(args.out)
        return
    if args.smoke:
        args.out = "smoke_v6_out"
        if not args.child:
            args.num_shards = max(1, args.parallel)
            args.shard = 0
        args.perm_tasks, args.perm_n, args.rand_tasks, args.rand_n, args.rand_epochs = 3, 256, 3, 128, 2
        args.speech_tasks, args.sc_train, args.sc_test, args.sc_epochs = 3, 20, 10, 1
        args.har_tasks, args.har_train, args.har_test, args.har_epochs = 3, 28, 11, 2
        args.text_tasks, args.text_T, args.text_updates, args.text_test = 3, 16, 5, 20
        args.test_n, args.probe_n, args.ck_every, args.print_every = 300, 64, 1, 1
        args.cbp_maturity, args.cbp_rho, args.hid, args.mlp_hid = 2, 0.2, 16, 32
    if args.list_plan:
        tot = 0.0
        for sh in range(args.num_shards):
            jobs = plan_jobs(args, sh)
            m = sum(est_minutes(j, args) for j in jobs)
            tot += m
            print("shard %d: %d jobs, %.1f h" % (sh, len(jobs), m / 60))
            for j in jobs:
                print("   p? %-70s %.0f min" % (job_name(j), est_minutes(j, args)))
        print("total %.1f worker-hours" % (tot / 60))
        return
    if torch is None:
        sys.exit("PyTorch is required for training.")
    if args.shard < 0 or args.parallel < 1 or args.shard + args.parallel > args.num_shards:
        sys.exit("shards --shard .. --shard+parallel-1 must lie in [0, num_shards)")
    os.makedirs(os.path.join(args.out, "results"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "ckpt"), exist_ok=True)
    if args.resume_zip and not args.child:
        with zipfile.ZipFile(args.resume_zip) as z:
            z.extractall(os.path.dirname(os.path.abspath(args.out)))
        print("[resume] extracted %s" % args.resume_zip, flush=True)
    shards = list(range(args.shard, args.shard + args.parallel))
    tag = "smoke_" if args.smoke else ""
    zip_path = "plasticity_v6_%sshards%d-%dof%d.zip" % (tag, shards[0], shards[-1], args.num_shards)
    if not args.child:
        need = sorted({BENCH_DATASET[j["bench"]] for s in shards for j in plan_jobs(args, s)})
        if "mnist" in need and not args.smoke:
            from torchvision import datasets
            datasets.MNIST(args.data_root, train=True, download=True)
            datasets.MNIST(args.data_root, train=False, download=True)
        if not args.smoke:
            for nm, fn in [("speech", "speech_commands_v2_logmel.npz"), ("har", "uci_har_inertial.npz"),
                           ("text", "wiki_bytes.npz")]:
                if nm in need:
                    print("[data] %s -> %s" % (nm, find_file(fn, args)), flush=True)
    if args.parallel > 1:
        extra = ["--num_shards", str(args.num_shards)] if args.smoke else []
        launch_parallel(args, sys.argv[1:] + extra, os.path.abspath(__file__),
                        torch.cuda.device_count() if torch.cuda.is_available() else 0)
        finalize(args, shards, zip_path)
        return
    if args.child:
        torch.set_num_threads(1)
    dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                       else ("cpu" if args.device == "auto" else args.device))
    print("[env] %s" % json.dumps(env_info(dev)), flush=True)
    start = time.time()
    deadline = start + args.hours * 3600.0
    jobs = plan_jobs(args, args.shard)
    print("[plan] shard %d/%d -> %d jobs, estimated %.1f h" % (
        args.shard, args.num_shards, len(jobs), sum(est_minutes(j, args) for j in jobs) / 60.0), flush=True)
    with open(os.path.join(args.out, "config_shard%d.json" % args.shard), "w") as f:
        json.dump(vars(args), f, indent=1)
    cache = {}
    for k, job in enumerate(jobs):
        t0 = time.time()
        ds = BENCH_DATASET[job["bench"]]
        if ds not in cache:
            cache[ds] = load_dataset_dev(ds, args, dev)
        try:
            status = run_job(job, cache[ds], args, dev, deadline)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print("[error] %s failed: %s" % (job_name(job), e), flush=True)
            if args.smoke:
                raise
            status = "error"
        if status == "done":
            print("[%d/%d] %s  %.1f min (est %.0f)  elapsed %.2f h"
                  % (k + 1, len(jobs), job_name(job), (time.time() - t0) / 60.0, est_minutes(job, args),
                     (time.time() - start) / 3600.0), flush=True)
        if status == "timeout":
            print("[time] budget of %.1f h reached; stopping cleanly" % args.hours, flush=True)
            break
    if not args.child:
        finalize(args, shards, zip_path)


if __name__ == "__main__":
    main()
