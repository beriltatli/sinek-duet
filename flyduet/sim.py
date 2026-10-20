"""Batched leaky integrate-and-fire simulation of the MaleCNS connectome (PyTorch).

Base model: Shiu et al. 2024 (Nature), github.com/philshiu/Drosophila_brain_model, model.py
`default_params` (MIT). Neuron: dv/dt = (v_0 - v + g) / t_mbr, dg/dt = -g / tau, both frozen while
refractory; a presynaptic spike adds w = w_syn * sign * n_synapses to g after t_dly; Poisson drive adds
w_syn * f_poi to v and driven neurons have no refractory period. We integrate the linear ODE exactly
between steps (Brian2 'linear' method) and keep Brian2's per-step order: integrate, threshold,
deliver synaptic and Poisson input, reset.

State tensors are [neuron x trial]; one CSR sparse product per step serves all trials.
Every deviation from Shiu's rules is a SimConfig field (listed in FIXES and in the README).
"""
import math
import re
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from . import data

MONOAMINES = ("dopamine", "serotonin", "octopamine")

# Config fields that change Shiu's model, with the value that switches them off.
FIXES = {
    "unknown_sign": "sign of neurons without an NT prediction (Shiu: +1; here default 0)",
    "monoamine_sign": "sign of dopamine/serotonin/octopamine neurons (default 0 = modulatory, not fast)",
    "adapt_mv": "spike-frequency adaptation, mV added per spike (0 = off)",
    "conn_cap": "per-connection synapse-count cap; soft cap c*(1-exp(-n/c)) (0 = off)",
    "same_type_gain": "gain on synapses between neurons of the same type (1 = off)",
    "fanin_cap": "scale a neuron's input by (cap/total_in)^fanin_power when total_in > cap (0 = off)",
    "path_gains": "per-superclass pathway gains, e.g. descending -> VNC (empty = off)",
    "type_gains": "gain on the outgoing synapses of cell types matching a regex, e.g. the female JO (empty = off)",
}


@dataclass
class SimConfig:
    # --- Shiu et al. 2024 model.py default_params (ms, mV, Hz)
    v_0: float = -52.0
    v_rst: float = -52.0
    v_th: float = -45.0
    t_mbr: float = 20.0
    tau: float = 5.0
    t_rfc: float = 2.2
    t_dly: float = 1.8
    w_syn: float = 0.275
    r_poi: float = 150.0
    f_poi: float = 250.0
    # --- numerics
    dt: float = 0.1
    seed: int = 0
    # --- sign rule: ACh +, GABA/Glu - (Shiu); histamine - (Cl- channel)
    nt_sign: dict = field(default_factory=lambda: {"acetylcholine": 1.0, "gaba": -1.0,
                                                   "glutamate": -1.0, "histamine": -1.0})
    monoamine_sign: float = 0.0
    unknown_sign: float = 0.0
    # --- optional fixes (off by default except the two sign flags above)
    adapt_mv: float = 0.0
    tau_adapt: float = 200.0
    conn_cap: float = 0.0
    same_type_gain: float = 1.0
    fanin_cap: float = 0.0
    fanin_power: float = 0.5
    path_gains: tuple = ()  # ((pre superclass regex, post superclass regex, gain), ...)
    type_gains: tuple = ()  # ((pre type regex, gain), ...)

    def label(self):
        return "dt{:g}".format(self.dt)


SHIU = SimConfig(unknown_sign=1.0, monoamine_sign=1.0)  # closest to Shiu's sign convention
BASE = SimConfig()                                       # Shiu dynamics, unknown/monoamine sign 0
# Fixes inspired by flyverse-core notes (ideas only): adaptation 1.5 mV / 200 ms, soft connection cap 120,
# same-type damping 0.1, fan-in scaling (5000/total)^0.5, descending -> VNC x3.
STABLE = SimConfig(adapt_mv=1.5, conn_cap=120.0, same_type_gain=0.1, fanin_cap=5000.0,
                   path_gains=((r"^descending_neuron$", r"^vnc_", 3.0),))
PRESETS = {"shiu": SHIU, "base": BASE, "stable": STABLE}


def preset(name, **over):
    d = asdict(PRESETS[name])
    d.update(over)
    d["path_gains"] = tuple(tuple(p) for p in d["path_gains"])
    d["type_gains"] = tuple(tuple(p) for p in d["type_gains"])
    return SimConfig(**d)


def default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------------ weights --
def neuron_signs(neurons, cfg):
    nt = neurons["consensus_nt"].fillna("unclear").astype(str).to_numpy()
    s = np.full(len(nt), cfg.unknown_sign, np.float32)
    for k, v in cfg.nt_sign.items():
        s[nt == k] = v
    s[np.isin(nt, MONOAMINES)] = cfg.monoamine_sign
    return s


def edge_weights(neurons, pre, post, w, cfg):
    """Signed weight (mV) per edge after all configured fixes."""
    n = w.astype(np.float32)
    if cfg.conn_cap > 0:
        n = cfg.conn_cap * (1.0 - np.exp(-n / cfg.conn_cap))
    if cfg.fanin_cap > 0:
        tot = np.bincount(post, weights=w, minlength=len(neurons))
        scale = np.where(tot > cfg.fanin_cap, (cfg.fanin_cap / np.maximum(tot, 1)) ** cfg.fanin_power, 1.0)
        n = n * scale[post].astype(np.float32)
    if cfg.same_type_gain != 1.0:
        t = neurons["type"].fillna("").to_numpy()
        codes = np.unique(t, return_inverse=True)[1]
        same = (codes[pre] == codes[post]) & (t[pre] != "")
        n = np.where(same, n * cfg.same_type_gain, n)
    if cfg.path_gains:
        sc = neurons["superclass"].astype(str).to_numpy()
        for rx_pre, rx_post, g in cfg.path_gains:
            mp = np.array([bool(re.search(rx_pre, x)) for x in sc])
            mq = np.array([bool(re.search(rx_post, x)) for x in sc])
            n = np.where(mp[pre] & mq[post], n * g, n)
    if cfg.type_gains:
        t = neurons["type"].fillna("").astype(str).to_numpy()
        for rx, g in cfg.type_gains:
            mp = np.array([bool(re.search(rx, x)) for x in t])
            n = np.where(mp[pre], n * g, n)
    return (n * neuron_signs(neurons, cfg)[pre] * cfg.w_syn).astype(np.float32)


# ------------------------------------------------------------------ network --
class Network:
    """Connectome on the device. `keep` (bool mask over neurons_v1 rows) selects a subgraph."""

    def __init__(self, cfg=None, keep=None, device=None, neurons=None, edges=None, shuffle_seed=None):
        self.cfg = cfg or BASE
        self.device = torch.device(device or default_device())
        neu = neurons if neurons is not None else data.load_neurons()
        pre, post, w = edges if edges is not None else data.load_edges(mmap=False)
        t0 = time.time()
        if keep is not None:
            keep = np.asarray(keep, bool)
            e = keep[pre] & keep[post]
            new = np.full(len(keep), -1, np.int64)
            new[keep] = np.arange(keep.sum())
            pre, post, w = new[pre[e]], new[post[e]], w[e]
            neu = neu[keep].reset_index(drop=True)
            self.global_idx = np.flatnonzero(keep)
        else:
            self.global_idx = np.arange(len(neu))
        self.neurons = neu
        self.n = len(neu)
        self.shuffle_seed = shuffle_seed
        if shuffle_seed is not None:
            # Negative control: permute postsynaptic partners across edges. Every neuron keeps its number of
            # outgoing and incoming connections (and each connection its synapse count and presynaptic sign).
            post = post[np.random.default_rng(shuffle_seed).permutation(len(post))]
        vals = edge_weights(neu, pre, post, w, self.cfg)
        W = torch.sparse_coo_tensor(  # rows = postsynaptic
            torch.from_numpy(np.vstack([post, pre]).astype(np.int64)), torch.from_numpy(vals),
            (self.n, self.n)).coalesce().to_sparse_csr()
        self.W = W.to(self.device)
        # Outgoing-edge (CSC) layout for event-driven propagation: only spiking neurons' edges are touched.
        order = np.argsort(pre, kind="stable")
        ptr = np.zeros(self.n + 1, np.int64)
        np.cumsum(np.bincount(pre, minlength=self.n), out=ptr[1:])
        self.out_ptr = torch.from_numpy(ptr).to(self.device)
        self.out_post = torch.from_numpy(post[order].astype(np.int64)).to(self.device)
        self.out_w = torch.from_numpy(vals[order]).to(self.device)
        self.event_limit = 8_000_000  # edges per step above which the dense SpMM is used instead
        self.n_edges = len(vals)
        self.build_s = time.time() - t0
        self._g2l = None

    def local(self, global_idx):
        """Map neurons_v1 row indices to this network's indices (drops neurons outside the subgraph)."""
        if self._g2l is None:
            self._g2l = {g: i for i, g in enumerate(self.global_idx)}
        return np.array([self._g2l[g] for g in np.atleast_1d(global_idx) if g in self._g2l], np.int64)

    def _propagate(self, s, out, mode):
        """out[:] = W @ s for spikes s [N, B]; `out` must be zero on entry."""
        if mode == "spmm":
            out.copy_(torch.sparse.mm(self.W, s))
            return
        nz = torch.nonzero(s)
        m = nz.shape[0]
        if m == 0:
            return
        pre, trial = nz[:, 0], nz[:, 1]
        start = self.out_ptr[pre]
        deg = self.out_ptr[pre + 1] - start
        tot = int(deg.sum())
        if tot == 0:
            return
        if tot > self.event_limit:  # storm: the dense product is cheaper
            out.copy_(torch.sparse.mm(self.W, s))
            return
        dev = s.device
        owner = torch.repeat_interleave(torch.arange(m, device=dev), deg, output_size=tot)
        first = torch.cumsum(deg, 0) - deg
        eid = start[owner] + torch.arange(tot, device=dev) - first[owner]
        out.view(-1).index_add_(0, self.out_post[eid] * s.shape[1] + trial[owner], self.out_w[eid])

    # -------------------------------------------------------------- run --
    @torch.no_grad()
    def run(self, t_run=1000.0, n_trials=10, drive=(), silence=(), record=None, bin_ms=50.0, seed=None,
            mode="event", drive_bin_ms=None, lesion=()):
        """Simulate `t_run` ms for `n_trials` trials in parallel.

        drive: list of (neuron indices, rate) where rate is a float (Hz) or an array [n_bins_in, len(idx)]
               of rates with bin width `drive_bin_ms` (default `bin_ms`; the audio encoder uses 1 ms).
        silence: neuron indices whose outgoing synapses are removed (Shiu's silencing).
        lesion: neuron indices that never spike (silenced cell: no output and no own activity).
        record: neuron indices whose spike counts are kept per `bin_ms` bin.
        mode: "event" (default; scatter only the spiking neurons' outgoing edges, not bitwise deterministic
              because of atomic adds) or "spmm" (one CSR product per step).
        Returns counts per neuron and trial, binned counts for `record`, and wall time.
        """
        c, dev = self.cfg, self.device
        dt = c.dt
        steps = int(round(t_run / dt))
        D = max(1, int(round(c.t_dly / dt)))
        R = int(round(c.t_rfc / dt))
        dec_m, dec_s = math.exp(-dt / c.t_mbr), math.exp(-dt / c.tau)
        A = c.tau / (c.tau - c.t_mbr)
        coef_g = A * (dec_s - dec_m)
        dec_a = math.exp(-dt / c.tau_adapt)
        gen = torch.Generator(device=dev)
        gen.manual_seed(c.seed if seed is None else seed)

        N, B = self.n, n_trials
        v = torch.full((N, B), c.v_0, device=dev)
        g = torch.zeros((N, B), device=dev)
        a = torch.zeros((N, B), device=dev)
        ref = torch.zeros((N, B), dtype=torch.int32, device=dev)
        buf = torch.zeros((D, N, B), device=dev)
        counts = torch.zeros((N, B), device=dev)
        rfc_steps = torch.full((N, 1), R, dtype=torch.int32, device=dev)
        live = torch.ones((N, 1), device=dev)
        silenced = len(silence) > 0
        can = torch.ones((N, 1), dtype=torch.bool, device=dev)
        if len(lesion):
            can[torch.as_tensor(np.asarray(lesion), device=dev)] = False
        if silenced:
            live[torch.as_tensor(np.asarray(silence), device=dev)] = 0.0

        drives = []
        for idx, rate in drive:
            idx_t = torch.as_tensor(np.asarray(idx), device=dev, dtype=torch.long)
            rfc_steps[idx_t] = 0  # Shiu: no refractory period for Poisson targets
            r = np.asarray(rate, np.float32)
            r = np.full((1, len(idx)), float(r), np.float32) if r.ndim == 0 else r.reshape(-1, len(idx))
            drives.append((idx_t, torch.as_tensor(r * (dt / 1000.0), device=dev)))
        kick = c.w_syn * c.f_poi

        steps_per_bin = int(round(bin_ms / dt))
        steps_per_drive_bin = max(1, int(round((drive_bin_ms or bin_ms) / dt)))
        n_bins = int(math.ceil(steps / steps_per_bin))
        rec_idx = None if record is None else torch.as_tensor(np.asarray(record), device=dev, dtype=torch.long)
        binned = None if rec_idx is None else torch.zeros((n_bins, len(rec_idx), B), device=dev)
        pop = torch.zeros((n_bins, B), device=dev)  # spikes of the whole network per bin

        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for k in range(steps):
            ref -= 1
            nr = ref <= 0
            u = v - c.v_0
            u_new = u * dec_m + g * coef_g - a * (1.0 - dec_m)
            v = torch.where(nr, c.v_0 + u_new, v)
            g = torch.where(nr, g * dec_s, g)
            if c.adapt_mv:
                a = a * dec_a
            spk = (v > c.v_th) & nr & can
            s = spk.float()
            slot = k % D
            g = g + buf[slot]
            buf[slot].zero_()
            self._propagate(s * live if silenced else s, buf[slot], mode)
            for idx_t, p in drives:
                pr = p[min(k // steps_per_drive_bin, p.shape[0] - 1)].unsqueeze(1)
                hit = torch.rand((len(idx_t), B), generator=gen, device=dev) < pr
                v[idx_t] += hit.float() * kick
            v.masked_fill_(spk, c.v_rst)
            g.masked_fill_(spk, 0.0)
            ref = torch.where(spk, rfc_steps.expand(N, B), ref)
            if c.adapt_mv:
                a = a + s * c.adapt_mv
            counts += s
            pop[k // steps_per_bin] += s.sum(0)
            if binned is not None:
                binned[k // steps_per_bin] += s[rec_idx]
        if dev.type == "cuda":
            torch.cuda.synchronize()
        wall = time.time() - t0
        return {"counts": counts.cpu().numpy(), "rate_hz": (counts / (t_run / 1000.0)).mean(1).cpu().numpy(),
                "binned": None if binned is None else binned.cpu().numpy(), "record": record,
                "pop_binned": pop.cpu().numpy(), "bin_ms": bin_ms,
                "t_run": t_run, "n_trials": B, "steps": steps, "wall_s": wall, "dt": dt,
                "delay_steps": D, "refractory_steps": R, "seed": c.seed if seed is None else seed, "mode": mode}


# ----------------------------------------------------------------- subgraph --
def path_mask(pre, post, w, n, sources, targets, max_len=4, min_w=5):
    """Neurons on a short path sources -> ... -> targets: hops from the nearest source plus hops to the nearest
    target <= max_len, using edges with >= min_w synapses. (A plain k-hop neighbourhood of the JO or of the DNs
    already covers >95% of the CNS at k = 3, so it gives no speed-up.)"""
    m = w >= min_w
    pre, post = pre[m], post[m]

    def dist(start, a, b):
        d = np.full(n, max_len + 1, np.int16)
        d[start] = 0
        frontier = np.zeros(n, bool)
        frontier[start] = True
        for h in range(1, max_len + 1):
            nxt = np.zeros(n, bool)
            nxt[b[frontier[a]]] = True
            nxt &= d > max_len
            d[nxt] = h
            frontier = nxt
        return d

    return (dist(sources, pre, post) + dist(targets, post, pre)) <= max_len
