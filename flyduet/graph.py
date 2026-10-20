"""Type-level connectivity queries on the cached neuron graph."""
import re

import numpy as np
import pandas as pd

from . import data


class Connectome:
    """MaleCNS by default; pass `neurons` and `edges` for another connectome with the same columns (FlyWire 783)."""

    def __init__(self, mmap=False, neurons=None, edges=None):
        self.neurons = data.load_neurons() if neurons is None else neurons
        self.pre, self.post, self.w = data.load_edges(mmap=mmap) if edges is None else edges
        self.type = self.neurons["type"].fillna("untyped:" + self.neurons["superclass"]).to_numpy()
        self.n = len(self.neurons)
        self.tcode, self.tnames = pd.factorize(self.type)
        self._in_tot = np.bincount(self.post, weights=self.w, minlength=self.n)
        self._out_tot = np.bincount(self.pre, weights=self.w, minlength=self.n)
        self.type_nt = (self.neurons.assign(t=self.type).groupby("t")["consensus_nt"]
                        .agg(lambda s: s.mode().iat[0] if s.notna().any() else None))

    # -- selection
    def idx(self, pattern, column="type"):
        """Neuron indices whose `column` matches a regex (re.search)."""
        rx = re.compile(pattern)
        col = self.type if column == "type" else self.neurons[column].fillna("").to_numpy()
        return np.flatnonzero([bool(rx.search(str(v))) for v in col])

    def mask(self, idx):
        m = np.zeros(self.n, bool)
        m[idx] = True
        return m

    # -- partners
    def partners(self, src, direction="out", top=15):
        """Aggregate synapses from (out) or onto (in) a neuron set, grouped by partner type."""
        m = self.mask(src)
        if direction == "out":
            sel = m[self.pre]
            other, tot = self.post[sel], self._out_tot[src].sum()
        else:
            sel = m[self.post]
            other, tot = self.pre[sel], self._in_tot[src].sum()
        df = pd.DataFrame({"type": self.type[other], "syn": self.w[sel], "nid": other})
        g = df.groupby("type").agg(syn=("syn", "sum"), n_partners=("nid", "nunique"))
        g["frac"] = g["syn"] / max(tot, 1)
        g["nt"] = self.type_nt.reindex(g.index).to_numpy()
        return g.sort_values("syn", ascending=False).head(top)

    def input_fraction(self, dst_pattern, src_pattern):
        """Per destination type: fraction of its total input synapses coming from src."""
        src_m = self.mask(self.idx(src_pattern))
        rows = []
        for t in sorted(set(self.type[self.idx(dst_pattern)])):
            d = np.flatnonzero(self.type == t)
            sel = self.mask(d)[self.post]
            from_src = self.w[sel & src_m[self.pre]].sum()
            rows.append((t, len(d), int(from_src), int(self._in_tot[d].sum()),
                         from_src / max(self._in_tot[d].sum(), 1)))
        return (pd.DataFrame(rows, columns=["type", "n", "syn_from_src", "syn_in_total", "frac"])
                .sort_values("frac", ascending=False))

    def direct(self, src_pattern, dst_pattern):
        """Total synapses src -> dst and fraction of dst input."""
        s, d = self.idx(src_pattern), self.idx(dst_pattern)
        sel = self.mask(s)[self.pre] & self.mask(d)[self.post]
        syn = int(self.w[sel].sum())
        return {"src": src_pattern, "dst": dst_pattern, "n_src": len(s), "n_dst": len(d),
                "syn": syn, "frac_of_dst_input": syn / max(self._in_tot[d].sum(), 1)}

    def hops(self, src, max_hops=4, min_w=1):
        """BFS distance (in synaptic hops) from a neuron set; -1 = unreachable."""
        dist = np.full(self.n, -1, np.int16)
        dist[src] = 0
        keep = self.w >= min_w
        pre, post = self.pre[keep], self.post[keep]
        frontier = self.mask(src)
        for h in range(1, max_hops + 1):
            nxt = np.zeros(self.n, bool)
            nxt[post[frontier[pre]]] = True
            nxt &= dist < 0
            dist[nxt] = h
            frontier = nxt
        return dist

    def type_input_fraction(self, src_idx):
        """Series over all types: fraction of each type's input synapses that come from src."""
        src_m = self.mask(src_idx)
        tc, k = self.tcode[self.post], len(self.tnames)
        tot = np.bincount(tc, weights=self.w, minlength=k)
        s = np.bincount(tc, weights=np.where(src_m[self.pre], self.w, 0), minlength=k)
        keep = tot > 0
        return pd.Series(s[keep] / tot[keep], index=pd.Index(self.tnames[keep], name="t"))

    def two_hop(self, src_pattern, dst_pattern, top=10):
        """Rank intermediate types T by frac(T input from src) * frac(dst input from T)."""
        a = self.type_input_fraction(self.idx(src_pattern))
        b = self.partners(self.idx(dst_pattern), "in", top=10**6)["frac"]
        s = (a.reindex(b.index).fillna(0) * b).sort_values(ascending=False).head(top)
        return pd.DataFrame({"score": s, "frac_T_from_src": a.reindex(s.index),
                             "frac_dst_from_T": b.reindex(s.index),
                             "nt": self.type_nt.reindex(s.index)})
