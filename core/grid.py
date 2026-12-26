import numpy as np


class Grid:
    def __init__(self, c):
        self.shape = c["CART"]
        self.n = int(np.prod(self.shape))
        self.size = np.array([c[k] for k in ("DX", "DY", "DZ")])
        self.volume = np.full(self.n, self.size.prod())
        cells = np.arange(self.n).reshape(self.shape, order="F")
        self.xyz = (np.array(np.unravel_index(np.arange(self.n), self.shape,
                                              order="F")).T + .5) * self.size
        self.xyz[:, 2] += c["TOP"]
        self.ntg = c.get("NETGROSS", 1.)
        self.thickness = np.full(self.n, self.size[2])
        if "LAYER_DZ" in c:
            h = c["LAYER_DZ"]
            if len(h) != self.shape[2] or min(h) <= 0:
                raise ValueError("Expected positive thickness per layer")
            k = np.arange(self.n)//(self.shape[0]*self.shape[1])
            self.thickness = h[k]
            self.volume = self.size[0]*self.size[1]*self.thickness
            self.xyz[:, 2] = c["TOP"]+(h.cumsum()-.5*h)[k]
        self.depth = self.xyz[:, 2]

        def field(key):
            a = np.asarray(c[key], dtype=float)
            if a.ndim == 0:
                return np.full(self.n, a.item())
            if a.shape not in (self.shape, (self.n,)):
                raise ValueError(f"{key} requires shape {self.shape} or ({self.n},)")
            return a.ravel(order="F")

        self.por = field("POR")
        self.perm = np.column_stack([field("PERM"+d) for d in "IJK"])
        if not (np.all((self.por > 0) & (self.por <= 1)) and np.all(self.perm > 0)):
            raise ValueError("Require 0 < POR <= 1 and positive permeability")
        self.pv = self.volume * self.por * self.ntg
        edges, trans = [], []
        for axis, length in enumerate(self.size):
            layers = np.moveaxis(cells, axis, 0)
            i, j = layers[:-1].ravel(), layers[1:].ravel()
            k = self.perm[:, axis]
            edges.append(np.vstack((i, j)))
            if axis == 2:
                distance = self.thickness/k
                trans.append(2*self.size[0]*self.size[1]/(distance[i]+distance[j]))
            else:
                trans.append(2 / (1/k[i] + 1/k[j]) * self.volume[i]*self.ntg/length**2)
        self.edge_index = np.hstack(edges)
        self.cell_i, self.cell_j = self.edge_index
        self.transmissibility = np.concatenate(trans)
        self.dz = self.depth[self.cell_i] - self.depth[self.cell_j]
