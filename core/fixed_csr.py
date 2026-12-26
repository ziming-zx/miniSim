"""One scalar CSR layout for a fixed multi-component grid and its well couplings."""
import numpy as np
from scipy.sparse import csr_matrix
from .accelerated import lib


class FixedCSR:
    def __init__(self,grid,wells=(),nv=3,*,portable=False):
        if nv < 2 or (not portable and nv not in (2,3)):
            raise ValueError("Expected 2 or 3 components")
        self.nv=nv
        self.zeros=np.zeros((grid.n,nv,nv))
        n=grid.n
        i,j=grid.cell_i,grid.cell_j
        cells=np.arange(n)
        if grid.edge_index.shape!=(2,len(i)) or not np.issubdtype(grid.edge_index.dtype,np.integer):
            raise ValueError("Invalid edge list")
        if np.any(grid.edge_index<0) or np.any(grid.edge_index>=n):
            raise ValueError("Invalid cell index")
        self.edges=np.ascontiguousarray(grid.edge_index,np.int64)
        self.native=lib is not None and not portable
        # Sort unique (row cell, column cell) pairs including dense well blocks.
        i,j=self.edges
        pairs=[cells*(n+1),i*n+j,j*n+i]
        for w in wells:
            if (np.any(w.cells<0) or np.any(w.cells>=n)
                    or np.unique(w.cells).size!=w.cells.size):
                raise ValueError("Invalid completion cells")
            pairs.append((w.cells[:,None]*n+w.cells).ravel())
        keys,loc=np.unique(np.concatenate(pairs),return_inverse=True)
        loc=loc.ravel()
        if len(np.unique(np.minimum(i,j)*n+np.maximum(i,j)))!=len(i) or np.any(i==j):
            raise ValueError("Expected distinct grid faces")
        row,col=np.divmod(keys,n)
        count=np.bincount(row,minlength=n)
        ptr=np.r_[0,np.cumsum(count)].astype(np.int32)
        self.ptr,self.col=ptr,col.astype(np.int32)
        # Map each block entry to the exact scalar CSR slot.
        ar=np.arange(nv)
        slot=(nv*nv*ptr[row]+nv*(np.arange(len(row))-ptr[row]))[:,None,None]
        self.slots=(slot+nv*count[row,None,None]*ar[:,None]+ar).astype(np.int32)
        indices=np.empty(len(keys)*nv*nv,np.int32)
        indices[self.slots]=col[:,None,None]*nv+ar
        indptr=np.r_[0,np.cumsum(np.repeat(nv*count,nv))].astype(np.int32)
        self.J=csr_matrix((np.zeros(len(indices)),indices,indptr),shape=(nv*n,nv*n))
        if not portable:
            self.J.block_layout=self
            self.blocks=np.empty(self.slots.shape)
            self.lu=np.empty_like(self.blocks)
        self.diagonal=np.ascontiguousarray(loc[:n],dtype=np.int32)
        self.last_flags=None
        groups=np.split(loc,np.cumsum([len(p) for p in pairs])[:-1])
        self.diag,self.ij,self.ji=(self.slots[g] for g in groups[:3])
        self.well=[]
        for group,w in zip(groups[3:],wells):
            m=len(w.cells)*nv
            self.well.append(self.slots[group].reshape(m//nv,m//nv,nv,nv).transpose(0,2,1,3).reshape(m,m))

    def water_faces(self,grid,head,p,rho,drho,mob,dm,residual,diag):
        grad=np.zeros_like(dm)
        grad[:,:,0]=drho
        return self.assemble_faces(grid,head,np.broadcast_to(p[:,None],rho.shape),
            self.zeros,rho,grad,mob,dm,self.zeros[:,0,0],self.zeros[:,0],residual,diag,())

    def assemble_faces(self,grid,head,press,dpress,rho,drho,mob,dm,rs,drs,residual,diag,coupling):
        n=grid.n
        ne=self.edges.shape[1]
        fields=[head,grid.transmissibility,press,dpress,rho,drho,mob,dm,rs,drs]
        arrays=[np.ascontiguousarray(a,dtype=np.float64) for a in fields]
        nv=self.nv
        m=n*nv
        if [a.size for a in arrays]!=[ne,ne,m,m*nv,m,m*nv,m,m*nv,n,m]:
            raise ValueError("Unexpected flux array sizes")
        if not (residual.flags.c_contiguous and residual.dtype==np.float64 and residual.size==m):
            raise ValueError("Invalid residual")
        a=self.J.data
        a.fill(0)
        a[self.diag]=diag
        buffers=[self.edges,*arrays,residual,a,self.diag,self.ij,self.ji]
        lib.faces_v2(ne,*(x.ctypes.data for x in buffers),nv)
        return self.add_wells(coupling)

    def update(self,grid,diag,left,right,coupling):
        np.add.at(diag,grid.cell_i,left)
        np.add.at(diag,grid.cell_j,-right)
        a=self.J.data
        a.fill(0)
        a[self.diag]=diag
        a[self.ij]=right
        a[self.ji]=-left
        return self.add_wells(coupling)

    def add_wells(self,coupling):
        a=self.J.data
        for slots,values in zip(self.well,coupling):
            a[slots]+=values
        return self.J
