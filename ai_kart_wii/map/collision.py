"""Spatial queries over GameManager.Tools reconstructed static KCL triangles.
Not a substitute for the game's swept-sphere physics or dynamic objects.
"""
from collections import defaultdict
import numpy as np
from ai_kart_wii.geometry import Vec3
from ai_kart_wii.map.interface import CollisionHit

class TriangleCollision:
    def __init__(self, vertices, normals, flags, cell=2048):
        self.v = np.asarray(vertices, dtype=float).reshape(-1,3,3)
        self.n = np.asarray(normals, dtype=float).reshape(-1,3)
        self.flags = np.asarray(flags, dtype=int)
        self.cell = cell
        self.grid = defaultdict(list)
        self.large = []
        for i, tri in enumerate(self.v):
            lo = np.floor(tri[:,[0,2]].min(axis=0)/cell).astype(int)
            hi = np.floor(tri[:,[0,2]].max(axis=0)/cell).astype(int)
            if np.prod(hi-lo+1)>256:
                self.large.append(i); continue
            for x in range(lo[0],hi[0]+1):
                for z in range(lo[1],hi[1]+1): self.grid[x,z].append(i)

    def query(self, position: Vec3, max_drop=3000, above=100):
        """Highest upward-facing triangle below/near position, bounded vertical ray."""
        ids = self.grid.get((int(np.floor(position.x/self.cell)),int(np.floor(position.z/self.cell))),[]) + self.large
        if not ids: return None
        ids=np.asarray(ids); a,b,c=self.v[ids].transpose(1,0,2)
        u=b-a; v=c-a; px=position.x-a[:,0]; pz=position.z-a[:,2]
        det=u[:,0]*v[:,2]-u[:,2]*v[:,0]
        valid=(np.abs(det)>1e-8)&(self.n[ids,1]>1e-5)
        safe=np.where(valid,det,1)
        s=(px*v[:,2]-pz*v[:,0])/safe; t=(u[:,0]*pz-u[:,2]*px)/safe
        h=a[:,1]+s*u[:,1]+t*v[:,1]
        valid &= (s>=-1e-6)&(t>=-1e-6)&(s+t<=1+1e-6)&(h<=position.y+above)&(h>=position.y-max_drop)
        if not valid.any(): return None
        j=int(np.argmax(np.where(valid,h,-np.inf))); i=ids[j]; raw=int(self.flags[i]); n=self.n[i]
        return CollisionHit(raw&31,(raw>>5)&7,float(h[j]),Vec3(*map(float,n)),raw)

    def raycast(self, origin: Vec3, direction: Vec3, distance: float):
        """Nearest static triangle hit along a finite 3-D ray; includes walls.
        Two-sided geometric intersection, not game collision filtering.
        Returns (distance, CollisionHit) or None.
        """
        d=np.asarray(direction.as_tuple(),dtype=float); length=np.linalg.norm(d)
        if length<1e-9 or distance<=0: return None
        d/=length; o=np.asarray(origin.as_tuple()); end=o+d*distance
        lo=np.floor(np.minimum(o,end)[[0,2]]/self.cell).astype(int)
        hi=np.floor(np.maximum(o,end)[[0,2]]/self.cell).astype(int)
        ids=set(self.large)
        for x in range(lo[0],hi[0]+1):
            for z in range(lo[1],hi[1]+1): ids.update(self.grid.get((x,z),()))
        if not ids: return None
        ids=np.array(sorted(ids)); a,b,c=self.v[ids].transpose(1,0,2)
        e1=b-a; e2=c-a; p=np.cross(d,e2); det=np.sum(e1*p,axis=1)
        valid=np.abs(det)>1e-8; inv=1/np.where(valid,det,1)
        t=o-a; u=np.sum(t*p,axis=1)*inv; q=np.cross(t,e1); v=q@d*inv
        along=np.sum(e2*q,axis=1)*inv
        valid &= (u>=-1e-6)&(v>=-1e-6)&(u+v<=1+1e-6)&(along>=1e-5)&(along<=distance)
        if not valid.any(): return None
        j=int(np.argmin(np.where(valid,along,np.inf))); i=ids[j]; raw=int(self.flags[i]); n=self.n[i]
        return float(along[j]),CollisionHit(raw&31,(raw>>5)&7,float((o+d*along[j])[1]),Vec3(*map(float,n)),raw)

    @classmethod
    def from_dotnet(cls, kcl):
        from GameManager.Tools.TrackFormats import KclTriangleDecoder
        triangles=KclTriangleDecoder.Decode(kcl).Triangles
        def xyz(v): return (float(v.X),float(v.Y),float(v.Z))
        v=[]; n=[]; f=[]
        for t in triangles:
            v.append([xyz(t.A),xyz(t.B),xyz(t.C)]); n.append(xyz(t.FaceNormal)); f.append(int(t.Collision.Raw))
        if not v: raise ValueError('KCL has no decoded triangles')
        return cls(v,n,f)
