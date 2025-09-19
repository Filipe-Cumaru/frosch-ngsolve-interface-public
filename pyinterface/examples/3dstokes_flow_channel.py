# run with
# mpiexec -np N python3 3dpoisson.py
# replace N with the number of processes you want to use

from ngsolve import *
from netgen.occ import *
import ngs_frosch
import pickle

comm = ngs_frosch.comm


def main():
    global comm

    if comm.rank == 0:
        box = Box((0, 0, 0), (2.5, 0.41, 0.41))
        box.faces.name = "wall"
        box.faces.Min(X).name = "inlet"
        box.faces.Max(X).name = "outlet"
        cyl = Cylinder((0.5, 0.2, 0), Z, h=0.41, r=0.05)
        cyl.faces.name = "cyl"
        shape = box - cyl
        ngmesh = shape.GenerateMesh(maxh=0.1).Curve(3).ngmesh
        mesh = Mesh(ngmesh.Distribute(comm))
    else:
        mesh = Mesh(netgen.meshing.Mesh.Receive(comm))

    fesp = L2(mesh, order=0)
    fes = VectorH1(mesh, order=2, dirichlet="wall|inlet|cyl")
    u, v = fes.TnT()

    eps_inv = 1e4
    bfa = BilinearForm(
        InnerProduct(Grad(u), Grad(v)) * dx
        + eps_inv * Interpolate(div(u), fesp) * div(v) * dx
    )
    bfa.Assemble()
    lff = LinearForm(v[1] * dx).Assemble()

    gfu = GridFunction(fes)
    uin = (6 * y * (0.41 - y) * z * (0.41 - z) / (0.41**2), 0, 0)
    gfu.Set(uin, definedon=mesh.Boundaries("inlet"))

    dofs_per_node = 3
    ngs_frosch.Solve(
        bfa,
        lff,
        gfu,
        "./ParameterLists/ParameterList_OneLevelPreconditioner.xml",
        dofs_per_node,
        fes.FreeDofs(),
    )

    outfile = open(f"func{comm.rank}.pkl", "wb")
    pickle.dump(gfu, outfile)


if __name__ == "__main__":
    main()
