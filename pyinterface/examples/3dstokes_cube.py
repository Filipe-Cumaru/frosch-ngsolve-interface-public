# run with
# mpiexec -np N python3 3dpoisson.py
# replace N with the number of processes you want to use

from ngsolve import *
import ngs_frosch
import pickle

comm = ngs_frosch.comm


def main():
    global comm

    if comm.rank == 0:
        ngmesh = unit_cube.GenerateMesh(maxh=0.1)
        mesh = Mesh(ngmesh.Distribute(comm))
    else:
        mesh = Mesh(netgen.meshing.Mesh.Receive(comm))

    fesp = L2(mesh, order=0)
    fes = VectorH1(mesh, order=2, dirichlet=".*")
    u, v = fes.TnT()

    eps_inv = 1e4
    bfa = BilinearForm(
        InnerProduct(Grad(u), Grad(v)) * dx
        + eps_inv * Interpolate(div(u), fesp) * div(v) * dx
    )
    bfa.Assemble()
    lff = LinearForm((x - 0.5) * v[1] * dx).Assemble()

    gfu = GridFunction(fes)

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
