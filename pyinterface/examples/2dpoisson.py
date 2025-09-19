# run with
# mpiexec -np N python3 2dpoisson.py
# replace N with the number of processes you want to use

from ngsolve import *
import ngs_frosch
import pickle

comm = ngs_frosch.comm


def main():
    global comm

    if comm.rank == 0:
        ngmesh = unit_square.GenerateMesh(maxh=0.1)
        mesh = Mesh(ngmesh.Distribute(comm))
    else:
        mesh = Mesh(netgen.meshing.Mesh.Receive(comm))

    fes = H1(mesh, order=1, dirichlet=".*")
    u, v = fes.TnT()

    bfa = BilinearForm(grad(u) * grad(v) * dx).Assemble()
    lff = LinearForm(v * dx).Assemble()
    gfu = GridFunction(fes)

    dofs_per_node = 1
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
