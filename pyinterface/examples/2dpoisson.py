# run with
# mpiexec -np N python3 2dpoisson.py
# replace N with the number of processes you want to use

from ngsolve import *
import ngs_frosch
import pickle

comm = ngs_frosch.comm


def main():
    global comm

    mesh = Mesh(unit_square.GenerateMesh(maxh=0.1, comm=comm))

    fes = H1(mesh, order=1)
    u, v = fes.TnT()

    bfa = BilinearForm(grad(u) * grad(v) * dx + u * v * dx).Assemble()
    lff = LinearForm(x * v * dx).Assemble()
    gfu = GridFunction(fes)

    ngs_frosch.Solve(
        bfa, lff, gfu, "./ParameterLists/ParameterList_OneLevelPreconditioner.xml"
    )

    outfile = open(f"func{comm.rank}.pkl", "wb")
    pickle.dump(gfu, outfile)


if __name__ == "__main__":
    main()
