# run with
# mpiexec -np N python3 3delasticity.py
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

    fes = VectorH1(mesh, order=1, dirichlet=".*")
    u, v = fes.TnT()

    # Strain tensors
    eps_u, eps_v = Sym(Grad(u)), Sym(Grad(v))

    # Young modulus and Poisson ratio
    E, nu = 1.0, 0.3

    # Lamé parameters
    Lambda, Mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))

    # Stress tensor
    sigma_u = Lambda * Trace(eps_u) * Id(3) + 2 * Mu * eps_u

    bfa = BilinearForm(InnerProduct(sigma_u, eps_v) * dx).Assemble()
    force = CF((1, 1, 1))
    lff = LinearForm(force * v * dx).Assemble()

    dofs_per_node = 3
    gfu = GridFunction(fes)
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
