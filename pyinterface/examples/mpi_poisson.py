# run with
# mpiexec -np 8 python3 mpi_poisson.py
#


from ngsolve import *
from ngsolve.solvers import CGSolver

# from mpi4py.MPI import COMM_WORLD as comm

import ngs_frosch
comm = ngs_frosch.comm

mesh = Mesh(unit_square.GenerateMesh(maxh=0.1, comm=comm))

print (mesh.GetNE(VOL))

fes = H1(mesh, order=1)
u,v = fes.TnT()

bfa = BilinearForm(grad(u)*grad(v)*dx + u*v*dx).Assemble()
lff = LinearForm(x*v*dx).Assemble()
gfu = GridFunction(fes)



# pre = preconditioners.Local(bfa)
# inv = CGSolver(bfa.mat, pre.mat, printrates=comm.rank==0)
# gfu.vec.data = inv * lff.vec

ngs_frosch.Solve(bfa, lff, gfu, 'ParameterList_NoPreconditioner.xml')


import pickle
outfile = open("func.pkl"+str(comm.rank), "wb")
pickle.dump(gfu, outfile)



