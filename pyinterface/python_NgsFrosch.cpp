#undef LAPACK

#include <ShyLU_DDFROSch_config.h>

#include <mpi.h>

#include <Teuchos_CommandLineProcessor.hpp>
#include <Teuchos_GlobalMPISession.hpp>
#include <Teuchos_XMLParameterListCoreHelpers.hpp>
#include <Teuchos_StackedTimer.hpp>

// Thyra includes
#include <Thyra_LinearOpWithSolveBase.hpp>
#include <Thyra_LinearOpWithSolveFactoryHelpers.hpp>
#include <Thyra_SolveSupportTypes.hpp>
#include <Thyra_TpetraLinearOp.hpp>
#include <Thyra_TpetraMultiVector.hpp>
#include <Thyra_TpetraThyraWrappers.hpp>
#include <Thyra_TpetraVector.hpp>
#include <Thyra_VectorBase.hpp>
#include <Thyra_VectorStdOps.hpp>
#ifdef HAVE_SHYLU_DDFROSCH_EPETRA
#include <Thyra_EpetraLinearOp.hpp>
#endif
#include <Thyra_VectorSpaceBase_decl.hpp>
#include <Thyra_VectorSpaceBase_def.hpp>

#include <Tpetra_Core.hpp>

// Xpetra include
#include <Xpetra_CrsMatrixWrap.hpp>
#include <Xpetra_DefaultPlatform.hpp>
#ifdef HAVE_SHYLU_DDFROSCH_EPETRA
#include <Xpetra_EpetraCrsMatrix.hpp>
#endif
#include <Xpetra_Parameters.hpp>

// FROSCH thyra includes
#include "Thyra_FROSchFactory_def.hpp"
#include "Thyra_FROSchLinearOp_def.hpp"
#include <FROSch_Tools_def.hpp>

// Stratimikos includes
#include <Stratimikos_FROSch_def.hpp>

#include <comp.hpp>
#include <python_comp.hpp>

#ifdef USE_MPI_WRAPPER
#include <core/ng_mpi_native.hpp>
#endif

using namespace Teuchos;
using namespace Xpetra;
using namespace FROSch;
using namespace Thyra;
namespace ngs = ngcomp;

using UN = unsigned;
using SC = double;
using LO = int;
using GO = FROSch::DefaultGlobalOrdinal;
using NO = Tpetra::KokkosClassic::DefaultNode::DefaultNodeType;

ngs::NgMPI_Comm ngcomm;

oblackholestream blackhole;
std::unique_ptr<Teuchos::GlobalMPISession> mpiSession;

PYBIND11_MODULE(ngs_frosch, m)
{
    // Trilinos auxiliary variables
    const GO INVALID = Teuchos::OrdinalTraits<GO>::invalid();
    const char *progname = "ngs_frosch";
    typedef const char *pchar;
    pchar ptrs[2] = {progname, nullptr};
    pchar *pptr = &ptrs[0];
    int argc = 1;
    mpiSession = std::make_unique<Teuchos::GlobalMPISession>(&argc,
                                                             (char ***)&pptr,
                                                             &blackhole);

    // NGSolve MPI communicator.
#ifdef USE_MPI_WRAPPER
    InitMPI(); // initialize ngsolve mpi-wrapper
    ngcomm = NG_MPI_From_Native(MPI_COMM_WORLD);
#else
    ngcomm = ngs::NgMPI_Comm(MPI_COMM_WORLD);
#endif

    m.attr("comm") = py::cast(&ngcomm);

    m.def("Solve", [](shared_ptr<ngs::BilinearForm> bfa_,
                      shared_ptr<ngs::LinearForm> lff,
                      shared_ptr<ngs::GridFunction> gfu,
                      string xmlFile,
                      int numDofsPerNode,
                      shared_ptr<ngcore::BitArray> freeDofs = nullptr,
                      bool verbose = false)
    {
        UnderlyingLib xpetraLib = UseTpetra;
        RCP<FancyOStream> out = VerboseObjectBase::getDefaultOStream();
        out->setOutputToRootOnly(1);
        
        // Parameter list
        RCP<ParameterList> parameterList = Teuchos::getParametersFromXmlFile(xmlFile);
        
        // Create a sub-communicator excluding the rank 0 process.
        // This is necessary because rank 0 does not own any dofs, thus resulting
        // in an empty subdomain in FROSch.
        RCP<const Comm<int>> commWorld = DefaultPlatform::getDefaultPlatform().getComm();
        int color = commWorld->getRank() == 0 ? 0 : 1;
        RCP<const Comm<int>> subComm = commWorld->split(color, 0);

        // Initialize a map from local to global indices for NGSolve.
        auto bfa = dynamic_pointer_cast<ngs::T_BilinearForm<double>>(bfa_);
        ngcore::Array<int> ngsLocalToGlobal;
        int numGlobalDofs;
        auto fes = bfa->GetFESpace();
        fes->GetParallelDofs()->EnumerateGlobally(nullptr,
                                                  ngsLocalToGlobal,
                                                  numGlobalDofs);

        // Get the number of entries per row in the NGSolve matrix.
        ngs::Array<int> entriesPerRow(bfa->mymatrix->Height());
        entriesPerRow = 0;
        for (auto i : Range(bfa->mymatrix->Height()))
            for (auto col : bfa->mymatrix->GetRowIndices(i))
                if (fes->GetParallelDofs()->IsMasterDof(col))
                    entriesPerRow[i]++;
        fes->GetParallelDofs()->AllReduceDofData(entriesPerRow, NG_MPI_SUM);

        // Get the maximum number of entries per row across all processes.
        int maxPerRow = 0;
        for (auto num : entriesPerRow)
            maxPerRow = max(num, maxPerRow);
        maxPerRow = ngcomm.AllReduce(maxPerRow, NG_MPI_MAX);

        if (color != 0) {
            // Initialize the local to global maps for each dof component.
            // dofsMaps is a # dofs per node x # vertices array in which the i-th row
            // maps the local indices of the i-th component to the global ones.
            Teuchos::Array<Teuchos::Array<GO>> dofComponents(numDofsPerNode);
            size_t numLocalDofs = fes->GetNDof();
            for (unsigned j = 0; j < numDofsPerNode; j++) {
                dofComponents[j] = Teuchos::Array<GO>(numLocalDofs / numDofsPerNode);
            }

            int dim = fes->GetMeshAccess()->GetDimension();
            ngfem::NODE_TYPE nodeTypes[4] = {ngfem::NT_VERTEX,
                                             ngfem::NT_EDGE,
                                             ngfem::NT_FACE,
                                             ngfem::NT_CELL};
            ngs::Array<int> localDofs;
            for (ngfem::NODE_TYPE nodeType : nodeTypes) {
                for (ngfem::NodeId n : fes->GetMeshAccess()->Nodes(nodeType)) {
                    fes->GetDofNrs(n, localDofs);
                    if (localDofs.Size() > 0) {
                        for (unsigned j = 0; j < numDofsPerNode; j++) {
                            dofComponents[j][localDofs[0]] = ngsLocalToGlobal[localDofs[j]];
                        }
                    }
                }
            }

            Teuchos::ArrayRCP<RCP<const Map<LO, GO, NO>>> dofsMaps =
                Teuchos::ArrayRCP<RCP<const Map<LO, GO, NO>>>(numDofsPerNode);
            for (unsigned j = 0; j < numDofsPerNode; j++) {
                dofsMaps[j] = Xpetra::MapFactory<LO, GO, NO>::Build(xpetraLib,
                                                                    Teuchos::OrdinalTraits<GO>::invalid(),
                                                                    dofComponents[j](),
                                                                    0,
                                                                    subComm);
            }

            // Convert the NGSolve array of indices into a Teuchos array.
            Teuchos::Array<GO> xpetraGlobalIdx(ngsLocalToGlobal.Size());
            for (LO j = 0; j < xpetraGlobalIdx.size(); j++) {
                xpetraGlobalIdx[j] = ngsLocalToGlobal[j];
            }

            // Initialize the Xpetra map equivalent to the NGSolve local to global index mapping.
            // This map is the same as the repeated map in FROSch, i.e., the dofs
            // on the interface of the subdomains are repeated on each rank.
            RCP<Map<LO, GO, NO>> ngsMap = Xpetra::MapFactory<LO, GO, NO>::Build(xpetraLib,
                                                                                fes->GetNDofGlobal(),
                                                                                xpetraGlobalIdx(),
                                                                                0,
                                                                                subComm);

            // Build a unique map from the repeated map.
            RCP<const Map<LO, GO, NO>> uniqueMap = FROSch::BuildUniqueMap(ngsMap.getConst());

            // Identify the Dirichlet boundary dofs so they can be eliminated from
            // the interface entities in FROSch.
            Teuchos::ArrayRCP<GO> dirichletBoundaryDofs;
            if (freeDofs) {
                dirichletBoundaryDofs = Teuchos::ArrayRCP<GO>(freeDofs->Size() - freeDofs->NumSet());
                size_t counter = 0;
                for (LO i = 0; i < freeDofs->Size(); i++) {
                    if (!freeDofs->Test(i)) {
                        dirichletBoundaryDofs[counter++] = ngsMap->getGlobalElement(i);
                    }
                }
            }

            // Convert the NGSolve system matrix and RHS to Xpetra objects.
            RCP<Xpetra::Matrix<SC, LO, GO, NO>> K_repeated = Xpetra::MatrixFactory<SC, LO, GO, NO>::Build(ngsMap,
                                                                                                          maxPerRow);
            RCP<Xpetra::MultiVector<SC, LO, GO, NO>> rhsRepeated = MultiVectorFactory<SC, LO, GO, NO>::Build(ngsMap, 1);
            for (LO i = 0; i < ngsLocalToGlobal.Size(); i++) {
                auto ngsColIdx = bfa->mymatrix->GetRowIndices(i);
                auto ngsValues = bfa->mymatrix->GetRowValues(i);
                Teuchos::Array<GO> xpetraColIdx;
                Teuchos::Array<SC> xpetraValues;
                SC rhsValue = lff->GetVector().FV<double>()[i];

                if (freeDofs && !freeDofs->Test(i)) {
                    // If Dirichlet dof, set the corresponding row to zero
                    // except for the diagonal entry, which is set to 1.
                    xpetraColIdx.push_back(ngsMap->getGlobalElement(i));
                    xpetraValues.push_back(1.0);

                    // The RHS entry is set to the Dirichlet BC value.
                    rhsValue = gfu->GetVector().FV<double>()[i];
                } else {
                    for (LO j = 0; j < ngsColIdx.Size(); j++) {
                        if (freeDofs && !freeDofs->Test(ngsColIdx[j])) {
                            // If the column corresponds to a Dirichlet dof,
                            // subtract the corresponding value from the RHS.
                            SC bcValue = gfu->GetVector().FV<double>()[ngsColIdx[j]];
                            rhsValue -= ngsValues[j] * bcValue;
                        } else {
                            xpetraColIdx.push_back(ngsMap->getGlobalElement(ngsColIdx[j]));
                            xpetraValues.push_back(ngsValues[j]);
                        }
                    }
                }

                K_repeated->insertGlobalValues(ngsMap->getGlobalElement(i),
                                               xpetraColIdx(),
                                               xpetraValues());
                rhsRepeated->replaceGlobalValue(ngsMap->getGlobalElement(i),
                                                0,
                                                rhsValue);

            }
            K_repeated->fillComplete();
            
            // Redistribute the rows of the NGSolve matrix and RHS according to
            // the unique map.
            RCP<Xpetra::Matrix<SC, LO, GO, NO>> K = Xpetra::MatrixFactory<SC, LO, GO, NO>::Build(uniqueMap, maxPerRow);
            RCP<Export<LO, GO, NO>> exporter = Xpetra::ExportFactory<LO, GO, NO>::Build(ngsMap, uniqueMap);
            K->doExport(*K_repeated, *exporter, ADD);
            K->fillComplete();

            RCP<Xpetra::MultiVector<SC, LO, GO, NO>> rhs = MultiVectorFactory<SC, LO, GO, NO>::Build(uniqueMap, 1);
            rhs->doExport(*rhsRepeated, *exporter, ADD);

            // Thyra wrappers
            RCP<Xpetra::MultiVector<SC, LO, GO, NO>> xSolution = MultiVectorFactory<SC, LO, GO, NO>::Build(uniqueMap, 1);
            xSolution->putScalar(ScalarTraits<SC>::zero());
            CrsMatrixWrap<SC, LO, GO, NO> &crsWrapK = dynamic_cast<CrsMatrixWrap<SC, LO, GO, NO> &>(*K);
            RCP<const LinearOpBase<SC>> K_thyra = ThyraUtils<SC, LO, GO, NO>::toThyra(crsWrapK.getCrsMatrix());
            RCP<MultiVectorBase<SC>> thyraX = rcp_const_cast<MultiVectorBase<SC>>(ThyraUtils<SC, LO, GO, NO>::toThyraMultiVector(xSolution));
            RCP<const MultiVectorBase<SC>> thyraB = ThyraUtils<SC, LO, GO, NO>::toThyraMultiVector(rhs);

            RCP<ParameterList> plList = sublist(parameterList, "Preconditioner Types");
            sublist(plList, "FROSch")->set("Dimension", dim);
            sublist(plList, "FROSch")->set("Repeated Map", ngsMap);
            sublist(plList, "FROSch")->set("DofOrdering", "Custom");
            sublist(plList, "FROSch")->set("DofsPerNode", numDofsPerNode);
            sublist(plList, "FROSch")->set("Dofs Maps", dofsMaps);
            sublist(plList, "FROSch")->set("Dirichlet Boundary Dofs", dirichletBoundaryDofs);

            RCP<StackedTimer> stackedTimer;
            if (verbose) {
                subComm->barrier();
                stackedTimer = rcp(new StackedTimer("FROSch NGSolve"));
                TimeMonitor::setStackedTimer(stackedTimer);
            }

            Stratimikos::LinearSolverBuilder<SC> linearSolverBuilder;
            Stratimikos::enableFROSch<LO, GO, NO>(linearSolverBuilder);
            linearSolverBuilder.setParameterList(parameterList);

            RCP<LinearOpWithSolveFactoryBase<SC>> lowsFactory = linearSolverBuilder.createLinearSolveStrategy("");

            lowsFactory->setOStream(out);
            lowsFactory->setVerbLevel(VERB_HIGH);

            RCP<LinearOpWithSolveBase<SC>> lows = linearOpWithSolve(*lowsFactory,
                                                                    K_thyra);

            SolveStatus<SC> status = solve<SC>(*lows,
                                               Thyra::NOTRANS,
                                               *thyraB,
                                               thyraX.ptr());

            if (verbose) {
                subComm->barrier();
                stackedTimer->stop("FROSch NGSolve");
                StackedTimer::OutputOptions options;
                options.output_fraction = options.output_histogram = options.output_minmax = true;
                stackedTimer->report(*out, subComm, options);
            }

            // Copy the solution back to the grid function.
            RCP<Import<LO, GO, NO>> solutionImporter = ImportFactory<LO, GO, NO>::Build(uniqueMap,
                                                                                        ngsMap);
            RCP<Xpetra::MultiVector<SC, LO, GO, NO>> solRepeated = MultiVectorFactory<SC, LO, GO, NO>::Build(ngsMap, 1);
            solRepeated->doImport(*xSolution, *solutionImporter, INSERT);
            for (LO i = 0; i < ngsLocalToGlobal.Size(); i++) {
                gfu->GetVector(0).FV<double>()[i] = solRepeated->getData(0)[i];
            }
        }
    },
    py::arg("bfa"),
    py::arg("lff"),
    py::arg("gfu"),
    py::arg("xmlFile"),
    py::arg("numDofsPerNode"),
    py::arg("freeDofs") = nullptr,
    py::arg("verbose") = false);
}
