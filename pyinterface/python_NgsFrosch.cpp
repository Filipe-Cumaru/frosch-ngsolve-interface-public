#undef LAPACK

#include <ShyLU_DDFROSch_config.h>

#include <mpi.h>

#include <Teuchos_CommandLineProcessor.hpp>
#include <Teuchos_GlobalMPISession.hpp>
#include <Teuchos_StackedTimer.hpp>
#include <Teuchos_XMLParameterListCoreHelpers.hpp>

// Galeri::Xpetra
#include "Galeri_XpetraMaps.hpp"
#include "Galeri_XpetraMatrixTypes.hpp"
#include "Galeri_XpetraParameters.hpp"
#include "Galeri_XpetraProblemFactory.hpp"
#include "Galeri_XpetraUtils.hpp"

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
#include <Xpetra_IO.hpp>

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
// using namespace ngcomp;
namespace ngs = ngcomp;

using UN = unsigned;
using SC = double;
using LO = int;
using GO = FROSch::DefaultGlobalOrdinal;
using NO = Tpetra::KokkosClassic::DefaultNode::DefaultNodeType;

ngs::NgMPI_Comm ngcomm;

oblackholestream blackhole;
std::unique_ptr<Teuchos::GlobalMPISession> mpiSession;

PYBIND11_MODULE(ngs_frosch, m) {
  // Trilinos auxiliary variables
  const char * progname = "ngs_frosch";
  typedef const char * pchar;
  pchar ptrs[2] = { progname, nullptr };
  pchar * pptr = &ptrs[0];
  int argc = 1;
  mpiSession = std::make_unique<Teuchos::GlobalMPISession>(&argc, (char***) &pptr, &blackhole);


  // NGSolve MPI communicator.
#ifdef USE_MPI_WRAPPER
  InitMPI ();   // initialize ngsolve mpi-wrapper
  ngcomm = NG_MPI_From_Native(MPI_COMM_WORLD);
#else
  ngcomm = ngs::NgMPI_Comm(MPI_COMM_WORLD);
#endif

  m.attr("comm") = py::cast(&ngcomm);
    
    
  m.def("Solve", [](shared_ptr<ngs::BilinearForm> bfa_,
                    shared_ptr<ngs::LinearForm> lff,
                    shared_ptr<ngs::GridFunction> gfu,
                    string xmlFile)
  {
    RCP<const Comm<int>> CommWorld = DefaultPlatform::getDefaultPlatform().getComm();
    RCP<FancyOStream> out = VerboseObjectBase::getDefaultOStream();
    const GO INVALID = Teuchos::OrdinalTraits<GO>::invalid();
    UnderlyingLib xpetraLib = UseTpetra;

    // DD parameters.
    int Overlap = 2;
    int DofsPerNode = 1;
    int color = 0;

    RCP<const Comm<int>> Comm = CommWorld->split(color, CommWorld->getRank());

    // Parameter list
    // string xmlFile = "ParameterList_NoPreconditioner.xml";
    // string xmlFile = "../src/ParameterLists/ParameterList_ProblemProperties.xml";
    RCP<ParameterList> parameterList = getParametersFromXmlFile(xmlFile);
    // RCP<ParameterList> parameterList = getParametersFromXmlFile(problemParamList->get("Parameters file name", ""));
    // RCP<ParameterList> parameterList = getParametersFromXmlproblemParamList->get(   "Parameters file name", ""));

    // Parameters from the parameter list
    int Dimension = 2; // problemParamList->get("Dimension", 2);
    // Initialize a map from local to global indices for NGSolve.
    auto bfa = dynamic_pointer_cast<ngs::T_BilinearForm<double>>(bfa_);
    ngcore::Array<int> local_to_global_ngsolve;
    int num_global_dofs;
    auto fes = bfa->GetFESpace();
    fes->GetParallelDofs()->EnumerateGlobally(nullptr,
                                              local_to_global_ngsolve,
                                              num_global_dofs);

    // Map the local column indices to Xpetra global indices.
    Teuchos::Array<GO> xpetra_global_idx(local_to_global_ngsolve.Size());
    for (LO j = 0; j < xpetra_global_idx.size(); j++) {
        xpetra_global_idx[j] = local_to_global_ngsolve[j];
    }
    RCP<const Map<LO, GO, NO>> NgsolveMap = MapFactory<LO, GO, NO>::Build(xpetraLib, fes->GetNDofGlobal(), xpetra_global_idx(), 0, Comm);
    RCP<const Map<LO, GO, NO>> UniqueMap = BuildUniqueMap(NgsolveMap);

    RCP<FancyOStream> fancy = fancyOStream(rcpFromRef(cout));
    NgsolveMap->describe(*fancy, VERB_EXTREME);


    // RCP<Xpetra::Matrix<SC, LO, GO, NO>> K_repeated = Xpetra::MatrixFactory<SC, LO, GO, NO>::Build(NgsolveMap, bfa->mymatrix->GetRowIndices(0).Size() * 10);
    // RCP<Xpetra::Matrix<SC, LO, GO, NO>> K = Xpetra::MatrixFactory<SC, LO, GO, NO>::Build(UniqueMap, bfa->mymatrix->GetRowIndices(0).Size() * 10);

    ngs::Array<int> entries_per_row(bfa->mymatrix->Height());
    entries_per_row = 0;
    
    for (auto i : Range(bfa->mymatrix->Height()))
      for (auto col : bfa->mymatrix->GetRowIndices(i))
        if (fes->GetParallelDofs()->IsMasterDof(col))
          entries_per_row[i]++;

    fes->GetParallelDofs()->AllReduceDofData (entries_per_row, NG_MPI_SUM);
    int max_per_row = 0;
    for (auto num : entries_per_row)
      max_per_row = max(num, max_per_row);
    max_per_row = ngcomm.AllReduce(max_per_row, NG_MPI_MAX);
    
    RCP<Xpetra::Matrix<SC, LO, GO, NO>> K_repeated = Xpetra::MatrixFactory<SC, LO, GO, NO>::Build(NgsolveMap, max_per_row);
    RCP<Xpetra::Matrix<SC, LO, GO, NO>> K = Xpetra::MatrixFactory<SC, LO, GO, NO>::Build(UniqueMap, max_per_row);


    
    // Convert the NGSolve system matrix into a Xpetra matrix.
    for (LO i  = 0; i < local_to_global_ngsolve.Size(); i++) {
        auto ngsolve_col_idx = bfa->mymatrix->GetRowIndices(i);
        auto ngsolve_values = bfa->mymatrix->GetRowValues(i);

        Teuchos::Array<GO> xpetra_col_idx(ngsolve_col_idx.Size());
        Teuchos::Array<SC> xpetra_values(ngsolve_values.Size());
        for (LO j = 0; j < ngsolve_col_idx.Size(); j++) {
            xpetra_col_idx[j] = NgsolveMap->getGlobalElement(ngsolve_col_idx[j]);
            xpetra_values[j] = ngsolve_values[j];
        }

        K_repeated->insertGlobalValues(NgsolveMap->getGlobalElement(i),
                              xpetra_col_idx(),
                              xpetra_values());
    }

    K_repeated->fillComplete();

    RCP<Import<LO,GO,NO> > importer = ImportFactory<LO,GO,NO>::Build(K_repeated->getRowMap(),K->getRowMap());
    K->doImport(*K_repeated,*importer,INSERT);
    K->fillComplete();

    // Convert the NGSolve right-hand side into a Xpetra multi-vector.
    RCP<Xpetra::MultiVector<SC, LO, GO, NO>> rhs_repeated = MultiVectorFactory<SC, LO, GO, NO>::Build(NgsolveMap, 1);
    RCP<Xpetra::MultiVector<SC, LO, GO, NO>> rhs = MultiVectorFactory<SC, LO, GO, NO>::Build(UniqueMap, 1);
    for (LO i = 0; i < local_to_global_ngsolve.Size(); i++) {
        rhs_repeated->replaceGlobalValue(NgsolveMap->getGlobalElement(i), 0, lff->GetVector().FV<double>()[i]);
    }
    rhs->doImport(*rhs_repeated, *importer, INSERT);

    // Thyra wrappers
    RCP<Xpetra::MultiVector<SC, LO, GO, NO>> xSolution = MultiVectorFactory<SC, LO, GO, NO>::Build(UniqueMap, 1);
    xSolution->putScalar(ScalarTraits<SC>::zero());

    CrsMatrixWrap<SC, LO, GO, NO> &crsWrapK = dynamic_cast<CrsMatrixWrap<SC, LO, GO, NO> &>(*K);
    RCP<const LinearOpBase<SC>> K_thyra = ThyraUtils<SC, LO, GO, NO>::toThyra(crsWrapK.getCrsMatrix());
    RCP<MultiVectorBase<SC>> thyraX = rcp_const_cast<MultiVectorBase<SC>>(ThyraUtils<SC, LO, GO, NO>::toThyraMultiVector(xSolution));
    RCP<const MultiVectorBase<SC>> thyraB = ThyraUtils<SC, LO, GO, NO>::toThyraMultiVector(rhs);

    RCP<ParameterList> plList = sublist(parameterList, "Preconditioner Types");
    sublist(plList, "FROSch")->set("Dimension", Dimension);
    sublist(plList, "FROSch")->set("Overlap", Overlap);
    sublist(plList, "FROSch")->set("Repeated Map", NgsolveMap);

    string DofOrderingString = "NodeWise";
    sublist(plList, "FROSch")->set("DofOrdering", DofOrderingString);
    sublist(plList, "FROSch")->set("DofsPerNode", DofsPerNode);

    Comm->barrier();
    if (Comm->getRank() == 0) {
        cout << "##################\n# Parameter List #\n##################" << endl;
        parameterList->print(cout);
        cout << endl;
    }

    Comm->barrier();
    if (Comm->getRank() == 0)
        cout << "###################################\n# Stratimikos LinearSolverBuilder #\n###################################\n"
             << endl;
    Stratimikos::LinearSolverBuilder<SC> linearSolverBuilder;
    Stratimikos::enableFROSch<LO, GO, NO>(linearSolverBuilder);
    linearSolverBuilder.setParameterList(parameterList);

    Comm->barrier();
    if (Comm->getRank() == 0)
        cout << "######################\n# Thyra PrepForSolve #\n######################\n"
             << endl;

    RCP<LinearOpWithSolveFactoryBase<SC>> lowsFactory =
        linearSolverBuilder.createLinearSolveStrategy("");

    lowsFactory->setOStream(out);
    lowsFactory->setVerbLevel(VERB_HIGH);

    Comm->barrier();
    if (Comm->getRank() == 0)
        cout << "###########################\n# Thyra LinearOpWithSolve #\n###########################" << endl;

    RCP<LinearOpWithSolveBase<SC>> lows =
        linearOpWithSolve(*lowsFactory, K_thyra);

    Comm->barrier();
    if (Comm->getRank() == 0)
        cout << "\n#########\n# Solve #\n#########" << endl;
    SolveStatus<SC> status =
        solve<SC>(*lows, Thyra::NOTRANS, *thyraB, thyraX.ptr());

    Comm->barrier();
    if (Comm->getRank() == 0)
        cout << "\n#############\n# Finished! #\n#############" << endl;
    
    // Set the entries of the grid function to the solution vector.
    RCP<Import<LO,GO,NO> > solutionImporter = ImportFactory<LO,GO,NO>::Build(K->getRowMap(), K_repeated->getRowMap());
    RCP<Xpetra::MultiVector<SC, LO, GO, NO>> sol_repeated = MultiVectorFactory<SC, LO, GO, NO>::Build(NgsolveMap, 1);
    sol_repeated->doImport(*xSolution, *solutionImporter, INSERT);
    for (LO i = 0; i < local_to_global_ngsolve.Size(); i++) {
        gfu->GetVector(0).FV<double>()[i] = sol_repeated->getData(0)[i];
    }
  });
}


