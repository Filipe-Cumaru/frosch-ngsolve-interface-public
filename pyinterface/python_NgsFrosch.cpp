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

using namespace Teuchos;
using namespace Xpetra;
using namespace FROSch;
using namespace Thyra;
using namespace ngcomp;

using UN = unsigned;
using SC = double;
using LO = int;
using GO = FROSch::DefaultGlobalOrdinal;
using NO = Tpetra::KokkosClassic::DefaultNode::DefaultNodeType;

NgMPI_Comm ngcomm;

std::unique_ptr<Teuchos::GlobalMPISession> mpiSession;

PYBIND11_MODULE(ngs_frosch, m) {
  cout << "Starting ngs_frosch interface" << endl;

  

  
  // Trilinos auxiliary variables
  oblackholestream blackhole;
  const char * progname = "ngs_frosch";
  typedef const char * pchar;
  pchar ptrs[2] = { progname, nullptr };
  pchar * pptr = &ptrs[0];
  int argc = 1;
  mpiSession = std::make_unique<Teuchos::GlobalMPISession>(&argc, (char***) &pptr, &blackhole);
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
  string xmlFile = "../src/ParameterLists/ParameterList_ProblemProperties.xml";
  RCP<ParameterList> problemParamList = getParametersFromXmlFile(xmlFile);
  RCP<ParameterList> parameterList = getParametersFromXmlFile(problemParamList->get("Parameters file name", ""));

  // Parameters from the parameter list
  int Dimension = problemParamList->get("Dimension", 2);

  // NGSolve MPI communicator.
  ngcomm = NgMPI_Comm(MPI_COMM_WORLD);

    
  m.attr("comm") = py::cast(&ngcomm);
    
    
  m.def("Solve", [](shared_ptr<BilinearForm> bfa,
                    shared_ptr<LinearForm> lff,
                    shared_ptr<GridFunction> gfu)
  {
    cout << "solve ngs_frosch" << endl;
    // copy from laplace/main.cpp ...
  });
}


