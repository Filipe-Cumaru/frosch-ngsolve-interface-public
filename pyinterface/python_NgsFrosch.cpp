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

using namespace ngcomp;


PYBIND11_MODULE(ngs_frosch, m) {
  cout << "Loading ngs_frosch interface" << endl;


  m.def("SolveFrosch", [](shared_ptr<BilinearForm> bfa,
                          shared_ptr<LinearForm> lff,
                          shared_ptr<GridFunction> gfu)
  {
    // move form to hypre
  });
}


