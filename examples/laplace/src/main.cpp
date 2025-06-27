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

#define DIM 2

using UN = unsigned;
using SC = double;
using LO = int;
using GO = FROSch::DefaultGlobalOrdinal;
using NO = Tpetra::KokkosClassic::DefaultNode::DefaultNodeType;

using namespace Teuchos;
using namespace Xpetra;
using namespace FROSch;
using namespace Thyra;
using namespace ngcomp;

void coeff_fem_1(const shared_ptr<MeshAccess> &ma,
                 shared_ptr<T_GridFunction<double>> &coeff_gf) {
    double ox = 0.5, oy = 0.5, l = 0.2;
    bool inclusion = true;
    BaseVector &coeff_vec = coeff_gf->GetVector();
    ngbla::Vec<DIM> coords;
    for (auto el : ma->Elements()) {
        auto el_id = ElementId(el).Nr();
        // for (auto p : el.Points()) {
        //     ma->GetPoint<DIM>(p, coords);
        //     if (std::fabs(coords[0] - ox) > l || std::fabs(coords[1] - oy) > l) {
        //         inclusion = false;
        //         break;
        //     }
        // }

        // if (inclusion) {
        //     coeff_vec.FV<double>()[el_id] = 1e8;
        // } else {
        //     coeff_vec.FV<double>()[el_id] = 1;
        // }

        // inclusion = true;

        coeff_vec.FV<double>()[el_id] = 1;
    }
}

void assemble_laplace_problem(const shared_ptr<MeshAccess> &ma,
                              shared_ptr<H1HighOrderFESpace> &fes,
                              shared_ptr<T_BilinearForm<double>> &bfa,
                              shared_ptr<T_LinearForm<double>> &lff) {
    // Test and trial function spaces.
    Flags flags_fes;
    flags_fes.SetFlag("order", 3);
    flags_fes.SetFlag("dirichlet", ".*");
    fes = make_shared<H1HighOrderFESpace>(ma, flags_fes);

    // Function space for the coefficient function.
    Flags flags_coeff_fes;
    flags_coeff_fes.SetFlag("order", 0);
    shared_ptr<L2HighOrderFESpace> coeff_fes = make_shared<L2HighOrderFESpace>(ma,
                                                                               flags_coeff_fes);

    // Coefficient function initialization.
    Flags flags_coeff_gf;
    shared_ptr<T_GridFunction<double>> coeff_gf = make_shared<T_GridFunction<double>>(coeff_fes,
                                                                                      "coeff",
                                                                                      flags_coeff_gf);
    coeff_fes->Update();
    coeff_fes->FinalizeUpdate();
    coeff_gf->Update();
    coeff_fem_1(ma, coeff_gf);

    // Trial and test functions.
    auto u = fes->GetTrialFunction();
    auto v = fes->GetTestFunction();

    // Bilinear form.
    Flags flags_bfa;
    bfa = make_shared<T_BilinearForm<double>>(fes, "a", flags_bfa);
    bfa->AddIntegrator(make_shared<SymbolicBilinearFormIntegrator>(coeff_gf * u->Deriv() * v->Deriv(),
                                                                   VOL, VOL));
    bfa->AddIntegrator(make_shared<SymbolicBilinearFormIntegrator>(u * v,
                                                                   BND, VOL));

    // Linear form.
    Flags flags_lff;
    lff = make_shared<T_LinearForm<double>>(fes, "f", flags_lff);
    shared_ptr<SourceIntegrator<DIM>> lfi = make_shared<SourceIntegrator<DIM>>(make_shared<ConstantCoefficientFunction>(1));
    lff->AddIntegrator(lfi);

    LocalHeap lh(100000);
    fes->Update();
    fes->FinalizeUpdate();

    bfa->Assemble(lh);
    lff->Assemble(lh);
}

int main(int argc, char **argv) {
    // TODO:
    // - Empty subdomain
    // - Compare solutions (Trilinos v NGSolve)

    // Trilinos auxiliary variables
    oblackholestream blackhole;
    GlobalMPISession mpiSession(&argc, &argv, &blackhole);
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
    netgen::NgMPI_Comm ngcomm(MPI_COMM_WORLD);

    // NGSolve mesh data structure.
    shared_ptr<MeshAccess> ma = make_shared<MeshAccess>("../src/square_struct.vol", ngcomm);
    auto ngmesh = ma->GetNetgenMesh();
    ngmesh->GetGeometry()->GetRefinement().Refine(*ngmesh);
    ngmesh->UpdateTopology();
    ma->UpdateBuffers();    

    // FE assembly
    shared_ptr<H1HighOrderFESpace> fes;
    shared_ptr<T_BilinearForm<double>> bfa;
    shared_ptr<T_LinearForm<double>> lff;
    assemble_laplace_problem(ma, fes, bfa, lff);

    // Initialize a map from local to global indices for NGSolve.
    ngcore::Array<int> local_to_global_ngsolve;
    int num_global_dofs;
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

    RCP<Xpetra::Matrix<SC, LO, GO, NO>> K_repeated = Xpetra::MatrixFactory<SC, LO, GO, NO>::Build(NgsolveMap, bfa->mymatrix->GetRowIndices(0).Size() * 10);
    RCP<Xpetra::Matrix<SC, LO, GO, NO>> K = Xpetra::MatrixFactory<SC, LO, GO, NO>::Build(UniqueMap, bfa->mymatrix->GetRowIndices(0).Size() * 10);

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

    Xpetra::IO<SC, LO, GO, NO>::Write("K.mtx", *K);

    return 0;
}
