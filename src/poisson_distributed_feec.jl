using Gridap
using GridapDistributed
using PartitionedArrays
using Gridap.TensorValues # ExteriorFormValue

# ΔdR u = f in Ω (de Rham Laplacian), u = u_exact on ∂Ω, with u a 0-form, on
# distributed meshes.

function main_ex1(rank_partition,distribute)
  parts  = distribute(LinearIndices((prod(rank_partition),)))
  domain = (0,1,0,1)
  mesh_partition = (4,4)
  model = CartesianDiscreteModel(parts,rank_partition,domain,mesh_partition)
  order = 2
  u((x,y)) = ExteriorFormValue{0,2}((x+y)^order)
  f((x,y)) = ExteriorFormValue{0,2}(-2*order*(order-1)*(x+y)^(order-2))
  reffe = ReferenceFE(:Q⁻,order,0)
  V = TestFESpace(model,reffe,conformity=:HΛ,dirichlet_tags="boundary")
  U = TrialFESpace(u,V)
  Ω = Triangulation(model)
  dΩ = Measure(Ω,2*order)
  a(u,v) = ∫( 𝑑(v) ∧ ★(𝑑(u)) )dΩ
  l(v) = ∫( f ∧ ★(v) )dΩ
  op = AffineFEOperator(a,l,U,V)
  uh = solve(op)
  writevtk(Ω,"output_path/results_ex1",cellfields=["uh"=>uh,"duh"=>𝑑(uh)])
end

mkpath("output_path")
rank_partition = (2,2)
with_mpi() do distribute
  main_ex1(rank_partition,distribute)
end

using GridapPETSc

function main_ex2(rank_partition,distribute)
  parts  = distribute(LinearIndices((prod(rank_partition),)))
  options = "-ksp_type cg -pc_type gamg -ksp_monitor"
  GridapPETSc.with(args=split(options)) do
    domain = (0,1,0,1)
    mesh_partition = (4,4)
    model = CartesianDiscreteModel(parts,rank_partition,domain,mesh_partition)
    order = 2
    u((x,y)) = ExteriorFormValue{0,2}((x+y)^order)
    f((x,y)) = ExteriorFormValue{0,2}(-2*order*(order-1)*(x+y)^(order-2))
    reffe = ReferenceFE(:Q⁻,order,0)
    V = TestFESpace(model,reffe,conformity=:HΛ,dirichlet_tags="boundary")
    U = TrialFESpace(u,V)
    Ω = Triangulation(model)
    dΩ = Measure(Ω,2*order)
    a(u,v) = ∫( 𝑑(v) ∧ ★(𝑑(u)) )dΩ
    l(v) = ∫( f ∧ ★(v) )dΩ
    op = AffineFEOperator(a,l,U,V)
    solver = PETScLinearSolver()
    uh = solve(solver,op)
    writevtk(Ω,"output_path/results_ex2",cellfields=["uh"=>uh,"duh"=>𝑑(uh)])
  end
end

rank_partition = (2,2)
with_mpi() do distribute
  main_ex2(rank_partition,distribute)
end

using GridapP4est

function main_ex3(nparts,distribute)
  parts   = distribute(LinearIndices((nparts,)))
  options = "-ksp_type cg -pc_type gamg -ksp_monitor"
  GridapPETSc.with(args=split(options)) do
    domain = (0,1,0,1)
    coarse_mesh_partition = (1,1)
    num_uniform_refinements = 2
    coarse_discrete_model = CartesianDiscreteModel(domain,coarse_mesh_partition)
    model = UniformlyRefinedForestOfOctreesDiscreteModel(parts,
                                                       coarse_discrete_model,
                                                       num_uniform_refinements)
    order = 2
    u((x,y)) = ExteriorFormValue{0,2}((x+y)^order)
    f((x,y)) = ExteriorFormValue{0,2}(-2*order*(order-1)*(x+y)^(order-2))
    reffe = ReferenceFE(:Q⁻,order,0)
    V = TestFESpace(model,reffe,conformity=:HΛ,dirichlet_tags="boundary")
    U = TrialFESpace(u,V)
    Ω = Triangulation(model)
    dΩ = Measure(Ω,2*order)
    a(u,v) = ∫( 𝑑(v) ∧ ★(𝑑(u)) )dΩ
    l(v) = ∫( f ∧ ★(v) )dΩ
    op = AffineFEOperator(a,l,U,V)
    solver = PETScLinearSolver()
    uh = solve(solver,op)
    writevtk(Ω,"output_path/results_ex3",cellfields=["uh"=>uh,"duh"=>𝑑(uh)])
  end
end

nparts = 4
with_mpi() do distribute
  main_ex3(nparts,distribute)
end

using GridapGmsh

function main_ex4(nparts,distribute)
  parts  = distribute(LinearIndices((nparts,)))
  options = "-ksp_type cg -pc_type gamg -ksp_monitor"
  GridapPETSc.with(args=split(options)) do
    model = GmshDiscreteModel(parts,"../models/demo.msh")
    order = 2
    u((x,y,z)) = ExteriorFormValue{0,3}((x+y)^order)
    f((x,y,z)) = ExteriorFormValue{0,3}(-2*order*(order-1)*(x+y)^(order-2))
    reffe = ReferenceFE(:P,order,0)
    V = TestFESpace(model,reffe,conformity=:HΛ,dirichlet_tags=["boundary1","boundary2"])
    U = TrialFESpace(u,V)
    Ω = Triangulation(model)
    dΩ = Measure(Ω,2*order)
    a(u,v) = ∫( 𝑑(v) ∧ ★(𝑑(u)) )dΩ
    l(v) = ∫( f ∧ ★(v) )dΩ
    op = AffineFEOperator(a,l,U,V)
    solver = PETScLinearSolver()
    uh = solve(solver,op)
    writevtk(Ω,"output_path/results_ex4",cellfields=["uh"=>uh,"duh"=>𝑑(uh)])
  end
end

nparts = 4
with_mpi() do distribute
  main_ex4(nparts,distribute)
end
