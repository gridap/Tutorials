using Gridap
using GridapGmsh
using Gridap.TensorValues # ExteriorFormValue

# ι_β 𝑑u + δ(D 𝑑u) = 0 in Ω, u = g on the sides of the pentagon, with u a 0-form
# advected by the vector field β.

model_pentagon = GmshDiscreteModel("../models/pentagon_mesh.msh")

order = 1
reffe = ReferenceFE(:P,order,0)
V_0 = TestFESpace(model_pentagon,reffe;conformity=:HΛ,dirichlet_tags=["l1","l2","l3","l4","l5"])

boundary_cond = ExteriorFormValue{0,2}.([200.,100.,0.,0.,100.]);
U_g = TrialFESpace(V_0,boundary_cond)

degree = 2
Ω = Triangulation(model_pentagon)
dΩ = Measure(Ω,degree)

velocity_zero = VectorValue(0.0, 0.0);
velocity_nonzero = VectorValue(0.0, 2.0);
D = 0.1;

a_zero(u, v)     = ∫( ι(velocity_zero, 𝑑(u)) ∧ ★(v)    + 𝑑(v) ∧ ★(D * 𝑑(u)) ) * dΩ
a_non_zero(u, v) = ∫( ι(velocity_nonzero, 𝑑(u)) ∧ ★(v) + 𝑑(v) ∧ ★(D * 𝑑(u)) ) * dΩ

b(v) = 0.0

op_zero = AffineFEOperator(a_zero,b,U_g,V_0)
uh_zero = Gridap.Algebra.solve(op_zero)

op_non_zero = AffineFEOperator(a_non_zero,b,U_g,V_0)
uh_non_zero = Gridap.Algebra.solve(op_non_zero)

mkpath("output_path")
writevtk(Ω,"output_path/results_zero",cellfields=["uh_zero"=>uh_zero])
writevtk(Ω,"output_path/results_non_zero",cellfields=["uh_non_zero"=>uh_non_zero])
