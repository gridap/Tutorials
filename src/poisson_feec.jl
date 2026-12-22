using Gridap
using Gridap.TensorValues # ExteriorFormValue

# ΔdR u = f in Ω (de Rham Laplacian), u = g on the sides, tr(★𝑑u) = ★h on the holes.

model = DiscreteModelFromFile("../models/model.json")

mkpath("output_path")
writevtk(model,"output_path/model")

order = 1
reffe = ReferenceFE(:P, order, 0)
V0 = TestFESpace(model, reffe; conformity=:HΛ, dirichlet_tags="sides")

g(x) = ExteriorFormValue{0,3}(2.0)
Ug = TrialFESpace(V0, g)

degree = 2
Ω = Triangulation(model)
dΩ = Measure(Ω, degree)

neumanntags = ["circle", "triangle", "square"]
Γ = BoundaryTriangulation(model, tags=neumanntags)
dΓ = Measure(Γ, degree)
trΓ = get_trace_operator(Γ, Ω)

f(x) = ExteriorFormValue{0,3}(1.0)
h(x) = ExteriorFormValue{0,2}(3.0)

a(u,v) = ∫( 𝑑(v) ∧ ★(𝑑(u)) )dΩ
b(v) = ∫( f ∧ ★(v) )dΩ + ∫( h ∧ ★(trΓ(v)) )dΓ

op = AffineFEOperator(a,b,Ug,V0)

ls = LUSolver()
solver = LinearFESolver(ls)
uh = solve(solver,op)

writevtk(Ω,"output_path/results_feec",cellfields=["uh"=>uh])
