using Gridap
using Gridap.TensorValues # ExteriorFormValue

# δ(|𝑑u|^(p-2) 𝑑u) = f in Ω, u = 0 on the sides, u = g on the holes, with u a 0-form.

model = DiscreteModelFromFile("../models/model.json")

mkpath("output_path")
writevtk(model,"output_path/model")

labels = get_face_labeling(model)
add_tag_from_tags!(labels,"diri0",["sides", "sides_c"])
add_tag_from_tags!(labels,"dirig",
  ["circle","circle_c", "triangle", "triangle_c", "square", "square_c"])

reffe = ReferenceFE(:P, 1, 0)
V0 = TestFESpace(model,reffe,conformity=:HΛ,labels=labels,dirichlet_tags=["diri0", "dirig"])

g = ExteriorFormValue{0,3}(1.0)
Ug = TrialFESpace(V0,[zero(g),g])

degree=2
Ω = Triangulation(model)
dΩ = Measure(Ω,degree)

const p = 3
flux(𝑑u) = ((s -> s^(p-2))∘norm(𝑑u)) * 𝑑u
f(x) = ExteriorFormValue{0,3}(1.0)
res(u,v) = ∫( 𝑑(v) ∧ ★(flux(𝑑(u))) - f ∧ ★(v) )*dΩ

dflux(𝑑du,𝑑u) = (p-2)*((s -> s^(p-4))∘norm(𝑑u))*inner(𝑑u,𝑑du)*𝑑u + ((s -> s^(p-2))∘norm(𝑑u))*𝑑du
jac(u,du,v) = ∫( 𝑑(v) ∧ ★(dflux(𝑑(du),𝑑(u))) )*dΩ

op = FEOperator(res,jac,Ug,V0)

using LineSearches: BackTracking
nls = NLSolver(
  show_trace=true, method=:newton, linesearch=BackTracking())
solver = FESolver(nls)

import Random
Random.seed!(1234)
x = rand(Float64,num_free_dofs(Ug))
uh0 = FEFunction(Ug,x)
uh, = solve!(uh0,solver,op)

writevtk(Ω,"output_path/results",cellfields=["uh"=>uh])
