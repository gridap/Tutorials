using Gridap
using Gridap.TensorValues # ExteriorFormValue

# ΔdR u = f in Ω (de Rham Laplacian), tr(★𝑑u) = tr(★𝑑u_exact) on ∂Ω,
# and ∫ ★u = ∫ ★u_exact fixes the constant, through a Lagrange multiplier.

u_exact(x) = ExteriorFormValue{0,2}(sin(x[1]) * cos(x[2]))

model = CartesianDiscreteModel((0,1,0,1),(8,8))

order = 1
reffe = ReferenceFE(:Q⁻, order, 0)
V = FESpace(model, reffe, conformity=:HΛ)
Λ = ConstantFESpace(model)
X = MultiFieldFESpace([V, Λ])

Ω = Triangulation(model)
Γ = BoundaryTriangulation(model)
dΩ = Measure(Ω, 2*order)
dΓ = Measure(Γ, 2*order)
trΓ = get_trace_operator(Γ, Ω)

uc = CellField(u_exact, Ω)
f = ΔdR(uc)
ū = sum(∫( ★(uc) )dΩ)

a((u,λ),(v,μ)) = ∫( 𝑑(v) ∧ ★(𝑑(u)) + λ*★(v) + μ*★(u) )dΩ
l((v,μ)) = ∫( f ∧ ★(v) + μ*★(uc) )dΩ + ∫( trΓ(v) ∧ trΓ(★(𝑑(uc))) )dΓ

op = AffineFEOperator(a, l, X, X)
uh, λh = solve(op)

eh = uh - uc
l2_error = sqrt(sum(∫( eh ∧ ★(eh) )dΩ))
ūh = sum(∫( ★(uh) )dΩ)

mkpath("output_path")
writevtk(Ω, "output_path/results", cellfields=["uh"=>uh, "error"=>eh])
