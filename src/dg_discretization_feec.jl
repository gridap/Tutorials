using Gridap
using Gridap.TensorValues # ExteriorFormValue

# ΔdR u = f in Ω (de Rham Laplacian), u = g on ∂Ω, with u a discontinuous 0-form
# and the symmetric interior penalty method.

u(x) = ExteriorFormValue{0,3}(3*x[1] + x[2]^2 + 2*x[3]^3 + x[1]*x[2]*x[3])
f(x) = ExteriorFormValue{0,3}(-2 - 12*x[3])
g(x) = u(x)

L = 1.0
domain = (0.0, L, 0.0, L, 0.0, L)
n = 4
partition = (n,n,n)
model = CartesianDiscreteModel(domain,partition)

mkpath("output_path")
writevtk(model,"output_path/model")

order = 3
V = TestFESpace(model, ReferenceFE(:Q⁻,order,0), conformity=:L2)
U = TrialFESpace(V)

Ω = Triangulation(model)
Γ = BoundaryTriangulation(model)
Λ = SkeletonTriangulation(model)

writevtk(Λ,"output_path/strian")

degree = 2*order
dΩ = Measure(Ω,degree)
dΓ = Measure(Γ,degree)
dΛ = Measure(Λ,degree)

trΓ = get_trace_operator(Γ,Ω)
trΛ = get_trace_operator(Λ,Ω)
gΓ = trΓ(CellField(g,Ω))

a_Ω(u,v) = ∫( 𝑑(v) ∧ ★(𝑑(u)) )dΩ
l_Ω(v) = ∫( f ∧ ★(v) )dΩ

h = L / n
γ = order*(order+1)

a_Γ(u,v) = ∫( - trΓ(v) ∧ trΓ(★(𝑑(u))) - trΓ(u) ∧ trΓ(★(𝑑(v))) + (γ/h)*(trΓ(v) ∧ ★(trΓ(u))) )dΓ
l_Γ(v)   = ∫(                          - gΓ ∧ trΓ(★(𝑑(v)))     + (γ/h)*(trΓ(v) ∧ ★(gΓ)) )dΓ

a_Λ(u,v) = ∫( - trΛ(jump(v)) ∧ trΛ(mean(★(𝑑(u))))
              - trΛ(jump(u)) ∧ trΛ(mean(★(𝑑(v))))
              + (γ/h)*(trΛ(jump(v)) ∧ ★(trΛ(jump(u)))) )dΛ

a(u,v) = a_Ω(u,v) + a_Γ(u,v) + a_Λ(u,v)
l(v) = l_Ω(v) + l_Γ(v)

op = AffineFEOperator(a, l, U, V)
uh = solve(op)

writevtk(Λ,"output_path/jumps",cellfields=["jump_u"=>trΛ(jump(uh))])

e = u - uh

l2(u) = sqrt(sum( ∫( u ∧ ★(u) )*dΩ ))
h1(u) = sqrt(sum( ∫( u ∧ ★(u) + 𝑑(u) ∧ ★(𝑑(u)) )*dΩ ))

el2 = l2(e)
eh1 = h1(e)

tol = 1.e-10
@assert el2 < tol
@assert eh1 < tol
