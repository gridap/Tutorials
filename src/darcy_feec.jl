using Gridap
using Gridap.TensorValues # Cov, CoVectorValue, ExteriorFormValue, ♯

domain = (0,1,0,1)
partition = (100,100)
model = CartesianDiscreteModel(domain, partition)

order = 2
h = 1/100

V = FESpace(model, ReferenceFE(QUAD,:Q⁻,order,1,Float64),
      conformity=:HΛ, dirichlet_tags=[5,6], scale_dof=true, global_meshsize=h)

Q = FESpace(model, ReferenceFE(QUAD,:Q⁻,order,2,Float64),
      conformity=:HΛ, scale_dof=true, global_meshsize=h)

uDΛ = CoVectorValue{2}(0.,0.)
U = TrialFESpace(V, uDΛ)
P = TrialFESpace(Q)

Y = MultiFieldFESpace([V, Q])
X = MultiFieldFESpace([U, P])

Ω = Triangulation(model)
degree = 2
dΩ = Measure(Ω, degree)

neumanntags = [8,]
Γ = BoundaryTriangulation(model, tags=neumanntags)
dΓ = Measure(Γ, degree)

const kinv2 = TensorValue(100.0,90.0,90.0,100.0)
const kinv1 = one(kinv2)

kinv(x) = ((abs(x[1]-0.5) <= 0.1) && (abs(x[2]-0.5) <= 0.1)) ? kinv2 : kinv1
★ᵏ = postcomposed_material_hodge_star(kinv, 1, Ω)

a((u,p), (v,q)) = ∫( v ∧ ★ᵏ(u) - p ∧ ★(𝑑(v)) + q ∧ ★(𝑑(u)) )dΩ

trΓ = get_trace_operator(Γ,Ω)
h = CellField(ExteriorFormValue{0,1}(-1.), Γ)
b((v,q)) = ∫( h ∧ ★(trΓ(v)) )dΓ

op = AffineFEOperator(a,b,X,Y)
xh = solve(op)
uh, ph = xh

mkpath("output_path")
writevtk(Ω,"output_path/darcyresults_feec",
   cellfields=["uh"=>-♯(★(uh)), "ph"=>★(ph)])
