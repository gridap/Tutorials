using Gridap
using Gridap.TensorValues # ExteriorFormValue
using GridapEmbedded

# ΔdR u = 0 in the crescent moon Ω, u = x - y on ∂Ω, with u a 0-form, on an
# aggregated unfitted FE space and with Nitsche's method on the embedded boundary.

R  = 0.5
L  = 0.5*R
p1 = Point(0.0,0.0)
p2 = p1 + VectorValue(-L,L)

geo1 = disk(R,x0=p1)
geo2 = disk(R,x0=p2)
geo3 = setdiff(geo1,geo2)

t = 1.01
pmin = p1-t*R
pmax = p1+t*R

n = 30
partition = (n,n)
bgmodel = CartesianDiscreteModel(pmin,pmax,partition)
dp = pmax - pmin

cutgeo = cut(bgmodel,geo3)

Ω_act = Triangulation(cutgeo,ACTIVE)

Ω_bg = Triangulation(bgmodel)
mkpath("output_path")
writevtk(Ω_bg,"output_path/bg_trian")
writevtk(Ω_act,"output_path/act_trian")

Ω = Triangulation(cutgeo,PHYSICAL)
writevtk(Ω,"output_path/phys_trian")

order = 1
reffe = ReferenceFE(:Q⁻,order,0)
Vstd = TestFESpace(Ω_act,reffe,conformity=:HΛ)

strategy = AggregateAllCutCells()
aggregates = aggregate(strategy,cutgeo)

colors = color_aggregates(aggregates,bgmodel)
writevtk(Ω_bg,"output_path/aggs_on_bg_trian",celldata=["aggregate"=>aggregates,"color"=>colors])

V = AgFEMSpace(Vstd,aggregates)
U = TrialFESpace(V)

degree = 2*order
dΩ = Measure(Ω,degree)

# Γ takes the orientation Ω induces on it, the traces are taken from the active
# cells the subfacets lie in
Γ = EmbeddedBoundary(cutgeo)
dΓ = Measure(Γ,degree)
trΓ = get_trace_operator(Γ,Ω_act)

u(x) = ExteriorFormValue{0,2}(x[1] - x[2]) # Solution of the problem
uΓ = trΓ(CellField(u,Ω_act))
const γd = 10.0    # Nitsche coefficient
const h = dp[1]/n  # Mesh size according to the parameters of the background grid

a(u,v) =
  ∫( 𝑑(v) ∧ ★(𝑑(u)) )dΩ +
  ∫( (γd/h)*(trΓ(v) ∧ ★(trΓ(u))) - trΓ(v) ∧ trΓ(★(𝑑(u))) - trΓ(u) ∧ trΓ(★(𝑑(v))) )dΓ

l(v) = ∫( (γd/h)*(trΓ(v) ∧ ★(uΓ)) - uΓ ∧ trΓ(★(𝑑(v))) )dΓ

op = AffineFEOperator(a,l,U,V)
uh = solve(op)

e = u - uh

l2(u) = sqrt(sum( ∫( u ∧ ★(u) )*dΩ ))
h1(u) = sqrt(sum( ∫( u ∧ ★(u) + 𝑑(u) ∧ ★(𝑑(u)) )*dΩ ))

el2 = l2(e)
eh1 = h1(e)
ul2 = l2(uh)
uh1 = h1(uh)

using Test
@test el2/ul2 < 1.e-8
@test eh1/uh1 < 1.e-7

writevtk(Ω,"output_path/results_feec.vtu",cellfields=["uh"=>uh])
