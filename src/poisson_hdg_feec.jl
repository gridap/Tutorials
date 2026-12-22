using Gridap
using Gridap.Geometry
using Gridap.FESpaces
using Gridap.MultiField
using Gridap.CellData
using Gridap.TensorValues # ExteriorFormValue

# σ = -★𝑑u, 𝑑σ = ★f in Ω, u = u_exact on ∂Ω, with u a 0-form and σ its flux,
# a (D-1)-form, hybridized by the trace s of u on the faces (HDG).

D = 2  # Problem dimension
u(x) = ExteriorFormValue{0,D}(sin(2*π*x[1])*sin(2*π*x[2]))
f(x) = ExteriorFormValue{0,D}(8*π^2*sin(2*π*x[1])*sin(2*π*x[2]))

nc = Tuple(fill(8, D))  # 8 cells in each direction
domain = Tuple(repeat([0, 1], D))  # Unit cube domain
model = simplexify(CartesianDiscreteModel(domain,nc))

Ω = Triangulation(ReferenceFE{D}, model)  # Volume triangulation
Γ = Triangulation(ReferenceFE{D-1}, model)  # Skeleton triangulation

ptopo = Geometry.PatchTopology(model)
Ωp = Geometry.PatchTriangulation(model,ptopo)  # Patch volume triangulation
Γp = Geometry.PatchBoundaryTriangulation(model,ptopo)  # Patch skeleton triangulation

order = 1  # Polynomial order
reffe_V = ReferenceFE(:P, order, 0)
reffe_Q = ReferenceFE(:P, order, D-1)
reffe_M = ReferenceFE(:P, order, 0)

V = TestFESpace(Ω, reffe_V; conformity=:L2)  # Discontinuous 0-forms
Q = TestFESpace(Ω, reffe_Q; conformity=:L2)  # Discontinuous (D-1)-forms
M = TestFESpace(Γ, reffe_M; conformity=:L2, dirichlet_tags="boundary")  # Interface space
N = TrialFESpace(M, u)

mfs = BlockMultiFieldStyle(2,(2,1))  # Special blocking for efficient static condensation
X = MultiFieldFESpace([V, Q, N]; style=mfs)

degree = 2*(order+1)  # Integration degree
dΩp = Measure(Ωp,degree)  # Volume measure, on the patch triangulation
dΓp = Measure(Γp,degree)  # Surface measure, on the patch boundary triangulation
trΓ = get_trace_operator(Γp,Ωp)  # Trace on the boundary of each cell, of the fields of Ω and Γ

τ = 1.0 # HDG stabilization parameter

a((uh,σh,sh),(vh,ηh,lh)) = ∫( ηh ∧ ★(σh) - uh ∧ 𝑑(ηh) - 𝑑(vh) ∧ σh )dΩp + ∫( trΓ(sh) ∧ trΓ(ηh) )dΓp +
                           ∫( (trΓ(vh) + trΓ(lh)) ∧ (trΓ(σh) + τ*★(trΓ(uh) - trΓ(sh))) )dΓp
l((vh,ηh,lh)) = ∫( f ∧ ★(vh) )dΩp

op = MultiField.StaticCondensationOperator(ptopo,X,a,l)
uh, σh, sh = solve(op)

dΩ = Measure(Ω,degree)
eh = uh - u
l2_uh = sqrt(sum(∫( eh ∧ ★(eh) )*dΩ))

mkpath("output_path")
writevtk(Ω,"output_path/results",cellfields=["uh"=>uh,"σh"=>σh,"eh"=>eh])
