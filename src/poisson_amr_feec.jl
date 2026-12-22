using Gridap, Gridap.Geometry, Gridap.Adaptivity
using Gridap.TensorValues # ExteriorFormValue
using DataStructures

# ΔdR u = f in an L-shaped Ω (de Rham Laplacian), u = u_exact on ∂Ω, on meshes
# refined from a residual error estimator.

ϵ = 1e-2
r(x) = ((x[1]-0.5)^2 + (x[2]-0.5)^2)^(1/2)
u_exact(x) = ExteriorFormValue{0,2}(1.0 / (ϵ + r(x)))

function LShapedModel(n)
  model = CartesianDiscreteModel((0,1,0,1),(n,n))
  cell_coords = map(mean,get_cell_coordinates(model))
  l_shape_filter(x) = (x[1] < 0.5) || (x[2] < 0.5)
  mask = map(l_shape_filter,cell_coords)
  model = simplexify(DiscreteModelPortion(model,mask))

  grid = get_grid(model)
  topo = get_grid_topology(model)
  return UnstructuredDiscreteModel(grid, topo, FaceLabeling(topo))
end

l2_norm(he,xh,dΩ) = ∫(he*(xh ∧ ★(xh)))*dΩ
l2_norm(xh,dΩ) = ∫(xh ∧ ★(xh))*dΩ

function amr_step(model,u_exact;order=1)
  reffe = ReferenceFE(:P,order,0;nodal=true)
  V = TestFESpace(model,reffe;conformity=:HΛ,dirichlet_tags=["boundary"])
  U = TrialFESpace(V,u_exact)

  Ω = Triangulation(model)
  Γ = Boundary(model)
  Λ = Skeleton(model)

  dΩ = Measure(Ω,4*order)
  dΓ = Measure(Γ,2*order)
  dΛ = Measure(Λ,2*order)

  trΓ = get_trace_operator(Γ,Ω)
  trΛ = get_trace_operator(Λ,Ω)

  hK = CellField(sqrt.(collect(get_array(∫(1)dΩ))),Ω)

  uc = CellField(u_exact,Ω)
  f  = ΔdR(uc)
  a(u,v) = ∫(𝑑(v) ∧ ★(𝑑(u)))dΩ
  l(v)   = ∫(f ∧ ★(v))dΩ

  ηh(u)  = l2_norm(hK*(f - ΔdR(u)),dΩ) +              # Volume residual
           l2_norm(hK*trΓ(★(𝑑(u) - 𝑑(uc))),dΓ) +      # Boundary jump
           l2_norm(trΛ(jump(hK*★(𝑑(u)))),dΛ)           # Interface jump

  op = AffineFEOperator(a,l,U,V)
  uh = solve(op)
  η = estimate(ηh,uh)

  m = DorflerMarking(0.9)
  I = Adaptivity.mark(m,η)

  method = Adaptivity.NVBRefinement(model)
  amodel = refine(method,model;cells_to_refine=I)
  fmodel = Adaptivity.get_model(amodel)

  error = sum(l2_norm(uh - uc,dΩ))
  return fmodel, uh, η, I, error
end

nsteps = 5
order = 1
model = LShapedModel(10)

mkpath("output_path")
last_error = Inf
for i in 1:nsteps
  fmodel, uh, η, I, error = amr_step(model,u_exact;order)

  is_refined = map(i -> ifelse(i ∈ I, 1, -1), 1:num_cells(model))

  Ω = Triangulation(model)
  writevtk(
    Ω,"output_path/model_$(i-1)",append=false,
    cellfields = [
      "uh" => uh,
      "η" => CellField(η,Ω),
      "is_refined" => CellField(is_refined,Ω),
      "u_exact" => CellField(u_exact,Ω),
    ],
  )

  println("Error: $error, Error η: $(sum(η))")
  global last_error = error
  global model = fmodel
end
