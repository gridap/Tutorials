using Gridap
using Gridap.TensorValues # ExteriorFormValue

# ∂t u + δ(α 𝑑u) = f in Ω, u = g on ∂Ω, with u a 0-form.

domain = (-1, +1, -1, +1)
partition = (20, 20)
model = CartesianDiscreteModel(domain, partition)

order = 1
reffe = ReferenceFE(:Q⁻, order, 0)
V0 = TestFESpace(model, reffe, conformity=:HΛ, dirichlet_tags="boundary")

g(t) = x -> ExteriorFormValue{0,2}(exp(-2 * t) * sinpi(t * x[1]) * (x[2]^2 - 1))
Ug = TransientTrialFESpace(V0, g)

degree = 2
Ω = Triangulation(model)
dΩ = Measure(Ω, degree)

α(t) = x -> 1 + sin(t) * (x[1]^2 + x[2]^2) / 4
f(t) = x -> ExteriorFormValue{0,2}(sin(t) * sinpi(x[1]) * sinpi(x[2]))

m(t, dtu, v) = ∫( dtu ∧ ★(v) )dΩ
a(t, u, v) = ∫( 𝑑(v) ∧ ★(α(t) * 𝑑(u)) )dΩ
l(t, v) = ∫( f(t) ∧ ★(v) )dΩ
op = TransientLinearFEOperator((a, m), l, Ug, V0)

op_opt = TransientLinearFEOperator((a, m), l, Ug, V0, constant_forms=(false, true))

ls = LUSolver()
Δt = 0.05
θ = 0.5
solver = ThetaMethod(ls, Δt, θ)

tableau = :SDIRK_2_2
solver_rk = RungeKutta(ls, ls, Δt, tableau)

t0, tF = 0.0, 10.0
uh0 = interpolate_everywhere(g(t0), Ug(t0))
uh = solve(solver, op, t0, tF, uh0)

mkpath("output_path/results")
createpvd("output_path/results") do pvd
  pvd[0] = createvtk(Ω, "output_path/results/results_0" * ".vtu", cellfields=["u" => uh0])
  for (tn, uhn) in uh
    pvd[tn] = createvtk(Ω, "output_path/results/results_$tn" * ".vtu", cellfields=["u" => uhn])
  end
end
