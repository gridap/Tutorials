using Gridap
using GridapGmsh
using Gridap.Fields
using Gridap.Geometry
using Gridap.TensorValues # ExteriorFormValue

# 𝑑★ᵘ𝑑u - k² ★ᵉu = source on Γ, u = 0 on the outer edges: the scattering of a line
# source by a dielectric cylinder, u a complex 0-form. The PML is a complex
# stretching of the coordinates, written as the materials of the Hodge stars
# ★ᵘ of the 1-forms and ★ᵉ of the 0-forms. The source, a density, is scaled by
# the Jacobian of the stretching as ★ᵉ is.

λ = 1.0          # Wavelength (arbitrary unit)
L = 4.0          # Width of the area
H = 6.0          # Height of the area
xc = [0 -1.0]    # Center of the cylinder
r = 1.0          # Radius of the cylinder
d_pml = 0.8      # Thickness of the PML
k = 2*π/λ        # Wave number
const ϵ₁ = 3.0   # Relative electric permittivity for cylinder

model = GmshDiscreteModel("../models/geometry.msh")

order = 1
reffe = ReferenceFE(:P,order,0)
V = TestFESpace(model,reffe,conformity=:HΛ,dirichlet_tags="DirichletEdges",vector_type=Vector{ComplexF64})
U = V # mathematically equivalent to TrialFESpace(V,0)

degree = 2
Ω = Triangulation(model)
dΩ = Measure(Ω,degree)

Γ = BoundaryTriangulation(model;tags="Source")
dΓ = Measure(Γ,degree)
trΓ = get_trace_operator(Γ,Ω)

Rpml = 1e-12      # Tolerance for PML reflection
σ = -3/4*log(Rpml)/d_pml # σ_0
LH = (L,H) # Size of the PML inner boundary (a rectangular center at (0,0))

function s_PML(x,σ,k,LH,d_pml)
    u = abs.(Tuple(x)).-LH./2  # get the depth into PML
    return @. ifelse(u > 0,  1+(1im*σ/k)*(u/d_pml)^2, $(1.0+0im))
end

function μ_PML(x)
    s_x,s_y = s_PML(x,σ,k,LH,d_pml)
    return TensorValue{2,2,ComplexF64}(s_y/s_x,0,0,s_x/s_y)
end

J_PML(x) = prod(s_PML(x,σ,k,LH,d_pml)) # Jacobian of the stretching

ε_PML(x) = TensorValue{1,1,ComplexF64}(J_PML(x))

labels = get_face_labeling(model)
dimension = num_cell_dims(model)
tags = get_face_tag(labels,dimension)
const cylinder_tag = get_tag_from_name(labels,"Cylinder")

function ξ(tag)
    if tag == cylinder_tag
        return 1/ϵ₁
    else
        return 1.0
    end
end

τ = CellField(tags,Ω)

★ᵘ = precomposed_material_hodge_star((ξ∘τ)*μ_PML, 1, Ω)
★ᵉ = precomposed_material_hodge_star(ε_PML, 0, Ω)

a(u,v) = ∫( 𝑑(v) ∧ ★ᵘ(𝑑(u)) - k^2*(v ∧ ★ᵉ(u)) )dΩ
b(v) = ∫( J_PML*★(trΓ(v)) )dΓ

op = AffineFEOperator(a,b,U,V)
uh = solve(op)

using SpecialFunctions
dbesselj(m,z) = (besselj(m-1,z)-besselj(m+1,z))/2
dhankelh1(m,z)= (hankelh1(m-1,z)-hankelh1(m+1,z))/2
α(m,n,z) = (besselj(m,n*z)*dbesselj(m,z)-1/n*besselj(m,z)*dbesselj(m,n*z))/(1/n*hankelh1(m,z)*dbesselj(m,n*z)-besselj(m,n*z)*dhankelh1(m,z))
β(m,n,z) = (hankelh1(m,z)*dbesselj(m,z)-besselj(m,z)*dhankelh1(m,z))/(1/n*dbesselj(m,n*z)*hankelh1(m,z)-besselj(m,n*z)*dhankelh1(m,z))

function H_t(x,xc,r,ϵ,λ)
    n = √ϵ
    k = 2*π/λ
    θ = angle(x[1]-xc[1]+1im*(x[2]-xc[2]))+π
    M = 40 # Number of Bessel function basis used
    H0 = 0
    if norm([x[1]-xc[1],x[2]-xc[2]])<=r
        for m=-M:M
            H0 += β(m,n,k*r)*cis(m*θ)*besselj(m,n*k*norm([x[1]-xc[1],x[2]-xc[2]]))
        end
    else
        for m=-M:M
            H0 += α(m,n,k*r)*cis(m*θ)*hankelh1(m,k*norm([x[1]-xc[1],x[2]-xc[2]]))+cis(m*θ)*besselj(m,k*norm([x[1]-xc[1],x[2]-xc[2]]))
        end
    end
    return 1im/(2*k)*H0
end

uh_t = CellField(x->ExteriorFormValue{0,2}(H_t(x,xc,r,ϵ₁,λ)),Ω)

mkpath("output_path")
writevtk(Ω,"output_path/demo",cellfields=["Real"=>real(uh),
        "Imag"=>imag(uh),
        "Norm"=>abs2(from_0form(uh)),
        "Real_t"=>real(uh_t),
        "Imag_t"=>imag(uh_t),
        "Norm_t"=>abs2(from_0form(uh_t)),
        "Difference"=>abs(from_0form(uh_t-uh))])

function AnalyticalBox(x) # Get the "center" region
    if abs(x[1])<L/2 && abs(x[2]+0.5)<2.5
        return 1
    else
        return 0
    end
end

l2_box(w) = real(sum(∫( AnalyticalBox*(w ∧ ★(conj(w))) )*dΩ))
Difference=sqrt(l2_box(uh_t-uh)/l2_box(uh_t))

@assert Difference < 0.1
