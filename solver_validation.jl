# Run all cases and figures: julia solver_validation.jl
include(joinpath(@__DIR__, "finalproject.jl"))
using DelimitedFiles
using Statistics
const VALIDATION_OUT = joinpath(@__DIR__, "solver_validation_output")
const STEADY_RATE = 1e-5

struct ValidationGrid
    problem::Symbol
    nx::Int
    ny::Int
    dx::Float64
    dy::Float64
    x::Vector{Float64}
    y::Vector{Float64}
    solid::BitMatrix
end

function validation_grid(problem, nx, ny, xmin, xmax, height)
    dx,dy = (xmax-xmin)/nx, height/ny
    ValidationGrid(problem,nx,ny,dx,dy,xmin .+ ((1:nx).-0.5).*dx,
                   ((1:ny).-0.5).*dy,falses(nx,ny))
end

pressure_boundaries(g::ValidationGrid) = (east=g.problem==:plate, north=g.problem==:plate)

function apply_velocity_bc!(u,v,g::ValidationGrid; Uin=1.0)
    if g.problem == :cavity
        @views begin
            u[1,:] .= -u[2,:]; v[1,:] .= -v[2,:]
            u[end,:] .= -u[end-1,:]; v[end,:] .= -v[end-1,:]
            u[:,1] .= -u[:,2]; v[:,1] .= -v[:,2]
            u[:,end] .= 2Uin .- u[:,end-1]; v[:,end] .= -v[:,end-1]
        end
    else
        @views begin
            u[1,:] .= 2Uin .- u[2,:]; v[1,:] .= -v[2,:]
            u[end,:] .= u[end-1,:]; v[end,:] .= v[end-1,:]
            u[:,end] .= 2Uin .- u[:,end-1]; v[:,end] .= v[:,end-1]
            v[:,1] .= -v[:,2]
        end
        for i in 1:g.nx
            u[i+1,1] = (g.x[i]<0 ? 1 : -1)*u[i+1,2]
        end
    end
    return nothing
end
apply_viscous_bc!(u,v,g::ValidationGrid; Uin=1.0,walls=:noslip) = apply_velocity_bc!(u,v,g; Uin)

function apply_temperature_bc!(T,g::ValidationGrid; Tinf, Tw)
    @views begin
        T[1,:] .= 2Tinf .- T[2,:]; T[end,:] .= T[end-1,:]
        T[:,end] .= 2Tinf .- T[:,end-1]
    end
    for i in 1:g.nx
        T[i+1,1] = 2*(g.x[i]<0 ? Tinf : Tw)-T[i+1,2]
    end
end

# All evolving fields use the square-cylinder time step and projection routines.
# The rate is an infinity norm over interior cells. Hold below the threshold
# for one convective time L/U to avoid stopping at an isolated small change.
function march_validation(g, Re, tag; Pr=0.71)
    plate = g.problem == :plate
    nu, alpha = 1/Re, 1/(Re*Pr)
    fluid = fluid_indexing(g)
    op = fluid_pressure_operator(g,fluid;solver=:cholesky)
    u = fill(plate ? 1.0 : 0.0,g.nx+2,g.ny+2)
    v = zero(u)
    apply_velocity_bc!(u,v,g)
    faces = velocity_faces(u,v,g;high_order=true)
    state = (;u,v,faces...)
    T = zero(u)
    if plate
        apply_temperature_bc!(T,g;Tinf=0.0,Tw=1.0)
    end
    # Constant step gives comparable rates at successive checks. This bound
    # includes speeds of order the driving speed and half-cell wall diffusion.
    dt = plate ? min(0.12*g.dx, 0.4/(2/g.dx+0.2/g.dy+6alpha*(1/g.dx^2+1/g.dy^2))) :
                 0.55/(2/g.dx+6nu/g.dx^2)
    maxt = plate ? 80.0 : 400.0
    dir = joinpath(VALIDATION_OUT,tag)
    mkpath(dir)
    held = 0.0
    rate = Inf
    t = 0.0
    step = 0
    while held < 1
        prev = state
        if plate
            oldT = T
            T = temperature_predictor(T,prev.uf,prev.vf,g,fluid;
                                      dt,alpha,Tinf=0.0,Tw=1.0,scheme=:weno5)
        end
        state = direct_pressure_step(prev.u,prev.v,prev.uf,prev.vf,g,fluid,op;
                                     dt,nu,rho=1.0,Uin=1.0,scheme=:weno5)
        rate = 0.0
        for j in 2:g.ny+1, i in 2:g.nx+1
            rate = max(rate, abs(state.u[i,j]-prev.u[i,j]), abs(state.v[i,j]-prev.v[i,j]))
            if plate
                rate = max(rate, abs(T[i,j]-oldT[i,j]))
            end
        end
        rate /= dt
        isfinite(rate) || error("Nonfinite solution for $tag")
        held = rate < STEADY_RATE ? held+dt : 0.0
        step += 1
        t = step*dt
        if step == 1 || step%40==0 || held>=1
            open(joinpath(dir,"residual.csv"),step==1 ? "w" : "a") do io
                step==1 && println(io,"time,change_per_time,max_abs_face_divergence")
                println(io,"$t,$rate,$(state.maxdiv)")
            end
        end
        t < maxt || error("$tag failed steady criterion at t=$t rate=$rate")
    end
    div = face_divergence(state.uf,state.vf,g,fluid)
    @printf("%s steady at t=%.3f, rate=%.3e, max|div|=%.3e\n",tag,t,rate,state.maxdiv)
    flush(stdout)
    open(joinpath(dir,"run.csv"),"w") do io
        println(io,"Re,Pr,nx,ny,dx,dy,xmin,height,time,dt,steps,rate,min_div,max_abs_div")
        println(io,join((Re,Pr,g.nx,g.ny,g.dx,g.dy,g.x[1]-g.dx/2,g.ny*g.dy,t,dt,step,rate,minimum(div),maximum(abs,div)),','))
    end
    return (;state,T,g,dir)
end

function simulate_cavity(re,n)
    g=validation_grid(:cavity,n,n,0.,1.,1.)
    r=march_validation(g,re,"cavity_Re$(re)_N$(n)")
    k=n÷2+1
    uc=(r.state.u[k,2:end-1]+r.state.u[k+1,2:end-1])/2
    vc=(r.state.v[2:end-1,k]+r.state.v[2:end-1,k+1])/2
    write_table(joinpath(r.dir,"centerlines.csv"),"coordinate,u_vertical,v_horizontal",
                hcat([0;g.x;1],[0;uc;1],[0;vc;0]))
    # Corner streamfunction from the divergence-free vertical-face fluxes.
    psi=hcat(zeros(n+1),cumsum(r.state.uf.*g.dy;dims=2))
    writedlm(joinpath(r.dir,"streamfunction.csv"),psi,',')
end

function simulate_plate(res,up,height,tag)
    nx,ny=round(Int,(1+up)*res),round(Int,height*2res)
    g=validation_grid(:plate,nx,ny,-up,1.,height)
    r=march_validation(g,10000,tag)
    # Store columns at every station for profile collapse and domain checks.
    for (file,field) in (("u",r.state.u),("temperature",r.T))
        writedlm(joinpath(r.dir,file*".csv"),field[2:end-1,2:end-1],',')
    end
end

function write_table(path,header,data)
    open(path,"w") do io
        println(io,header)
        writedlm(io,data,',')
    end
end

# Ghia, Ghia & Shin (1982), Tables I and II. DOI 10.1016/0021-9991(82)90058-4.
# Preserve the printed Re=400 entry v(0.9063)=-0.23827 in figures and errors.
const GHIA_U = [
    0       0         0
    .0547  -.08186   -.18109
    .0625  -.09266   -.20196
    .0703  -.10338   -.22220
    .1016  -.14612   -.29730
    .1719  -.24299   -.38289
    .2813  -.32726   -.27805
    .4531  -.17119   -.10648
    .5000  -.11477   -.06080
    .6172   .02135    .05702
    .7344   .16256    .18719
    .8516   .29093    .33304
    .9531   .55892    .46604
    .9609   .61756    .51117
    .9688   .68439    .57492
    .9766   .75837    .65928
    1       1         1]
const GHIA_V = [
    0       0        0
    .0625   .18360   .27485
    .0703   .19713   .29012
    .0781   .20920   .30353
    .0938   .22965   .32627
    .1563   .28124   .37095
    .2266   .30203   .33075
    .2344   .30174   .32235
    .5000   .05186   .02526
    .8047  -.38598  -.31966
    .8594  -.44993  -.42665
    .9063  -.23827  -.51550
    .9453  -.22847  -.39188
    .9531  -.19254  -.33714
    .9609  -.15663  -.27669
    .9688  -.12146  -.21388
    1       0        0]

read_table(path) = readdlm(path,',',Float64;skipstart=1)
function interp1(x,y,q)
    q <= first(x) && return first(y)
    q >= last(x) && return last(y)
    k=searchsortedlast(x,q)
    w=(q-x[k])/(x[k+1]-x[k])
    (1-w)*y[k]+w*y[k+1]
end

function cavity_figures()
    profiles, streams = Plots.Plot[], Plots.Plot[]
    residual=plot(xlabel="Time  t U/L",ylabel="Max. velocity change per unit time",
                  yscale=:log10,legend=:topright)
    results=Vector{Float64}[]
    for (k,re) in enumerate((400,1000))
        uplot=plot(xlabel="u / U",ylabel="y / L",title="Re = $re   |   x/L = 0.5",legend=:bottomright)
        vplot=plot(xlabel="x / L",ylabel="v / U",title="Re = $re   |   y/L = 0.5")
        for n in (32,64)
            dir=joinpath(VALIDATION_OUT,"cavity_Re$(re)_N$(n)")
            c=read_table(joinpath(dir,"centerlines.csv"))
            r=read_table(joinpath(dir,"residual.csv"))
            run=vec(read_table(joinpath(dir,"run.csv")))
            plot!(residual,r[:,1],r[:,2];label="Re $re, $(n)²",linewidth=1.7)
            plot!(uplot,c[:,2],c[:,1];label="$(n)²",lw=2)
            plot!(vplot,c[:,1],c[:,3];label="$(n)²",lw=2)
            errors=Float64[]
            for (j,ref) in enumerate((GHIA_U,GHIA_V))
                vals=[interp1(c[:,1],c[:,j+1],q) for q in ref[:,1]]
                e=vals-ref[:,k+1]
                append!(errors,[sqrt(mean(abs2,e)),maximum(abs,e)])
                write_table(joinpath(dir,("u","v")[j]*"_benchmark.csv"),
                            "coordinate,ghia,computed,difference",hcat(ref[:,1],ref[:,k+1],vals,e))
            end
            push!(results,[re,n,errors...,run[9],run[12],run[13],run[14]])
            if n==64
                psi=readdlm(joinpath(dir,"streamfunction.csv"),',',Float64)
                xy=range(0,1;length=n+1)
                for (label,xrange,yrange) in (("Full cavity",(0.,1.),(0.,1.)),
                    ("Lower left",(0.,0.22),(0.,0.22)),("Lower right",(0.78,1.),(0.,0.22)))
                    ix=findall(x->xrange[1]<=x<=xrange[2],xy)
                    iy=findall(y->yrange[1]<=y<=yrange[2],xy)
                    # A local scale resolves the much weaker secondary vortices.
                    peak=maximum(psi[ix,iy])
                    levels=label=="Full cavity" ? collect(range(0.97minimum(psi),-0.0004;length=18)) :
                            [-0.001,-0.0004,-0.0001,-0.00003]
                    if peak>1e-10
                        append!(levels,peak.*[0.015,0.05,0.12,0.25,0.45,0.68,0.88])
                    end
                    p=contour(xy[ix],xy[iy],permutedims(psi[ix,iy]);levels=levels,
                              c=:navy,linewidth=1.25,colorbar=false,aspect_ratio=:equal,
                              title="$label, Re $re",xlabel="x / L",ylabel="y / L")
                    push!(streams,p)
                end
            end
        end
        scatter!(uplot,GHIA_U[:,k+1],GHIA_U[:,1];label="Ghia et al.",markercolor=:white,ms=4,markerstrokecolor=:black)
        scatter!(vplot,GHIA_V[:,1],GHIA_V[:,k+1];label="Ghia et al.",markercolor=:white,ms=4,markerstrokecolor=:black)
        append!(profiles,[uplot,vplot])
    end
    hline!(residual,[STEADY_RATE];label="Steady threshold",ls=:dash,c=:black)
    savefig(residual,joinpath(VALIDATION_OUT,"cavity_residual.png"))
    savefig(plot(profiles...;layout=(2,2),size=(1000,800),margin=4Plots.mm),joinpath(VALIDATION_OUT,"cavity_profiles.png"))
    savefig(plot(streams...;layout=(2,3),size=(1250,820),margin=4Plots.mm),joinpath(VALIDATION_OUT,"cavity_streamlines.png"))
    write_table(joinpath(VALIDATION_OUT,"cavity_summary.csv"),
                "Re,N,u_RMSE,u_max_error,v_RMSE,v_max_error,t,steady_rate,min_div,max_abs_div",permutedims(hcat(results...)))
end

# Independent reference ODE. Eta=y sqrt(U/(nu*x)), u/U=f', and theta=(T-Tinf)/(Tw-Tinf).
# Start f'' at the Blasius shooting value. Normalize the linear thermal solution
# at eta=14 to impose theta(0)=1, theta(infinity)=0. Used only after CFD marching.
function similarity_reference(Pr)
    eta=collect(0:0.01:14)
    data=zeros(length(eta),5)
    data[1,:]=[0,0,0.3320573362151963,0,1]
    rhs(a)=[a[2],a[3],-a[1]*a[3]/2,a[5],-Pr*a[1]*a[5]/2]
    h=eta[2]
    for i in 2:length(eta)
        a=data[i-1,:]
        k1=rhs(a); k2=rhs(a+(h/2)*k1); k3=rhs(a+(h/2)*k2); k4=rhs(a+h*k3)
        data[i,:]=a+(h/6)*(k1+2k2+2k3+k4)
    end
    @assert abs(data[end,2]-1)<1e-8
    (;eta,u=data[:,2],theta=1 .- data[:,4]./data[end,4],wall_slope=1/data[end,4])
end

const PLATE_CASES=((80,0.5,0.25,"plate_coarse"),(120,0.5,0.25,"plate_fine"),
                   (120,0.5,0.5,"plate_tall"),(120,1.,0.25,"plate_upstream"),
                   (160,0.5,0.25,"plate_refined"))

function plate_comparison(ref,tag)
    dir=joinpath(VALIDATION_OUT,tag)
    run=vec(read_table(joinpath(dir,"run.csv")))
    Re,Pr,nx,ny,dx,dy,xmin,height=run[1:8]
    x=xmin .+ ((1:Int(nx)).-0.5).*dx
    y=((1:Int(ny)).-0.5).*dy
    u=readdlm(joinpath(dir,"u.csv"),',',Float64)
    T=readdlm(joinpath(dir,"temperature.csv"),',',Float64)
    rows=Vector{Float64}[]
    for i in findall(x .>= 1000/Re)
        Rex=Re*x[i]
        eta=y .* sqrt(Re/x[i])
        layer=eta .<= 8
        eu=u[i,:] .- [interp1(ref.eta,ref.u,e) for e in eta]
        et=T[i,:] .- [interp1(ref.eta,ref.theta,e) for e in eta]
        cf=4u[i,1]/(Re*dy)
        nu_x=2x[i]*(1-T[i,1])/dy
        push!(rows,[x[i],Rex,5x[i]/sqrt(Rex)/dy,cf,0.664/sqrt(Rex),nu_x,
                    0.332sqrt(Rex)*Pr^(1/3),ref.wall_slope*sqrt(Rex),
                    maximum(abs,eu[layer]),maximum(abs,et[layer]),eu[end],et[end]])
    end
    m=permutedims(hcat(rows...))
    write_table(joinpath(dir,"plate_comparison.csv"),
        "x,Re_x,cells_delta99,Cf,Cf_theory,Nu_x,Nu_correlation,Nu_similarity,max_u_error_eta0_8,max_T_error_eta0_8,top_cell_u_error,top_cell_T_error",m)
    # Earliest resolved station meeting both preselected 3% absolute profile
    # bounds continuously through x/L=0.85 (leave the outlet strip separate).
    interior=findall(m[:,1].<=0.85)
    bad=findlast(i->m[i,3]<5 || max(m[i,9],m[i,10])>0.03,interior)
    first_good=isnothing(bad) ? 1 : bad+1
    onset=first_good<=length(interior) ? m[interior[first_good],1] : NaN
    (;tag,dir,x,y,u,T,dx,dy,height,m,onset)
end

function station_values(case,x0)
    i=clamp(searchsortedlast(case.x,x0),1,length(case.x)-1)
    w=(x0-case.x[i])/(case.x[i+1]-case.x[i])
    (;u=(1-w)*case.u[i,:]+w*case.u[i+1,:],theta=(1-w)*case.T[i,:]+w*case.T[i+1,:])
end

function plate_figures()
    ref=similarity_reference(0.71)
    cases=[plate_comparison(ref,tag) for (_,_,_,tag) in PLATE_CASES]
    write_table(joinpath(VALIDATION_OUT,"blasius_reference.csv"),"eta,u_over_U,theta",hcat(ref.eta,ref.u,ref.theta))
    pu=plot(xlabel="η",ylabel="u / U∞",title="Velocity",xlims=(0,8),legend=:bottomright)
    pt=plot(xlabel="η",ylabel="(T − T∞) / (Tw − T∞)",title="Temperature",xlims=(0,8))
    cfplot=plot(xlabel="Local Reynolds number",ylabel="Local skin friction",title="Wall shear")
    nuplot=plot(xlabel="Local Reynolds number",ylabel="Local Nusselt number",title="Wall heat flux")
    for (ic,c) in enumerate(cases[[1,2,5]])
        ls=(:dash,:dashdot,:solid)[ic]
        for (j,x0) in enumerate((0.50,0.80))
            eta=c.y .* sqrt(10000/x0)
            s=station_values(c,x0)
            cells=5sqrt(x0/10000)/c.dy
            @assert cells>=5
            label=@sprintf("%s, x/L=%.2f",("coarse","fine","refined")[ic],x0)
            co=(:steelblue,:darkorange)[j]
            plot!(pu,[0;eta],[0;s.u];label,ls,c=co,lw=2)
            plot!(pt,[0;eta],[1;s.theta];label,ls,c=co,lw=2)
            write_table(joinpath(c.dir,"station_$(round(Int,100x0)).csv"),"eta,u_over_U,theta",hcat([0;eta],[0;s.u],[1;s.theta]))
        end
        plot!(cfplot,c.m[:,2],c.m[:,4];label=c.tag,ls,lw=2)
        plot!(nuplot,c.m[:,2],c.m[:,6];label=c.tag,ls,lw=2)
    end
    plot!(pu,ref.eta,ref.u;label="Blasius",color=:black,ls=:dot,lw=2)
    plot!(pt,ref.eta,ref.theta;label="Thermal similarity",color=:black,ls=:dot,lw=2)
    m=cases[2].m
    plot!(cfplot,m[:,2],m[:,5];label="Blasius",c=:black,ls=:dot,lw=2)
    plot!(nuplot,m[:,2],m[:,8];label="Similarity ODE",c=:black,ls=:dot,lw=2)
    plot!(nuplot,m[:,2],m[:,7];label="0.332 correlation",c=:grey,ls=:dash)
    savefig(plot(pu,pt,cfplot,nuplot;layout=(2,2),size=(1100,830),margin=4Plots.mm),joinpath(VALIDATION_OUT,"plate_validation.png"))
    compare=plot(xlabel="x / L",ylabel="Maximum profile error, η ≤ 8",title="Velocity and temperature",legend=:topright)
    open(joinpath(VALIDATION_OUT,"plate_summary.csv"),"w") do io
        println(io,"case,x_onset,x_station,cells_delta99,max_u_error_eta0_8,max_T_error_eta0_8,Cf_pct_error,Nu_pct_error_vs_ODE,abs_top_cell_u_error,abs_top_cell_T_error")
        for c in cases
            err=max.(c.m[:,9],c.m[:,10])
            plot!(compare,c.m[:,1],err;label=c.tag,lw=2)
            for x0 in (0.5,0.8,c.m[end,1])
                val(j)=interp1(c.m[:,1],c.m[:,j],x0)
                st=station_values(c,x0)
                eta=c.y .* sqrt(10000/x0)
                layer=eta .<= 8
                eu=st.u .- [interp1(ref.eta,ref.u,e) for e in eta]
                et=st.theta .- [interp1(ref.eta,ref.theta,e) for e in eta]
                println(io,join((c.tag,c.onset,x0,5sqrt(x0/10000)/c.dy,
                                 maximum(abs,eu[layer]),maximum(abs,et[layer]),100*(val(4)/val(5)-1),
                                 100*(val(6)/val(8)-1),abs(eu[end]),abs(et[end])),','))
            end
        end
    end
    hline!(compare,[0.03];label="3% profile threshold",c=:black,ls=:dot)
    savefig(compare,joinpath(VALIDATION_OUT,"plate_domain_sensitivity.png"))
    # Compare alternative domains directly against the fine mesh at identical
    # physical stations and heights, including the common top and outlet strips.
    base=cases[2]
    open(joinpath(VALIDATION_OUT,"plate_domain_changes.csv"),"w") do io
        println(io,"variant,x,max_delta_u_eta0_8,max_delta_T_eta0_8,delta_u_at_baseline_top_cell,delta_T_at_baseline_top_cell,delta_Cf_percent,delta_Nu_percent")
        for c in cases[3:4], x0 in (0.5,0.8,base.x[end])
            p=station_values(base,x0)
            q=station_values(c,x0)
            n=length(base.y)
            @assert c.y[1:n]≈base.y
            du=q.u[1:n]-p.u; dT=q.theta[1:n]-p.theta
            layer=base.y.*sqrt(10000/x0).<=8
            change(j)=100*(interp1(c.m[:,1],c.m[:,j],x0)/interp1(base.m[:,1],base.m[:,j],x0)-1)
            println(io,join((c.tag,x0,maximum(abs,du[layer]),maximum(abs,dT[layer]),du[end],dT[end],change(4),change(6)),','))
        end
    end
end

function validation_report()
    root=VALIDATION_OUT
    cavity=read_table(joinpath(root,"cavity_summary.csv"))
    plate=readdlm(joinpath(root,"plate_summary.csv"),',',Any;skipstart=1)
    domains=readdlm(joinpath(root,"plate_domain_changes.csv"),',',Any;skipstart=1)
    open(joinpath(root,"验证结果.txt"),"w") do io
        println(io,"瞬态求解器验证：顶盖驱动方腔与等温平板")
        println(io,"两个案例复用方柱程序的 WENO5 动量预测、显式 Euler 和非增量压力投影。平板还复用守恒温度推进。")
        println(io,"U=L=1。方腔由静止启动；平板由均匀速度和自由流温度启动。压力用缓存的稀疏 Cholesky 求解。")
        println(io,"稳态判据：所有流体单元各分量每步变化除以 Δt 后，最大绝对值连续一个 L/U 低于 1e-5。")
        println(io,"方腔检查 u,v，平板同时检查 u,v,θ；各工况目录的 residual.csv 记录残差历史。")
        println(io,"\n方腔")
        println(io,"单位正方形，顶盖向右速度 1，四壁不渗透且无滑移。压力四壁齐次 Neumann，并固定一个参考压力。")
        println(io,"中心线误差使用 Ghia 等人表 I、II 的全部 17 个点，速度已按顶盖速度归一化。")
        for row in eachrow(cavity)
            @printf(io,"Re=%d，%d²：u/v RMSE %.5f / %.5f；稳态 t=%.2f，min(div)=%.2e，max|div|=%.2e。\n",
                    Int(row[1]),Int(row[2]),row[3],row[5],row[7],row[9],row[10])
        end
        println(io,"两条 Re=1000 剖面以及 Re=400 的 u 剖面随加密更接近基准。")
        println(io,"Re=400 的 v 全点 RMSE 略增。单列 x=0.9063 的影响如下；上面的主统计保留了原表数据。")
        for n in (32,64)
            v=read_table(joinpath(root,"cavity_Re400_N$(n)","v_benchmark.csv"))
            i=argmin(abs.(v[:,1].-0.9063))
            others=setdiff(axes(v,1),[i])
            @printf(io,"%d²：该点 Ghia %.5f，计算 %.5f；其余 16 点的 RMSE 为 %.5f。\n",
                    n,v[i,2],v[i,3],sqrt(mean(abs2,v[others,4])))
        end
        println(io,"cavity_streamlines.png 的角部放大图使用局部流函数等值线，以显示较弱的二次涡。")
        println(io,"Ghia, Ghia & Shin (1982), Tables I & II. https://doi.org/10.1016/0021-9991(82)90058-4")
        println(io,"\nBlasius 等温平板")
        println(io,"Re_L=10000，Pr=0.71。入口 u=1,v=0,θ=0。x<0 底边滑移、θ=0；0≤x≤1 平板无滑移、θ=1。")
        println(io,"右边 p=0，预测速度和温度取零法向梯度。顶部 p=0，u=1、θ=0，预测 v 取零法向梯度，投影后允许法向流出入。")
        println(io,"基准域 x/L ∈ [-0.5,1]，H/L=0.25；两项域敏感性分别只改变高度为 0.50 或上游长度为 1.00。")
        println(io,"η=y√(U/(νx))，θ=(T−T∞)/(Tw−T∞)。速度与热相似 ODE 仅供后处理；壁面剪切与热流使用半单元距离。")
        println(io,"只在 Re_x≥1000 比较。Cf 比较 0.664/√Re_x；Nu_x 同时比较热相似 ODE 与 0.332√Re_x Pr^(1/3)。")
        println(io,"下表误差分别用 U∞ 和 Tw−T∞ 归一化，取 η≤8 内最大绝对差。Cf、Nu 的带符号相对偏差以理论和热相似 ODE 为参照。")
        for row in eachrow(plate)
            @printf(io,"%s，x/L=%.4f，δ99/Δy=%.2f，剖面误差 u=%.2f%%、θ=%.2f%%，Cf 偏差 %+.2f%%，Nu 偏差 %+.2f%%。\n",
                    row[1],row[3],row[4],100row[5],100row[6],row[7],row[8])
        end
        println(io,"剖面接近位置：从该单元中心到 x/L=0.85，两条剖面在 η≤8 的误差持续≤3%，且理论 δ99 至少跨 5 格。")
        for row in eachrow(plate)
            row[3]==0.5 || continue
            println(io,row[1],"：",isfinite(row[2]) ? @sprintf("x/L=%.4f",row[2]) : "截至 0.85 未达到该条件")
        end
        println(io,"在固定基准细网格间距下，以下列出改变边界位置的影响。末站取最后一列单元中心。")
        for row in eachrow(domains)
            @printf(io,"%s，x/L=%.4f，对基准域 max|Δu|=%.4g、max|Δθ|=%.4g；原顶边内首层 Δu=%+.3g、Δθ=%+.3g；Cf %+.2f%%、Nu %+.2f%%。\n",
                    row[1],row[2],row[3],row[4],row[5],row[6],row[7],row[8])
        end
        println(io,"plate_comparison.csv 给出各站剖面偏差、壁面量与邻顶单元的差异。最末站还受出口条件影响，单独列出。")
        println(io,"参考：NASA SP-290, Turbine Design and Application, Vol. 3 (1975). https://ntrs.nasa.gov/citations/19750016669")
    end
end

function main_validation(args=ARGS)
    mode=isempty(args) ? "all" : only(args)
    mode in ("all","cavity","plate","plots") || error("Choose all, cavity, plate or plots")
    if mode in ("all","cavity")
        for re in (400,1000), n in (32,64)
            simulate_cavity(re,n)
        end
    end
    if mode in ("all","plate")
        for config in PLATE_CASES
            simulate_plate(config...)
        end
    end
    mode in ("all","cavity","plots") && cavity_figures()
    mode in ("all","plate","plots") && plate_figures()
    mode in ("all","plots") && validation_report()
end
if abspath(PROGRAM_FILE)==@__FILE__
    main_validation()
end
