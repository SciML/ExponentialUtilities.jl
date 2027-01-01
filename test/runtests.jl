using SciMLTesting
using TOML

# Remove this fallback once Core passes with the released PoCL backend on Linux i686.
if Sys.islinux() && Sys.ARCH === :i686 &&
        current_group() in ("Core", "Core 32-bit", "All", "Everything")
    # Reuse the Pkg.test project and select the Julia CPU backend from JLArrays 0.3.
    project = TOML.parsefile(Base.active_project())
    project["compat"]["JLArrays"] = "0.3"
    group_dir = mktempdir()
    open(joinpath(group_dir, "Project.toml"), "w") do io
        TOML.print(io, project)
    end
    activate_group_env(group_dir; parent = dirname(@__DIR__))
end

run_tests()
