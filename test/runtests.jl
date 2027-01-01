using SciMLTesting
using TOML
using Pkg

# Remove this fallback once Core passes with the released PoCL backend on Linux i686.
if Sys.islinux() && Sys.ARCH === :i686 &&
        current_group() in ("Core", "Core 32-bit", "All", "Everything")
    jlarrays_compatible = any(values(Pkg.dependencies())) do info
        info.name == "JLArrays" &&
            (info.version isa VersionNumber) &&
            v"0.3" <= info.version < v"0.4"
    end
    # Keep a compatible resolution active so the pins in the Pkg.test environment survive.
    # An incompatible resolution is re-resolved here and can still lose those pins.
    if !jlarrays_compatible
        # Reuse the Pkg.test project and select the Julia CPU backend from JLArrays 0.3.
        project = TOML.parsefile(Base.active_project())
        project["compat"]["JLArrays"] = "0.3"
        group_dir = mktempdir()
        open(joinpath(group_dir, "Project.toml"), "w") do io
            TOML.print(io, project)
        end
        activate_group_env(group_dir; parent = dirname(@__DIR__))
    end
end

run_tests()
