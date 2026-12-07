#include "mfem.hpp"

#include <algorithm>
#include <filesystem>  
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace mfem;

int main(int argc, char *argv[])
{
    // Usage:
    //   ./convert_gf_to_vtk [data-directory] [mesh-file]
    // Defaults are intended for running from the project root.
    const fs::path data_dir = (argc > 1)
        ? fs::path(argv[1])
        : fs::path("build/walk_petal");

    const fs::path mesh_file = (argc > 2)
        ? fs::path(argv[2])
        : "mcf.mesh";

    // Put converted files in a separate directory to keep the .gf files intact.
    const fs::path output_dir = data_dir / "vtk";

    if (!fs::exists(data_dir) || !fs::is_directory(data_dir))
    {
        std::cerr << "Error: data directory does not exist: "
                  << data_dir << '\n';
        return 1;
    }

    if (!fs::exists(mesh_file))
    {
        std::cerr << "Error: mesh file not found: " << mesh_file << '\n';
        return 1;
    }

    std::vector<fs::path> gf_files;
    for (const auto &entry : fs::directory_iterator(data_dir))
    {
        if (entry.is_regular_file() && entry.path().extension() == ".gf")
        {
            gf_files.push_back(entry.path());
        }
    }

    std::sort(gf_files.begin(), gf_files.end());

    if (gf_files.empty())
    {
        std::cerr << "No .gf files found in " << data_dir << '\n';
        return 1;
    }

    fs::create_directories(output_dir);

    // The same mesh is used for all saved GridFunctions.
    Mesh mesh(mesh_file.string().c_str(), 1, 1);

    constexpr int ref = 1;
    int converted = 0;

    for (const fs::path &gf_file : gf_files)
    {
        std::cout << "Converting " << gf_file.filename().string();

        std::ifstream gf_in(gf_file);
        if (!gf_in)
        {
            std::cerr << "\nWarning: could not open " << gf_file << '\n';
            continue;
        }

        // The GridFunction file contains its finite-element-space information.
        GridFunction gf(&mesh, gf_in);

        fs::path vtk_file = output_dir / gf_file.filename();
        vtk_file.replace_extension(".vtk");

        std::ofstream vtk_out(vtk_file);
        if (!vtk_out)
        {
            std::cerr << "\nWarning: could not create " << vtk_file << '\n';
            continue;
        }

        // MFEM requires the mesh to be written before the field data.
        // The same refinement factor must be used for both calls.
        mesh.PrintVTK(vtk_out, ref);
        gf.SaveVTK(vtk_out, "phi", ref);

        if (!vtk_out.good())
        {
            std::cerr << "\nWarning: write failed for " << vtk_file << '\n';
            continue;
        }

        ++converted;
        std::cout << " -> " << vtk_file.filename().string() << '\n';
    }

    std::cout << "\nConverted " << converted << " of "
              << gf_files.size() << " .gf files.\n"
              << "VTK files are in: " << output_dir << '\n';

    return (converted == static_cast<int>(gf_files.size())) ? 0 : 2;
}
