
#include "mfem.hpp"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

#include <vector>
#include <limits>
#include <algorithm>


using namespace mfem;

// Parameters
static const real_t PI = 3.14159265358979323846;

static const real_t dt = 2.0e-4;
static const real_t final_time = 0.02;

// Regularization of |grad(phi)|.
static const real_t eps = 1.0e-6; // 1e-8
static const real_t delta = 1.0e-4;

// Reinitialize the level-set function every N accepted time steps.
static const int reinit_frequency = 10;

// Tolerance used when extracting the zero contour.
static const real_t contour_tolerance = 1.0e-12;

// Initial sine-wave level-set function
// phi(x,y) = y - 0.5 - 0.1 sin(2 pi x)
// real_t InitialPhi(const Vector &x)
// {
//     return x(1) - 0.5 - 0.1 * std::sin(2.0 * PI * x(0));
// }


// Circle
static const real_t R = 0.2;
static const real_t cx = 0.5;
static const real_t cy = 0.5;

real_t InitialPhi(const Vector &x)
{
    const real_t dx = x(0) - 0.5;
    const real_t dy = x(1) - 0.5;

    return std::sqrt(dx * dx + dy * dy + delta * delta) - 0.2;
}



// Four-lobed initial curve

// static const real_t R = 0.20;
// static const real_t amplitude = 0.25;

// static const real_t cx = 0.5;
// static const real_t cy = 0.5;

// real_t InitialPhi(const Vector &x)
// {
//     const real_t dx = x(0) - cx;
//     const real_t dy = x(1) - cy;

//     const real_t r = std::sqrt(dx * dx + dy * dy);

//     // Avoid the polar-coordinate singularity at the origin.
//     if (r < 1.0e-12)
//     {
//         return -R;
//     }

//     const real_t theta = std::atan2(dy, dx);

//     // Radial location of the four-lobed interface.
//     const real_t boundary_radius =
//         R * (1.0 + amplitude * std::cos(4.0 * theta));

//     return r - boundary_radius;
// }



// WALKINGTON INTEGRATOR
class WalkingtonIntegrator : public NonlinearFormIntegrator
{
private:

    const GridFunction &u_old;
    real_t dt;
    real_t eps;

public:

    WalkingtonIntegrator(const GridFunction &u_old_,
                         real_t dt_,
                         real_t eps_)
        : u_old(u_old_), dt(dt_), eps(eps_)
    {
    }

    // Override assemble residual

    void AssembleElementVector(
        const FiniteElement &el,
        ElementTransformation &Tr,
        const Vector &elfun,
        Vector &elvect) override
    {
        const int nd = el.GetDof();
        const int dim = el.GetDim();

        elvect.SetSize(nd);
        elvect = 0.0;

        Vector shape(nd);
        DenseMatrix dshape(nd, dim);

        Vector grad_u(dim);
        Vector grad_old(dim);

        Vector grad_test(dim);

        const IntegrationRule &ir =
            IntRules.Get(el.GetGeomType(), 2 * el.GetOrder() + 2);

        for (int q = 0; q < ir.GetNPoints(); q++)
        {
            const IntegrationPoint &ip = ir.IntPoint(q);

            Tr.SetIntPoint(&ip);

            // Basis functions and physical gradients.
            el.CalcShape(ip, shape);
            el.CalcPhysDShape(Tr, dshape);

            // Current solution and its gradient.
            const real_t uq = shape * elfun;

            grad_u = 0.0;
            dshape.MultTranspose(elfun, grad_u);

            // Old solution and its gradient.
            const real_t uold_q = u_old.GetValue(Tr, ip);

            u_old.GetGradient(Tr, grad_old);

            const real_t norm_u =
                std::sqrt(grad_u * grad_u + eps * eps);

            const real_t norm_old =
                std::sqrt(grad_old * grad_old + eps * eps);

            const real_t D = norm_u + norm_old;

            const real_t weight = ip.weight * Tr.Weight();

            const real_t time_term =
                (uq - uold_q) / (dt * D);

            // Assemble residual.
            // R(u;v) = int [ (u-u_old)/(dt D) v
            //          + grad(u).grad(v)/D ] dx
            for (int i = 0; i < nd; i++)
            {
                real_t grad_dot_test = 0.0;

                for (int d = 0; d < dim; d++)
                {
                    grad_dot_test +=
                        grad_u(d) * dshape(i, d);
                }

                elvect(i) += weight *
                    (time_term * shape(i)
                     + grad_dot_test / D);
            }
        }
    }

    // Override Jacobian

    void AssembleElementGrad(
        const FiniteElement &el,
        ElementTransformation &Tr,
        const Vector &elfun,
        DenseMatrix &elmat) override
    {
        const int nd = el.GetDof();
        const int dim = el.GetDim();

        elmat.SetSize(nd);
        elmat = 0.0;

        Vector shape(nd);
        DenseMatrix dshape(nd, dim);

        Vector grad_u(dim);
        Vector grad_old(dim);

        const IntegrationRule &ir =
            IntRules.Get(el.GetGeomType(), 2 * el.GetOrder() + 2);

        for (int q = 0; q < ir.GetNPoints(); q++)
        {
            const IntegrationPoint &ip = ir.IntPoint(q);

            Tr.SetIntPoint(&ip);

            el.CalcShape(ip, shape);
            el.CalcPhysDShape(Tr, dshape);

            const real_t uq = shape * elfun;

            grad_u = 0.0;
            dshape.MultTranspose(elfun, grad_u);

            const real_t uold_q = u_old.GetValue(Tr, ip);

            u_old.GetGradient(Tr, grad_old);

            const real_t norm_u =
                std::sqrt(grad_u * grad_u + eps * eps);

            const real_t norm_old =
                std::sqrt(grad_old * grad_old + eps * eps);

            const real_t D = norm_u + norm_old;

            const real_t D2 = D * D;

            const real_t weight = ip.weight * Tr.Weight();

            const real_t time_difference = uq - uold_q;

            // dD/du_j = grad(u).grad(phi_j) / |grad(u)|_eps
            Vector dD(nd);

            for (int j = 0; j < nd; j++)
            {
                real_t value = 0.0;

                for (int d = 0; d < dim; d++)
                {
                    value += grad_u(d) * dshape(j, d);
                }

                dD(j) = value / norm_u;
            }

            for (int i = 0; i < nd; i++)
            {
                real_t grad_u_dot_gradi = 0.0;

                for (int d = 0; d < dim; d++)
                {
                    grad_u_dot_gradi +=
                        grad_u(d) * dshape(i, d);
                }

                for (int j = 0; j < nd; j++)
                {
                    real_t grad_dot = 0.0;

                    for (int d = 0; d < dim; d++)
                    {
                        grad_dot +=
                            dshape(i, d) * dshape(j, d);
                    }

                    const real_t mass_part =
                        shape(i) * shape(j) / (dt * D);

                    const real_t mass_denominator_part =
                        -time_difference * shape(i) *
                        dD(j) / (dt * D2);

                    const real_t stiffness_part =
                        grad_dot / D;

                    const real_t stiffness_denominator_part =
                        -grad_u_dot_gradi * dD(j) / D2;

                    elmat(i, j) += weight *
                        (mass_part
                         + mass_denominator_part
                         + stiffness_part
                         + stiffness_denominator_part);
                }
            }
        }
    }
};

// Compute regularized energy
// E_eps(phi) = int_Omega sqrt(|grad(phi)|^2 + eps^2) dx

real_t ComputeEnergy(const GridFunction &phi,
                     const Mesh &mesh,
                     real_t eps)
{
    real_t energy = 0.0;

    Vector grad_phi(mesh.Dimension());

    for (int e = 0; e < mesh.GetNE(); e++)
    {
        ElementTransformation *Tr =
            const_cast<Mesh &>(mesh).GetElementTransformation(e);

        const FiniteElement *el =
            phi.FESpace()->GetFE(e);

        const IntegrationRule &ir =
            IntRules.Get(el->GetGeomType(), 2 * el->GetOrder() + 2);

        for (int q = 0; q < ir.GetNPoints(); q++)
        {
            const IntegrationPoint &ip = ir.IntPoint(q);

            Tr->SetIntPoint(&ip);

            phi.GetGradient(*Tr, grad_phi);

            const real_t norm_grad =
                std::sqrt(grad_phi * grad_phi + eps * eps);

            const real_t weight =
                ip.weight * Tr->Weight();

            energy += weight * norm_grad;
        }
    }

    return energy;
}

// Analytical solution for the circle

struct RadiusStats
{
    real_t average;
    real_t minimum;
    real_t maximum;
    real_t contour_length;
};

struct Point2D
{
    real_t x, y;
};

bool ComputeContourRadius(const GridFunction &phi,
                          Mesh &mesh,
                          real_t cx,
                          real_t cy,
                          real_t delta,
                          RadiusStats &stats)
{
    std::vector<Point2D> points;
    real_t integral = 0.0;
    real_t total_length = 0.0;

    real_t rmin = std::numeric_limits<real_t>::max();
    real_t rmax = 0.0;

    // Reference vertices of a triangle.
    const real_t vx[3] = {0.0, 1.0, 0.0};
    const real_t vy[3] = {0.0, 0.0, 1.0};

    // Triangle edges.
    const int edges[3][2] = {
        {0, 1}, {1, 2}, {2, 0}
    };

    const real_t tol = 1.0e-12;

    for (int e = 0; e < mesh.GetNE(); e++)
    {
        ElementTransformation *Tr =
            mesh.GetElementTransformation(e);

        Point2D p[3];
        real_t f[3];

        // Evaluate phi at the three physical vertices.
        for (int i = 0; i < 3; i++)
        {
            IntegrationPoint ip;
            ip.x = vx[i];
            ip.y = vy[i];
            ip.weight = 1.0;

            Vector physical_point(2);
            Tr->Transform(ip, physical_point);

            p[i] = {physical_point(0), physical_point(1)};
            f[i] = phi.GetValue(*Tr, ip);
        }

        // Find intersections of the zero contour with the edges.
        std::vector<Point2D> intersections;

        auto add_point = [&](const Point2D &q)
        {
            for (const auto &existing : intersections)
            {
                const real_t dx = q.x - existing.x;
                const real_t dy = q.y - existing.y;

                if (dx * dx + dy * dy < tol * tol)
                    return;
            }

            intersections.push_back(q);
        };

        for (int k = 0; k < 3; k++)
        {
            const int i = edges[k][0];
            const int j = edges[k][1];

            if (std::abs(f[i]) < tol)
                add_point(p[i]);

            if (std::abs(f[j]) < tol)
                add_point(p[j]);

            if ((f[i] < -tol && f[j] > tol) ||
                (f[i] > tol && f[j] < -tol))
            {
                const real_t theta = f[i] / (f[i] - f[j]);

                Point2D q;
                q.x = p[i].x + theta * (p[j].x - p[i].x);
                q.y = p[i].y + theta * (p[j].y - p[i].y);

                add_point(q);
            }
        }

        // A regular zero contour intersects a triangle in a segment.
        if (intersections.size() != 2)
            continue;

        const Point2D a = intersections[0];
        const Point2D b = intersections[1];

        const real_t dx = b.x - a.x;
        const real_t dy = b.y - a.y;
        const real_t length = std::sqrt(dx * dx + dy * dy);

        if (length < tol)
            continue;

        // Regularized radius at a point on the contour.
        auto radius = [&](real_t x, real_t y)
        {
            const real_t rx = x - cx;
            const real_t ry = y - cy;

            return std::sqrt(rx * rx + ry * ry + delta * delta);
        };

        // Two-point Gauss quadrature for the radius integral.
        const real_t s1 = 0.5 - 0.5 / std::sqrt(3.0);
        const real_t s2 = 0.5 + 0.5 / std::sqrt(3.0);

        const real_t r1 = radius(a.x + s1 * dx,
                                 a.y + s1 * dy);

        const real_t r2 = radius(a.x + s2 * dx,
                                 a.y + s2 * dy);

        integral += length * 0.5 * (r1 + r2);
        total_length += length;

        // Maximum radius occurs at an endpoint.
        rmax = std::max(rmax, std::max(radius(a.x, a.y),
                                      radius(b.x, b.y)));

        // Minimum radius is found by projecting the center onto
        // the line segment and clipping the projection to [0,1].
        const real_t denom = dx * dx + dy * dy;

        real_t smin =
            ((cx - a.x) * dx + (cy - a.y) * dy) / denom;

        smin = std::max(0.0, std::min(1.0, smin));

        const real_t xmin = a.x + smin * dx;
        const real_t ymin = a.y + smin * dy;

        rmin = std::min(rmin, radius(xmin, ymin));
    }

    if (total_length < tol)
        return false;

    stats.average = integral / total_length;
    stats.minimum = rmin;
    stats.maximum = rmax;
    stats.contour_length = total_length;

    return true;
}


struct ContourSegment
{
    real_t ax, ay;
    real_t bx, by;
};


// Squared distance from a point to a line segment.
real_t SquaredDistanceToSegment(
    real_t px,
    real_t py,
    const ContourSegment &segment)
{
    const real_t dx = segment.bx - segment.ax;
    const real_t dy = segment.by - segment.ay;

    const real_t length_squared = dx * dx + dy * dy;

    if (length_squared < contour_tolerance * contour_tolerance)
    {
        const real_t ex = px - segment.ax;
        const real_t ey = py - segment.ay;

        return ex * ex + ey * ey;
    }

    // Project the point onto the line containing the segment.
    real_t s =
        ((px - segment.ax) * dx +
         (py - segment.ay) * dy) / length_squared;

    // Restrict the projection to the segment.
    s = std::max(0.0, std::min(1.0, s));

    const real_t qx = segment.ax + s * dx;
    const real_t qy = segment.ay + s * dy;

    const real_t ex = px - qx;
    const real_t ey = py - qy;

    return ex * ex + ey * ey;
}


// Extract the piecewise-linear zero contour as a collection
// of line segments.
bool ExtractZeroContour(
    const GridFunction &phi,
    Mesh &mesh,
    std::vector<ContourSegment> &segments)
{
    segments.clear();

    // Reference vertices of a triangle.
    const real_t vx[3] = {0.0, 1.0, 0.0};
    const real_t vy[3] = {0.0, 0.0, 1.0};

    // Triangle edges.
    const int edges[3][2] = {
        {0, 1}, {1, 2}, {2, 0}
    };

    for (int e = 0; e < mesh.GetNE(); e++)
    {
        ElementTransformation *Tr =
            mesh.GetElementTransformation(e);

        Point2D p[3];
        real_t f[3];

        // Evaluate phi at the physical triangle vertices.
        for (int i = 0; i < 3; i++)
        {
            IntegrationPoint ip;
            ip.x = vx[i];
            ip.y = vy[i];
            ip.weight = 1.0;

            Vector physical_point(2);
            Tr->Transform(ip, physical_point);

            p[i] = {physical_point(0), physical_point(1)};
            f[i] = phi.GetValue(*Tr, ip);
        }

        std::vector<Point2D> intersections;

        auto add_point = [&](const Point2D &q)
        {
            for (const auto &existing : intersections)
            {
                const real_t dx = q.x - existing.x;
                const real_t dy = q.y - existing.y;

                if (dx * dx + dy * dy <
                    contour_tolerance * contour_tolerance)
                {
                    return;
                }
            }

            intersections.push_back(q);
        };

        // Find intersections with the three triangle edges.
        for (int k = 0; k < 3; k++)
        {
            const int i = edges[k][0];
            const int j = edges[k][1];

            if (std::abs(f[i]) < contour_tolerance)
            {
                add_point(p[i]);
            }

            if (std::abs(f[j]) < contour_tolerance)
            {
                add_point(p[j]);
            }

            if ((f[i] < -contour_tolerance &&
                 f[j] > contour_tolerance) ||
                (f[i] > contour_tolerance &&
                 f[j] < -contour_tolerance))
            {
                const real_t theta = f[i] / (f[i] - f[j]);

                Point2D q;
                q.x = p[i].x + theta * (p[j].x - p[i].x);
                q.y = p[i].y + theta * (p[j].y - p[i].y);

                add_point(q);
            }
        }

        // A regular zero contour intersects a triangle in a segment.
        if (intersections.size() != 2)
        {
            continue;
        }

        const Point2D a = intersections[0];
        const Point2D b = intersections[1];

        const real_t dx = b.x - a.x;
        const real_t dy = b.y - a.y;

        if (dx * dx + dy * dy <
            contour_tolerance * contour_tolerance)
        {
            continue;
        }

        segments.push_back({a.x, a.y, b.x, b.y});
    }

    return !segments.empty();
}


// Replace phi by a nodal approximation of the signed-distance
// function to its current zero contour.
bool ReinitializeSignedDistance(
    GridFunction &phi,
    Mesh &mesh)
{
    if (mesh.Dimension() != 2)
    {
        std::cerr
            << "Signed-distance reinitialization requires a 2D mesh.\n";
        return false;
    }

    std::vector<ContourSegment> segments;

    if (!ExtractZeroContour(phi, mesh, segments))
    {
        std::cerr
            << "Could not extract the zero contour. "
            << "Skipping reinitialization.\n";
        return false;
    }

    FiniteElementSpace *fes = phi.FESpace();

    GridFunction phi_reinitialized(fes);

    real_t min_distance =
        std::numeric_limits<real_t>::max();

    real_t max_distance = 0.0;

    // Compute signed distances at all mesh vertices.
    for (int v = 0; v < mesh.GetNV(); v++)
    {
        const real_t *vertex = mesh.GetVertex(v);

        const real_t x = vertex[0];
        const real_t y = vertex[1];

        // Find the distance to the nearest contour segment.
        real_t min_distance_squared =
            std::numeric_limits<real_t>::max();

        for (const auto &segment : segments)
        {
            const real_t distance_squared =
                SquaredDistanceToSegment(x, y, segment);

            min_distance_squared =
                std::min(min_distance_squared,
                         distance_squared);
        }

        const real_t distance =
            std::sqrt(min_distance_squared);

        // Obtain the scalar P1 degree of freedom associated
        // with this mesh vertex.
        Array<int> vertex_dofs;
        fes->GetVertexDofs(v, vertex_dofs);

        if (vertex_dofs.Size() != 1)
        {
            std::cerr
                << "Unexpected number of vertex DOFs. "
                << "This implementation assumes scalar P1 H1 elements.\n";
            return false;
        }

        int dof = vertex_dofs[0];

        // Decode MFEM's signed degree-of-freedom convention.
        if (dof < 0)
        {
            dof = -1 - dof;
        }

        // Preserve the sign of the original level-set function.
        const real_t old_value = phi(dof);

        if (std::abs(old_value) < contour_tolerance)
        {
            phi_reinitialized(dof) = 0.0;
        }
        else if (old_value > 0.0)
        {
            phi_reinitialized(dof) = distance;
        }
        else
        {
            phi_reinitialized(dof) = -distance;
        }

        min_distance = std::min(min_distance, distance);
        max_distance = std::max(max_distance, distance);
    }

    // Replace the original level-set function.
    phi = phi_reinitialized;

    std::cout
        << "Signed-distance reinitialization completed.\n"
        << "  Number of contour segments: " << segments.size() << "\n"
        << "  Minimum nodal distance: " << min_distance << "\n"
        << "  Maximum nodal distance: " << max_distance << "\n";

    return true;
}

class CountingGMRESSolver : public GMRESSolver
{
private:
    mutable long long total_iterations = 0;
    mutable int solve_count = 0;

public:
    void Mult(const Vector &b, Vector &x) const override
    {
        // Perform the usual GMRES solve.
        GMRESSolver::Mult(b, x);

        // Accumulate statistics from this linear solve.
        total_iterations += GetNumIterations();
        solve_count++;
    }

    void ResetCounts()
    {
        total_iterations = 0;
        solve_count = 0;
    }

    long long GetTotalIterations() const
    {
        return total_iterations;
    }

    int GetSolveCount() const
    {
        return solve_count;
    }

    real_t GetAverageIterations() const
    {
        return solve_count > 0
            ? static_cast<real_t>(total_iterations) / solve_count
            : 0.0;
    }
};


// Main

int main(int argc, char *argv[])
{
    // Mesh.
    const int nx = 320;
    const int ny = 320;

    Mesh mesh = Mesh::MakeCartesian2D(
        nx, ny,
        Element::TRIANGLE,
        true,
        1.0, 1.0
    );

    mesh.EnsureNodes();

    // Finite-element space.
    const int order = 1;

    H1_FECollection fec(order, mesh.Dimension());

    FiniteElementSpace fes(&mesh, &fec);

    // Initial solution.
    GridFunction phi(&fes);

    FunctionCoefficient initial_coefficient(InitialPhi);

    phi.ProjectCoefficient(initial_coefficient);

    // Save mesh.
    {
        std::ofstream mesh_file("mcf.mesh");
        mesh.Print(mesh_file);
    }

    // Save initial condition.
    {
        std::ofstream out("phi_0000.gf");
        phi.Save(out);
    }

    // All boundary values are held fixed.
    // This means the Newton correction vanishes on the boundary.
    Array<int> ess_bdr(mesh.bdr_attributes.Max());
    ess_bdr = 1;

    // Nonlinear form. The integrator references phi, which is
    // updated after every successful time step.
    NonlinearForm F(&fes);

    F.AddDomainIntegrator(
        new WalkingtonIntegrator(phi, dt, eps)
    );

    F.SetEssentialBC(ess_bdr);

    // Newton solver.
    NewtonSolver newton;
    CountingGMRESSolver gmres;

    gmres.SetRelTol(1.0e-10);
    gmres.SetAbsTol(1.0e-12);
    gmres.SetMaxIter(500);
    gmres.SetKDim(100);
    gmres.SetPrintLevel(0);

    newton.SetSolver(gmres);
    newton.SetOperator(F);

    newton.SetRelTol(1.0e-7);
    newton.SetAbsTol(1.0e-9);
    newton.SetMaxIter(30);
    newton.SetPrintLevel(1);

    // True-dof solution vector.
    Vector x(fes.GetTrueVSize());
    Vector zero(fes.GetTrueVSize());

    zero = 0.0;

    phi.GetTrueDofs(x);

    const int nsteps =
        static_cast<int>(std::round(final_time / dt));

    std::cout << "\nWalkington equation (5)\n";
    std::cout << "Number of elements: " << mesh.GetNE() << "\n";
    std::cout << "Number of true dofs: "
              << fes.GetTrueVSize() << "\n";
    std::cout << "Time step: " << dt << "\n";
    std::cout << "Number of steps: " << nsteps << "\n\n";

    
    // Generate files for Energy output
    std::ofstream energy_file("energy.csv");

    energy_file << "time,energy\n";
    energy_file << std::setprecision(16);

    // Initial energy at t = 0.
    real_t energy = ComputeEnergy(phi, mesh, eps);

    energy_file << 0.0 << "," << energy << "\n";

    std::cout << "Initial energy: " << energy << "\n";

    // std::ofstream radius_file("radius_error.csv");

    // // Initialize file for error of radius vs analytical solution
    // radius_file << "time,numerical_radius,exact_radius,"
    //             << "absolute_error,relative_error,"
    //             << "minimum_radius,maximum_radius,contour_length\n";

    // radius_file << std::setprecision(16);

    std::ofstream stats_file("solver_stats.csv");

    stats_file
        << "step,time,newton_iterations,gmres_solves,"
        << "gmres_total_iterations,gmres_average_iterations\n";

    stats_file << std::setprecision(16);

    long long total_newton_iterations = 0;
    long long total_gmres_iterations = 0;
    long long total_gmres_solves = 0;

    int successful_steps = 0;

    // Time loop
    for (int n = 0; n < nsteps; n++)
    {
        const real_t t = (n + 1) * dt;

        // Start Newton from the previous time step.
        phi.GetTrueDofs(x);

        std::cout << "\nTime step " << n + 1
                << " / " << nsteps
                << ", t = " << t << "\n";

        // Reset GMRES counters for this time step.
        gmres.ResetCounts();

        // Solve F(phi^{n+1}) = 0.
        newton.Mult(zero, x);

        // Do not accept a failed Newton iterate.
        if (!newton.GetConverged())
        {
            std::cerr << "Newton failed at time step "
                    << n + 1 << ".\n";
            break;
        }

        // Collect statistics after the solve.
        const int newton_iterations = newton.GetNumIterations();
        const int gmres_solves = gmres.GetSolveCount();
        const long long gmres_total = gmres.GetTotalIterations();
        const real_t gmres_average = gmres.GetAverageIterations();

        stats_file
            << n + 1 << ","
            << t << ","
            << newton_iterations << ","
            << gmres_solves << ","
            << gmres_total << ","
            << gmres_average << "\n";

        stats_file.flush();

        // Accumulate statistics over successful time steps.
        total_newton_iterations += newton_iterations;
        total_gmres_iterations += gmres_total;
        total_gmres_solves += gmres_solves;

        successful_steps++;

        // Update the solution.
        phi.SetFromTrueDofs(x);

        // Compute and save the energy.
        energy = ComputeEnergy(phi, mesh, eps);

        // reinitialization.

        if ((n + 1) % reinit_frequency == 0)
        {
            RadiusStats radius_before;
            RadiusStats radius_after;

            const bool have_radius_before =
                ComputeContourRadius(
                    phi, mesh, cx, cy, delta, radius_before);

            std::cout
                << "\nReinitializing signed-distance function "
                << "at time step " << n + 1 << "...\n";

            const bool reinit_success =
                ReinitializeSignedDistance(phi, mesh);

            if (reinit_success && have_radius_before)
            {
                const bool have_radius_after =
                    ComputeContourRadius(
                        phi, mesh, cx, cy, delta, radius_after);

                if (have_radius_after)
                {
                    const real_t contour_change =
                        std::abs(
                            radius_after.average -
                            radius_before.average);

                    std::cout
                        << "  Radius before reinitialization: "
                        << radius_before.average << "\n"
                        << "  Radius after reinitialization:  "
                        << radius_after.average << "\n"
                        << "  Change in average radius:      "
                        << contour_change << "\n";
                }
            }
        }


        energy_file << t << "," << energy << "\n";
        energy_file.flush();

        std::cout << "Energy: " << std::setprecision(12)
                << energy << "\n";

        // Save solution.
        std::ostringstream filename;
        filename << "phi_"
                << std::setw(4) << std::setfill('0')
                << n + 1 << ".gf";

        std::ofstream out(filename.str());
        phi.Save(out);

        std::cout << "Saved " << filename.str() << "\n";

        // RadiusStats stats;

        // if (ComputeContourRadius(phi, mesh, cx, cy, delta, stats))
        // {
        //     const real_t exact_radius =
        //         std::sqrt(R * R - 2.0 * t);

        //     const real_t absolute_error =
        //         std::abs(stats.average - exact_radius);

        //     const real_t relative_error =
        //         absolute_error / exact_radius;

        //     radius_file << t << ","
        //                 << stats.average << ","
        //                 << exact_radius << ","
        //                 << absolute_error << ","
        //                 << relative_error << ","
        //                 << stats.minimum << ","
        //                 << stats.maximum << ","
        //                 << stats.contour_length << "\n";

        //     radius_file.flush();

        //     std::cout << "t = " << t
        //             << ", numerical radius = " << stats.average
        //             << ", exact radius = " << exact_radius
        //             << ", error = " << absolute_error
        //             << std::endl;
        // }
        // else
        // {
        //     std::cout << "No zero contour found at t = "
        //             << t << std::endl;
        // }
    }

    if (successful_steps > 0)
    {
        const real_t average_newton =
            static_cast<real_t>(total_newton_iterations)
            / successful_steps;

        const real_t average_gmres_per_step =
            static_cast<real_t>(total_gmres_iterations)
            / successful_steps;

        const real_t average_gmres_per_solve =
            total_gmres_solves > 0
            ? static_cast<real_t>(total_gmres_iterations)
            / total_gmres_solves
            : 0.0;

        std::cout << "\nSolver statistics\n";
        std::cout << "Successful time steps: "
                << successful_steps << "\n";

        std::cout << "Average Newton iterations per time step: "
                << average_newton << "\n";

        std::cout << "Average GMRES iterations per time step: "
                << average_gmres_per_step << "\n";

        std::cout << "Average GMRES iterations per linear solve: "
                << average_gmres_per_solve << "\n";
    }

    energy_file.close();


    std::cout << "\nFinished.\n";

    return 0;
}
