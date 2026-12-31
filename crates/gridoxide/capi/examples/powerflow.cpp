// The same thing through the C++ wrapper — RAII, std::vector, exceptions.
//
// Compare with powerflow.c beside it: no manual free, no status checks in the
// happy path, no malloc. Both link the same library.
//
// The book includes what is between the ANCHOR comments.
//
//   usage: powerflow_cpp <network.json>

#include "gridoxide.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

// ANCHOR: solve
gridoxide::PowerFlow solve(const std::string &path) {
    auto options = gridoxide::PowerFlow::default_options();
    options.s_base_va = 1e8; // pglib documents are per-unit on 100 MVA

    auto pf = gridoxide::PowerFlow::from_pgm_file(path, options);
    pf.solve();

    const auto vm = pf.voltage_magnitude();
    const auto [p, q] = pf.branch_flow();
    std::printf("%.4f pu at the first bus, %.4f + j%.4f pu into the first branch\n", vm[0], p[0],
                q[0]);
    return pf;
}
// ANCHOR_END: solve

// ANCHOR: string
gridoxide::PowerFlow from_text(const std::string &json) {
    return gridoxide::PowerFlow::from_pgm_string(json);
}
// ANCHOR_END: string

// ANCHOR: arrays
gridoxide::PowerFlow two_buses() {
    std::vector<gridoxide_bus> buses(2); // all zero
    buses[0].bus_type = GRIDOXIDE_BUS_TYPE_SLACK;
    buses[0].voltage_magnitude = 1.0;
    buses[1].bus_type = GRIDOXIDE_BUS_TYPE_PQ;
    buses[1].voltage_magnitude = 1.0;
    buses[1].p_spec = -0.5; // a load

    std::vector<gridoxide_line> lines(1);
    lines[0].from = 0;
    lines[0].to = 1;
    lines[0].x = 0.1;
    return gridoxide::PowerFlow::from_arrays(buses, lines);
}
// ANCHOR_END: arrays

int main(int argc, char **argv) {
    if (argc != 2) {
        std::cerr << "usage: " << argv[0] << " <network.json>\n";
        return 2;
    }

    try {
        // Only meaningful against a prebuilt library, where the header and the
        // binary can drift apart. Harmless otherwise.
        gridoxide::check_abi_compatibility();
        std::cout << "gridoxide " << gridoxide::version() << ", ABI "
                  << gridoxide_abi_version() << '\n';

        auto pf = solve(argv[1]);

        const auto vm = pf.voltage_magnitude();
        const auto [lo, hi] = std::minmax_element(vm.begin(), vm.end());
        std::printf("%zu buses, %zu branches, converged in %zu iterations\n", pf.bus_count(),
                    pf.branch_count(), pf.iterations());
        std::printf("largest mismatch %.3e pu\n", pf.max_mismatch());
        std::printf("voltage range %.6f .. %.6f pu\n", *lo, *hi);

        // AC branch flows — the capability the Python binding does not expose.
        const auto [p, q] = pf.branch_flow();
        double loading = 0.0;
        for (std::size_t b = 0; b < p.size(); ++b) {
            loading = std::max(loading, std::hypot(p[b], q[b]));
        }
        std::printf("busiest branch carries %.4f pu\n", loading);

        // And the same network with the imbalance shared across generators
        // instead of dumped on one bus.
        pf.solve_distributing_slack();
        const auto shift = pf.slack_shift();
        double moved = 0.0;
        for (double s : shift) {
            moved += s;
        }
        std::printf("distributed slack moved %.4f pu off the reference bus\n", moved);

        // The same document from memory, and a network from arrays.
        std::ifstream file(argv[1]);
        auto same = from_text({std::istreambuf_iterator<char>(file), {}});
        same.solve();
        auto two = two_buses();
        two.solve();
        if (same.bus_count() != vm.size() || two.voltage_magnitude()[1] >= 1.0) {
            std::cerr << "a network from memory or from arrays was not solved as expected\n";
            return 1;
        }

        return 0;
    } catch (const gridoxide::Error &e) {
        std::cerr << "gridoxide error (status " << static_cast<int>(e.status())
                  << "): " << e.what() << '\n';
        return 1;
    }
}
