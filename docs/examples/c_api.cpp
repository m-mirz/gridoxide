// Included in the book, and run by CI: usage: c_api_cpp <network.json>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>

// ANCHOR: solve
#include "gridoxide.hpp"

void solve(const std::string &path) {
    auto options = gridoxide::PowerFlow::default_options();
    options.s_base_va = 1e8;

    auto pf = gridoxide::PowerFlow::from_pgm_file(path, options);
    pf.solve();

    const auto vm = pf.voltage_magnitude();
    const auto [p, q] = pf.branch_flow();
    std::printf("%.4f pu, %.4f + j%.4f pu\n", vm[0], p[0], q[0]);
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
        return 2;
    }
    solve(argv[1]);
    std::ifstream file(argv[1]);
    from_text({std::istreambuf_iterator<char>(file), {}}).solve();
    auto pf = two_buses();
    pf.solve();
    return pf.voltage_magnitude()[1] < 1.0 ? 0 : 1;
}
