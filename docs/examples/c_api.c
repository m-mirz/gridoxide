/* Included in the book, and run by CI: usage: c_api <network.json> */
#include "gridoxide.h"

#include <stdio.h>
#include <stdlib.h>

/* ANCHOR: voltages */
static double *voltages(const gridoxide_powerflow *pf, size_t *n) {
    *n = gridoxide_powerflow_bus_count(pf);
    double *vm = malloc(*n * sizeof(double));
    gridoxide_powerflow_voltage_magnitude(pf, vm, *n);
    return vm;
}
/* ANCHOR_END: voltages */

int main(int argc, char **argv) {
    gridoxide_options options;
    gridoxide_options_default(&options);
    gridoxide_powerflow *pf = NULL;
    if (argc != 2 ||
        gridoxide_powerflow_from_pgm_file(argv[1], &options, &pf) != GRIDOXIDE_STATUS_OK ||
        gridoxide_powerflow_solve(pf) != GRIDOXIDE_STATUS_OK) {
        return 1;
    }
    size_t n = 0;
    double *vm = voltages(pf, &n);
    int found = n > 0 && vm[0] > 0.5;
    free(vm);
    gridoxide_powerflow_free(pf);
    return !found;
}
