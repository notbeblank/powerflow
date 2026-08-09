from case9_data import CASE_DATA as SELECTED_CASE
from power_flow import print_case_result, solve_power_flow


def main():
    result = solve_power_flow(SELECTED_CASE, tolerance=1e-8, maximum_iterations=10)
    print_case_result(SELECTED_CASE, result)


if __name__ == "__main__":
    main()